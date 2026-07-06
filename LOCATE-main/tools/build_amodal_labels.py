"""
阶段0:离线造高清 amodal 伪标签(设计方案 §3.1)

流水线(每张干净 Ego 图):
  1) 训好的 LOCATE 出 CAM(14x14)         —— CAM 说"在哪"(种子)
  2) CAM 峰值点 + (CAM>阈值) 外接框 当 prompt 喂 SAM(ViT-H)
  3) SAM 出高清整物掩码
  4) CAM 门控裁回交互区域: amodal = SAM_mask ∩ (CAM>阈值)   —— 可供性特有环节
  5) 质控:低置信(CAM 峰值弱 / 掩码与 CAM 交集过小 / 面积过小)直接丢
  6) 存 amodal PNG(0/255),镜像 <aff>/<obj>/<name>.png;可选存目检叠加图

用法(base LOCATE 训完后):
  cd /root/affordance/LOCATE-main
  python tools/build_amodal_labels.py \
      --data_root /root/autodl-tmp/public/public-a/AGD20K/ --divide Seen \
      --ckpt save_models/<ts>/best_model_*.pth \
      --sam_ckpt /root/affordance/weights/sam_vit_h_4b8939.pth --sam_type vit_h \
      --out_root /root/autodl-tmp/amodal_labels_seen \
      --affs knife --limit 40 --viz      # 先小子集目检
"""
import os
import sys
import glob
import json
import argparse

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# --- repo & SAM import paths --- #
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # LOCATE-main/
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/root/affordance/segment-anything")

from models.locate import Net as Model                      # noqa: E402
from segment_anything import sam_model_registry, SamPredictor  # noqa: E402

AFF_LIST_SEEN = ['beat', "boxing", "brush_with", "carry", "catch", "cut", "cut_with", "drag", 'drink_with',
                 "eat", "hit", "hold", "jump", "kick", "lie_on", "lift", "look_out", "open", "pack", "peel",
                 "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick", "stir", "swing", "take_photo",
                 "talk_on", "text_on", "throw", "type_on", "wash", "write"]
AFF_LIST_UNSEEN = ["carry", "catch", "cut", "cut_with", 'drink_with', "eat", "hit", "hold", "jump", "kick",
                   "lie_on", "open", "peel", "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick",
                   "swing", "take_photo", "throw", "type_on", "wash"]

# 与 datatest 一致的预处理(供 DINO/CAM 用)
CAM_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def find_ckpt(path):
    """支持传目录/通配符/具体文件;目录下自动挑 KLD 最小的 best_model。"""
    if os.path.isfile(path):
        return path
    cands = glob.glob(path) if any(c in path for c in "*?[") else glob.glob(os.path.join(path, "best_model_*.pth"))
    if not cands:
        raise FileNotFoundError(f"未找到 checkpoint: {path}")

    # best_model_<epoch>_<kld>_<sim>_<nss>.pth → 取 kld 最小
    def kld_of(p):
        try:
            return float(os.path.basename(p).split("_")[3])
        except Exception:
            return 1e9
    return sorted(cands, key=kld_of)[0]


@torch.no_grad()
def cam_for_image(model, pil_img, aff_label, out_hw):
    """返回上采到原图尺寸并归一化到 [0,1] 的 CAM,以及未归一化 14x14 峰值(置信度)。"""
    x = CAM_TF(pil_img).unsqueeze(0).cuda()                 # 1x3x224x224
    label = torch.tensor([aff_label]).long().cuda()
    cam14 = model.test_forward(x, label)[0]                # (gt_ego_cam, amodal_pred)
    cam14 = cam14.squeeze(0).float().cpu().numpy()          # 14x14
    peak_raw = float(cam14.max())
    H, W = out_hw
    cam = cv2.resize(cam14, (W, H), interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-10)
    return cam, peak_raw


def sam_prompt_from_cam(cam, thd):
    """CAM 峰值点(必给) + (CAM>thd) 外接框(可选)。坐标为原图像素 (x,y)。"""
    H, W = cam.shape
    yx = np.unravel_index(int(cam.argmax()), cam.shape)
    point = np.array([[yx[1], yx[0]]], dtype=np.float32)    # (x,y)
    plabel = np.array([1], dtype=np.int64)

    region = cam > thd
    box = None
    if region.sum() >= 4:
        ys, xs = np.where(region)
        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
    return point, plabel, box, region


def pick_best_mask(masks, cam_region, sam_scores=None):
    """在 SAM 的多候选里挑与 CAM 区域 IoU 最高的。
    额外返回:被选掩码的 SAM 自信度、最佳与次佳 CAM-IoU 的差距(margin,越小越歧义)。"""
    ious = []
    for m in masks:
        inter = np.logical_and(m, cam_region).sum()
        union = np.logical_or(m, cam_region).sum() + 1e-6
        ious.append(inter / union)
    ious = np.asarray(ious)
    order = np.argsort(-ious)                       # 降序
    bi = int(order[0])
    best, best_iou = masks[bi], float(ious[bi])
    margin = float(ious[order[0]] - ious[order[1]]) if len(order) > 1 else 1.0
    sam_conf = float(sam_scores[bi]) if sam_scores is not None else float("nan")
    return best, best_iou, sam_conf, margin


def save_qc(qc_path, raw, cam, amodal):
    """目检图:原图 | CAM 热力 | amodal 叠加,横向拼接。"""
    H, W = cam.shape
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.addWeighted(cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), 0.5, heat, 0.5, 0)
    ov = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR).copy()
    ov[amodal > 0] = (0.4 * ov[amodal > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    strip = np.concatenate([cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), heat, ov], axis=1)
    os.makedirs(os.path.dirname(qc_path), exist_ok=True)
    cv2.imwrite(qc_path, strip)


def flag_suspects(samples, area_lo=0.02, area_hi=0.98, iou_lo=0.15, margin_lo=0.1):
    """C 方案:自动把"可疑"通过样本挑出来,分三类(可叠加)。
      big/small : 同类内面积离群(分位数外)—— 可能框了整物 / 被切碎
      low_iou   : SAM 掩码与 CAM 区域重叠低 —— 定位可能偏
      ambiguous : SAM 多候选打分接近(margin 小)—— 选哪个没把握
    返回:标了 reasons 的可疑样本列表(按可疑程度粗排)。"""
    import statistics
    by_aff = {}
    for s in samples:
        by_aff.setdefault(s["aff"], []).append(s)

    suspects = []
    for aff, group in by_aff.items():
        areas = sorted(x["area_frac"] for x in group)
        n = len(areas)
        q_lo = areas[max(0, int(area_lo * (n - 1)))]
        q_hi = areas[min(n - 1, int(area_hi * (n - 1)))]
        for s in group:
            reasons = []
            if n >= 5 and s["area_frac"] >= q_hi:
                reasons.append("area_big")
            if n >= 5 and s["area_frac"] <= q_lo:
                reasons.append("area_small")
            if s["cam_iou"] < iou_lo:
                reasons.append("low_iou")
            if s["margin"] < margin_lo:
                reasons.append("ambiguous")
            if reasons:
                t = dict(s); t["reasons"] = reasons
                suspects.append(t)
    # 可疑项越多、cam_iou 越低,越靠前
    suspects.sort(key=lambda x: (-len(x["reasons"]), x["cam_iou"]))
    return suspects


def make_grid(suspects, out_path, cols=4, cell_w=384, pad=6):
    """把可疑样本的 QC 叠加图拼成网格,底部标注 aff/obj + 可疑原因。只在 --viz 时可用。"""
    tiles = []
    for s in suspects:
        if not s.get("qc") or not os.path.exists(s["qc"]):
            continue
        strip = cv2.imread(s["qc"])                 # [原图|CAM|amodal] 横条
        if strip is None:
            continue
        h, w = strip.shape[:2]
        scale = cell_w / w
        strip = cv2.resize(strip, (cell_w, max(1, int(h * scale))))
        label = f"{s['aff']}/{s['obj'][:14]} iou{s['cam_iou']:.2f} a{s['area_frac']:.3f} " + ",".join(s["reasons"])
        bar = np.zeros((22, cell_w, 3), dtype=np.uint8)
        cv2.putText(bar, label[:70], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([strip, bar], axis=0))
    if not tiles:
        return None
    ch = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, ch - t.shape[0]), (pad, pad), (0, 0)), constant_values=30) for t in tiles]
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.full_like(tiles[0], 30))
        rows.append(np.concatenate(row, axis=1))
    grid = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, grid)
    return out_path


def write_report(stats, suspects, out_root, grid_path):
    """人读摘要:通过率、丢弃原因、逐类面积分布、可疑档清单。"""
    total = stats["kept"] + stats["dropped"]
    lines = []
    lines.append("=" * 60)
    lines.append("AMODAL 伪标签 质检报告 (C 方案:自动判 + 挑可疑)")
    lines.append("=" * 60)
    lines.append(f"总处理 {total} | 通过 {stats['kept']} | 丢弃 {stats['dropped']} "
                 f"| 通过率 {100 * stats['kept'] / (total + 1e-9):.1f}%")
    lines.append(f"丢弃原因: {stats['by_reason']}")
    lines.append("")
    # 逐类面积分布
    lines.append("逐类通过数 & amodal 面积占比(min/中位/max):")
    by_aff = {}
    for s in stats["samples"]:
        by_aff.setdefault(s["aff"], []).append(s["area_frac"])
    for aff in sorted(by_aff):
        a = sorted(by_aff[aff])
        lines.append(f"  {aff:<12} n={len(a):<4} area[min {a[0]:.3f} | med {a[len(a)//2]:.3f} | max {a[-1]:.3f}]")
    lines.append("")
    # 可疑档
    lines.append(f"★ 可疑档 {len(suspects)} / {stats['kept']} 通过样本 "
                 f"({100 * len(suspects) / (stats['kept'] + 1e-9):.1f}%),按可疑度排序:")
    by_reason = {}
    for s in suspects:
        for r in s["reasons"]:
            by_reason[r] = by_reason.get(r, 0) + 1
    lines.append(f"  可疑原因分布: {by_reason}")
    for s in suspects[:40]:
        lines.append(f"  - {s['aff']}/{s['obj']}/{s['name']}  "
                     f"iou={s['cam_iou']:.2f} area={s['area_frac']:.3f} "
                     f"conf={s['sam_conf']:.2f} margin={s['margin']:.2f}  {','.join(s['reasons'])}")
    if len(suspects) > 40:
        lines.append(f"  ...(另有 {len(suspects) - 40} 条,详见 suspects.json)")
    lines.append("")
    if grid_path:
        lines.append(f"可疑档网格图: {grid_path}")
    lines.append(f"逐样本指标: {os.path.join(out_root, 'build_stats.json')}")
    report = "\n".join(lines)
    with open(os.path.join(out_root, "qc_report.txt"), "w") as f:
        f.write(report)
    with open(os.path.join(out_root, "suspects.json"), "w") as f:
        json.dump(suspects, f, indent=2, ensure_ascii=False)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--divide", default="Seen", choices=["Seen", "Unseen"])
    ap.add_argument("--ckpt", required=True, help="LOCATE best_model.pth / 目录 / 通配符")
    ap.add_argument("--sam_ckpt", default="/root/affordance/weights/sam_vit_h_4b8939.pth")
    ap.add_argument("--sam_type", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--cam_thd", type=float, default=0.5, help="CAM 门控阈值(归一化后)")
    ap.add_argument("--min_peak", type=float, default=0.0, help="CAM 14x14 未归一化峰值下限(<则丢);默认不启用")
    ap.add_argument("--min_area_frac", type=float, default=0.003, help="amodal 面积占比下限")
    ap.add_argument("--min_cam_iou", type=float, default=0.05, help="SAM掩码与CAM区域IoU下限")
    ap.add_argument("--affs", default="", help="逗号分隔子集,如 knife,cut(空=全部)")
    ap.add_argument("--limit", type=int, default=0, help="每类最多处理张数(0=不限);目检用")
    ap.add_argument("--viz", action="store_true", help="存目检叠加图到 out_root/_qc/")
    ap.add_argument("--susp_iou", type=float, default=0.15, help="可疑判定:cam_iou 低于此→low_iou")
    ap.add_argument("--susp_margin", type=float, default=0.1, help="可疑判定:SAM候选margin低于此→ambiguous")
    ap.add_argument("--grid_cols", type=int, default=4, help="可疑档网格列数")
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    torch.cuda.set_device("cuda:" + args.gpu)
    aff_list = AFF_LIST_SEEN if args.divide == "Seen" else AFF_LIST_UNSEEN
    aff_filter = set(a for a in args.affs.split(",") if a) if args.affs else None

    # --- LOCATE(出 CAM) --- #
    ckpt = find_ckpt(args.ckpt)
    print(f"[LOCATE] load {ckpt}")
    model = Model(aff_classes=len(aff_list)).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    model.eval()

    # --- SAM(精修) --- #
    print(f"[SAM] build {args.sam_type} from {args.sam_ckpt}")
    sam = sam_model_registry[args.sam_type](checkpoint=args.sam_ckpt).cuda().eval()
    predictor = SamPredictor(sam)

    ego_root = os.path.join(args.data_root, args.divide, "trainset", "egocentric")
    affs = sorted(os.listdir(ego_root))
    if aff_filter:
        affs = [a for a in affs if a in aff_filter]

    stats = {"kept": 0, "dropped": 0, "by_reason": {}, "per_aff": {}, "samples": []}

    def drop(reason):
        stats["dropped"] += 1
        stats["by_reason"][reason] = stats["by_reason"].get(reason, 0) + 1

    for aff in affs:
        if aff not in aff_list:
            continue
        label = aff_list.index(aff)
        aff_dir = os.path.join(ego_root, aff)
        kept_aff = 0
        for obj in sorted(os.listdir(aff_dir)):
            obj_dir = os.path.join(aff_dir, obj)
            imgs = sorted(os.listdir(obj_dir))
            for name in imgs:
                if args.limit and kept_aff >= args.limit:
                    break
                img_path = os.path.join(obj_dir, name)
                try:
                    pil = Image.open(img_path).convert("RGB")
                except Exception:
                    drop("bad_image"); continue
                raw = np.array(pil)                       # HxWx3 uint8 RGB
                H, W = raw.shape[:2]

                cam, peak_raw = cam_for_image(model, pil, label, (H, W))
                if args.min_peak > 0 and peak_raw < args.min_peak:
                    drop("weak_cam"); continue

                point, plabel, box, region = sam_prompt_from_cam(cam, args.cam_thd)
                if region.sum() < 4:
                    drop("empty_cam_region"); continue

                predictor.set_image(raw)
                masks, ious, _ = predictor.predict(
                    point_coords=point, point_labels=plabel,
                    box=box, multimask_output=True)
                sam_mask, cam_iou, sam_conf, margin = pick_best_mask(masks, region, ious)
                if cam_iou < args.min_cam_iou:
                    drop("low_cam_iou"); continue

                # ★ CAM 门控:裁回交互子区域
                amodal = np.logical_and(sam_mask, region).astype(np.uint8)
                area_frac = float(amodal.sum()) / (H * W)
                if amodal.sum() < args.min_area_frac * H * W:
                    drop("tiny_area"); continue

                out_path = os.path.join(args.out_root, aff, obj, name[:-4] + ".png")
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                cv2.imwrite(out_path, amodal * 255)
                qc_path = ""
                if args.viz:
                    qc_path = os.path.join(args.out_root, "_qc", aff, obj, name[:-4] + ".jpg")
                    save_qc(qc_path, raw, cam, amodal)

                # 记录逐样本指标(供事后判"可疑")
                stats["samples"].append({
                    "aff": aff, "obj": obj, "name": name,
                    "area_frac": round(area_frac, 5),
                    "cam_iou": round(cam_iou, 4),
                    "sam_conf": round(sam_conf, 4),
                    "margin": round(margin, 4),
                    "peak_raw": round(float(peak_raw), 4),
                    "qc": qc_path,
                })
                stats["kept"] += 1
                kept_aff += 1
            if args.limit and kept_aff >= args.limit:
                break
        stats["per_aff"][aff] = kept_aff
        print(f"  [{aff}] kept={kept_aff}")

    os.makedirs(args.out_root, exist_ok=True)
    with open(os.path.join(args.out_root, "build_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    total = stats["kept"] + stats["dropped"]
    print(f"\nDONE. kept={stats['kept']} dropped={stats['dropped']} "
          f"({100 * stats['kept'] / (total + 1e-9):.1f}% kept)")
    print("drop reasons:", stats["by_reason"])

    # --- C 方案:自动判可疑 + 网格 + 报告 --- #
    suspects = flag_suspects(stats["samples"], iou_lo=args.susp_iou, margin_lo=args.susp_margin)
    grid_path = None
    if args.viz and suspects:
        grid_path = make_grid(suspects, os.path.join(args.out_root, "_qc", "_suspects_grid.jpg"),
                              cols=args.grid_cols)
    report = write_report(stats, suspects, args.out_root, grid_path)
    print("\n" + report)
    print("\nstats ->", os.path.join(args.out_root, "build_stats.json"))


if __name__ == "__main__":
    main()
