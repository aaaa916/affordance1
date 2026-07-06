"""
阶段0:离线造高清 amodal 伪标签 —— V2 版本 (SAM Everything Mode)

改进方案:
  1) LOCATE 出 CAM(14x14)
  2) SAM Everything mode 自动分割所有物体 → N 个候选 (10-100)
  3) 上采样 CAM,计算每个候选与 CAM 的 IoU
  4) 选择 IoU 最高的候选作为 amodal mask
  5) 不需要 CAM gating (候选本身已是完整物体)
  6) 质控 + 存储

优势:
  - 更大候选池 (N=10-100 vs v1的3个)
  - 不依赖 CAM 峰值定位精度
  - 避免 CAM gating 的硬阈值问题

对比 v1:
  - 速度: 5-10x 慢 (但质量应该更好)
  - 候选数: 10-100 vs 3
  - CAM 依赖: 只用于匹配,不用于 prompt
"""
import os
import sys
import glob
import json
import argparse
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# --- repo & SAM import paths --- #
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/root/affordance/segment-anything")

from models.locate import Net as Model
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

AFF_LIST_SEEN = ['beat', "boxing", "brush_with", "carry", "catch", "cut", "cut_with", "drag", 'drink_with',
                 "eat", "hit", "hold", "jump", "kick", "lie_on", "lift", "look_out", "open", "pack", "peel",
                 "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick", "stir", "swing", "take_photo",
                 "talk_on", "text_on", "throw", "type_on", "wash", "write"]
AFF_LIST_UNSEEN = ["carry", "catch", "cut", "cut_with", 'drink_with', "eat", "hit", "hold", "jump", "kick",
                   "lie_on", "open", "peel", "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick",
                   "swing", "take_photo", "throw", "type_on", "wash"]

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

    def kld_of(p):
        try:
            return float(os.path.basename(p).split("_")[3])
        except Exception:
            return 1e9
    return sorted(cands, key=kld_of)[0]


@torch.no_grad()
def cam_for_image(model, pil_img, aff_label, out_hw):
    """返回上采到原图尺寸并归一化到 [0,1] 的 CAM,以及未归一化 14x14 峰值(置信度)。"""
    x = CAM_TF(pil_img).unsqueeze(0).cuda()
    label = torch.tensor([aff_label]).long().cuda()
    cam14 = model.test_forward(x, label)[0]
    cam14 = cam14.squeeze(0).float().cpu().numpy()
    peak_raw = float(cam14.max())
    H, W = out_hw
    cam = cv2.resize(cam14, (W, H), interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-10)
    return cam, peak_raw


def match_cam_to_sam_v2(cam, sam_masks, thd=0.5):
    """V2 方案:从 SAM everything 的 N 个候选中选与 CAM IoU 最高的。
    返回: (best_mask, best_iou, sam_conf, n_candidates)
    """
    if not sam_masks:
        return None, 0.0, 0.0, 0

    H, W = cam.shape
    cam_binary = (cam > thd).astype(np.uint8)

    best_iou = 0.0
    best_mask = None
    best_conf = 0.0

    for mask_data in sam_masks:
        mask = mask_data['segmentation']  # bool (H, W)
        # 计算 IoU
        inter = np.logical_and(mask, cam_binary).sum()
        union = np.logical_or(mask, cam_binary).sum() + 1e-6
        iou = inter / union

        if iou > best_iou:
            best_iou = iou
            best_mask = mask.astype(np.uint8)
            best_conf = mask_data.get('predicted_iou', 0.0)

    return best_mask, float(best_iou), float(best_conf), len(sam_masks)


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


def flag_suspects(samples, area_lo=0.02, area_hi=0.98, iou_lo=0.15):
    """标记可疑样本。V2 版本不需要 margin (everything mode 无歧义概念)。"""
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
            if reasons:
                t = dict(s); t["reasons"] = reasons
                suspects.append(t)
    suspects.sort(key=lambda x: (-len(x["reasons"]), x["cam_iou"]))
    return suspects


def make_grid(suspects, out_path, cols=4, cell_w=384, pad=6):
    """可疑样本网格可视化。"""
    tiles = []
    for s in suspects:
        if not s.get("qc") or not os.path.exists(s["qc"]):
            continue
        strip = cv2.imread(s["qc"])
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


def write_report(stats, suspects, out_root, grid_path, v1_stats_path=None):
    """质检报告,可选对比 v1。"""
    total = stats["kept"] + stats["dropped"]
    lines = []
    lines.append("=" * 60)
    lines.append("AMODAL 伪标签 质检报告 (V2: SAM Everything Mode)")
    lines.append("=" * 60)
    lines.append(f"总处理 {total} | 通过 {stats['kept']} | 丢弃 {stats['dropped']} "
                 f"| 通过率 {100 * stats['kept'] / (total + 1e-9):.1f}%")
    lines.append(f"丢弃原因: {stats['by_reason']}")

    # 如果有 v1 数据,对比
    if v1_stats_path and os.path.exists(v1_stats_path):
        with open(v1_stats_path) as f:
            v1 = json.load(f)
        v1_total = v1['kept'] + v1['dropped']
        lines.append(f"\n对比 V1:")
        lines.append(f"  V1 通过率: {100 * v1['kept'] / (v1_total + 1e-9):.1f}%")
        lines.append(f"  V2 通过率: {100 * stats['kept'] / (total + 1e-9):.1f}%")
        lines.append(f"  差异: {stats['kept'] - v1['kept']:+d} 样本")

    lines.append("")
    lines.append("逐类通过数 & amodal 面积占比(min/中位/max):")
    by_aff = {}
    for s in stats["samples"]:
        by_aff.setdefault(s["aff"], []).append(s["area_frac"])
    for aff in sorted(by_aff):
        a = sorted(by_aff[aff])
        lines.append(f"  {aff:<12} n={len(a):<4} area[min {a[0]:.3f} | med {a[len(a)//2]:.3f} | max {a[-1]:.3f}]")

    lines.append("")
    lines.append(f"★ 可疑档 {len(suspects)} / {stats['kept']} 通过样本 "
                 f"({100 * len(suspects) / (stats['kept'] + 1e-9):.1f}%)")
    by_reason = {}
    for s in suspects:
        for r in s["reasons"]:
            by_reason[r] = by_reason.get(r, 0) + 1
    lines.append(f"  可疑原因分布: {by_reason}")
    for s in suspects[:40]:
        lines.append(f"  - {s['aff']}/{s['obj']}/{s['name']}  "
                     f"iou={s['cam_iou']:.2f} area={s['area_frac']:.3f} "
                     f"conf={s['sam_conf']:.2f} cands={s['n_cands']}  {','.join(s['reasons'])}")
    if len(suspects) > 40:
        lines.append(f"  ...(另有 {len(suspects) - 40} 条)")

    lines.append("")
    if grid_path:
        lines.append(f"可疑档网格图: {grid_path}")
    lines.append(f"逐样本指标: {os.path.join(out_root, 'build_stats_v2.json')}")

    report = "\n".join(lines)
    with open(os.path.join(out_root, "qc_report_v2.txt"), "w") as f:
        f.write(report)
    with open(os.path.join(out_root, "suspects_v2.json"), "w") as f:
        json.dump(suspects, f, indent=2, ensure_ascii=False)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--divide", default="Seen", choices=["Seen", "Unseen"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sam_ckpt", default="/root/affordance/weights/sam_vit_h_4b8939.pth")
    ap.add_argument("--sam_type", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--cam_thd", type=float, default=0.5, help="CAM 匹配阈值")
    ap.add_argument("--min_peak", type=float, default=0.0)
    ap.add_argument("--min_area_frac", type=float, default=0.003)
    ap.add_argument("--min_cam_iou", type=float, default=0.05)
    ap.add_argument("--affs", default="")
    ap.add_argument("--limit", type=int, default=0, help="每类最多处理张数(0=不限)")
    ap.add_argument("--num_samples", type=int, default=0, help="随机采样总数(0=全量)")
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--susp_iou", type=float, default=0.15)
    ap.add_argument("--grid_cols", type=int, default=4)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--v1_stats", default="", help="V1 的 build_stats.json 路径(用于对比)")
    # SAM everything mode 参数
    ap.add_argument("--points_per_side", type=int, default=32, help="SAM 采样密度")
    ap.add_argument("--pred_iou_thresh", type=float, default=0.88)
    ap.add_argument("--stability_score_thresh", type=float, default=0.95)
    args = ap.parse_args()

    torch.cuda.set_device("cuda:" + args.gpu)
    aff_list = AFF_LIST_SEEN if args.divide == "Seen" else AFF_LIST_UNSEEN
    aff_filter = set(a for a in args.affs.split(",") if a) if args.affs else None

    # --- LOCATE --- #
    ckpt = find_ckpt(args.ckpt)
    print(f"[LOCATE] load {ckpt}")
    model = Model(aff_classes=len(aff_list)).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    model.eval()

    # --- SAM Everything Mode --- #
    print(f"[SAM] build {args.sam_type} everything mode from {args.sam_ckpt}")
    sam = sam_model_registry[args.sam_type](checkpoint=args.sam_ckpt).cuda().eval()
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=100,
    )

    ego_root = os.path.join(args.data_root, args.divide, "trainset", "egocentric")
    affs = sorted(os.listdir(ego_root))
    if aff_filter:
        affs = [a for a in affs if a in aff_filter]

    # 收集所有图片路径
    all_paths = []
    for aff in affs:
        if aff not in aff_list:
            continue
        aff_dir = os.path.join(ego_root, aff)
        for obj in sorted(os.listdir(aff_dir)):
            obj_dir = os.path.join(aff_dir, obj)
            imgs = sorted(os.listdir(obj_dir))
            for name in imgs:
                img_path = os.path.join(obj_dir, name)
                all_paths.append((aff, obj, name, img_path))

    # 随机采样 (如果指定)
    if args.num_samples > 0 and args.num_samples < len(all_paths):
        random.seed(42)
        all_paths = random.sample(all_paths, args.num_samples)
        print(f"[SAMPLE] 随机采样 {args.num_samples} / {len(all_paths)} 张")

    stats = {"kept": 0, "dropped": 0, "by_reason": {}, "samples": []}

    def drop(reason):
        stats["dropped"] += 1
        stats["by_reason"][reason] = stats["by_reason"].get(reason, 0) + 1

    print(f"开始处理 {len(all_paths)} 张图...")
    for idx, (aff, obj, name, img_path) in enumerate(all_paths):
        if (idx + 1) % 10 == 0:
            print(f"  [{idx+1}/{len(all_paths)}] kept={stats['kept']} dropped={stats['dropped']}")

        label = aff_list.index(aff)
        try:
            pil = Image.open(img_path).convert("RGB")
        except Exception:
            drop("bad_image")
            continue

        raw = np.array(pil)
        H, W = raw.shape[:2]

        # 1. LOCATE CAM
        cam, peak_raw = cam_for_image(model, pil, label, (H, W))
        if args.min_peak > 0 and peak_raw < args.min_peak:
            drop("weak_cam")
            continue

        # 2. SAM Everything Mode
        sam_masks = mask_generator.generate(raw)

        # 3. 匹配 CAM
        amodal, cam_iou, sam_conf, n_cands = match_cam_to_sam_v2(cam, sam_masks, args.cam_thd)

        if amodal is None or cam_iou < args.min_cam_iou:
            drop("low_cam_iou")
            continue

        area_frac = float(amodal.sum()) / (H * W)
        if area_frac < args.min_area_frac:
            drop("tiny_area")
            continue

        # 4. 保存
        out_path = os.path.join(args.out_root, aff, obj, name[:-4] + ".png")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, amodal * 255)

        qc_path = ""
        if args.viz:
            qc_path = os.path.join(args.out_root, "_qc_v2", aff, obj, name[:-4] + ".jpg")
            save_qc(qc_path, raw, cam, amodal)

        stats["samples"].append({
            "aff": aff, "obj": obj, "name": name,
            "area_frac": round(area_frac, 5),
            "cam_iou": round(cam_iou, 4),
            "sam_conf": round(sam_conf, 4),
            "n_cands": n_cands,
            "peak_raw": round(float(peak_raw), 4),
            "qc": qc_path,
        })
        stats["kept"] += 1

    # 报告
    os.makedirs(args.out_root, exist_ok=True)
    with open(os.path.join(args.out_root, "build_stats_v2.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    total = stats["kept"] + stats["dropped"]
    print(f"\nDONE. kept={stats['kept']} dropped={stats['dropped']} "
          f"({100 * stats['kept'] / (total + 1e-9):.1f}% kept)")

    suspects = flag_suspects(stats["samples"], iou_lo=args.susp_iou)
    grid_path = None
    if args.viz and suspects:
        grid_path = make_grid(suspects, os.path.join(args.out_root, "_qc_v2", "_suspects_grid_v2.jpg"),
                              cols=args.grid_cols)

    report = write_report(stats, suspects, args.out_root, grid_path, args.v1_stats)
    print("\n" + report)


if __name__ == "__main__":
    main()
