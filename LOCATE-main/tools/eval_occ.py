"""
遮挡 amodal 模型独立评测脚本(设计方案 §4.3 双口径评测)。

支持:
  - 干净测试集 + 原 AGD20K GT(证不退化)
  - 遮挡子集 + amodal 伪标签 GT(证补全增益)

用法(B-2 第二口径):
  cd /root/affordance/LOCATE-main
  python tools/eval_occ.py \
    --data_root /root/autodl-tmp/public/public-a/AGD20K/ \
    --amodal_root /root/autodl-tmp/amodal_labels_seen \
    --divide Seen \
    --ckpt save_models/occ_<时间戳>/best_occ_*.pth \
    --sam_ckpt /root/affordance/weights/sam_vit_b_01ec64.pth \
    --occlude --amodal_gt  # 遮挡子集 + amodal GT
"""
import os
import sys
import glob
import argparse

import cv2
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/root/affordance/segment-anything")

from models.locate import Net as Model
from utils.util import normalize_map, process_gt
from utils.evaluation import cal_kl, cal_sim, cal_nss


def find_ckpt(path):
    """支持传目录/通配符/具体文件;目录下自动挑 KLD 最小的 best_occ。"""
    if os.path.isfile(path):
        return path
    cands = glob.glob(path) if any(c in path for c in "*?[") else glob.glob(os.path.join(path, "best_occ_*.pth"))
    if not cands:
        raise FileNotFoundError(f"未找到 checkpoint: {path}")

    def kld_of(p):
        try:
            return float(os.path.basename(p).split("_")[3])
        except Exception:
            return 1e9
    return sorted(cands, key=kld_of)[0]


@torch.no_grad()
def evaluate(model, loader, args, GT_masks, use_amodal_gt):
    """单口径评测。use_amodal_gt=True 时用 amodal 伪标签做 GT(遮挡子集)。"""
    model.eval()
    metrics = {'cam': [[], [], []], 'amodal': [[], [], []]}

    for image, label, ego_sam, mask_path in loader:
        cam, amodal_pred = model.test_forward(image.cuda(), label.long().cuda(), ego_sam.cuda())
        names = mask_path[0].split("/")
        key = names[-3] + "_" + names[-2] + "_" + names[-1]

        if use_amodal_gt:
            # 用 amodal 伪标签(PNG 0/255)替换原 GT
            amodal_path = mask_path[0].replace("/testset/GT/", f"/{os.path.basename(args.amodal_root)}/")
            amodal_path = amodal_path.replace(".jpg", ".png").replace(".jpeg", ".png")
            if not os.path.exists(amodal_path):
                continue  # 该样本无 amodal 标签,跳过
            gt = cv2.imread(amodal_path, 0) / 255.0
            gt = cv2.resize(gt, (args.crop_size, args.crop_size))
        else:
            gt = cv2.resize(GT_masks[key] / 255.0, (args.crop_size, args.crop_size))

        # CAM 路(sanity)
        cam_np = normalize_map(np.array(cam.squeeze().cpu()), args.crop_size)
        for i, fn in enumerate((cal_kl, cal_sim, cal_nss)):
            metrics['cam'][i].append(fn(cam_np, gt))

        # amodal 头(主指标)
        if amodal_pred is not None:
            ap = torch.sigmoid(amodal_pred).squeeze().cpu().numpy()
            ap = normalize_map(ap, args.crop_size)
            for i, fn in enumerate((cal_kl, cal_sim, cal_nss)):
                metrics['amodal'][i].append(fn(ap, gt))

    def agg(v):
        return [round(sum(x) / len(x), 3) if x else float('nan') for x in v]
    return agg(metrics['cam']), agg(metrics['amodal'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--amodal_root', type=str, required=True)
    p.add_argument('--divide', type=str, default='Seen')
    p.add_argument('--ckpt', type=str, required=True, help='best_occ.pth / 目录 / 通配符')
    p.add_argument('--crop_size', type=int, default=224)
    p.add_argument('--sam_type', type=str, default='vit_b')
    p.add_argument('--sam_ckpt', type=str, default='/root/affordance/weights/sam_vit_b_01ec64.pth')
    p.add_argument('--sam_chunk', type=int, default=4)
    p.add_argument('--occlude', action='store_true', help='评测遮挡子集(需 TestDataOcc 在线合成)')
    p.add_argument('--iou_range', type=float, nargs=2, default=[0.2, 0.7],
                   metavar=('LO', 'HI'), help='遮挡 IoU 范围,默认 0.2 0.7')
    p.add_argument('--amodal_gt', action='store_true', help='用 amodal 伪标签做 GT(而非原 AGD20K GT)')
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--gpu', type=str, default='0')
    args = p.parse_args()
    args.num_classes = 36 if args.divide == 'Seen' else 25
    args.test_root = os.path.join(args.data_root, args.divide, "testset", "egocentric")
    args.mask_root = os.path.join(args.data_root, args.divide, "testset", "GT")

    torch.cuda.set_device('cuda:' + args.gpu)

    # 加载模型
    ckpt = find_ckpt(args.ckpt)
    print(f"[EVAL] load {ckpt}")
    model = Model(aff_classes=args.num_classes, use_sam=True, sam_type=args.sam_type,
                  sam_ckpt=args.sam_ckpt, sam_chunk=args.sam_chunk).cuda()
    model.load_state_dict(torch.load(ckpt, map_location='cuda'))
    model.eval()

    # 构造测试集
    from data.datatest import TestDataOcc
    testset = TestDataOcc(image_root=args.test_root, crop_size=args.crop_size,
                          divide=args.divide, mask_root=args.mask_root,
                          occlude=args.occlude, amodal_root=args.amodal_root,
                          iou_range=tuple(args.iou_range))
    loader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size,
                                         shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # 加载 GT
    GT_path = args.divide + "_gt.t7"
    if not os.path.exists(GT_path):
        process_gt(args)
    GT_masks = torch.load(GT_path)

    # 评测
    cam_m, am_m = evaluate(model, loader, args, GT_masks, use_amodal_gt=args.amodal_gt)
    tag = "OCC+amodalGT" if args.occlude and args.amodal_gt else \
          "OCC+origGT" if args.occlude else "clean"
    print(f"\n[{tag}] CAM  KLD/SIM/NSS = {cam_m}")
    print(f"[{tag}] AMODAL KLD/SIM/NSS = {am_m}")
    print(f"\nckpt: {ckpt}")


if __name__ == '__main__':
    main()
