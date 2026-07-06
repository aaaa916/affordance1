"""遮挡样本上可视化 CAM vs AMODAL 预测(定性验证 amodal 补全)。"""
import os
import sys
import argparse

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/root/affordance/segment-anything")

from models.locate import Net as Model
from data.synth_occlusion import OcclusionSynthesizer
from utils.util import normalize_map, overlay_mask


def prep_tensors(raw_rgb, crop_size=224, sam_size=1024):
    tf = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    image = tf(Image.fromarray(raw_rgb)).unsqueeze(0)
    s = cv2.resize(raw_rgb, (sam_size, sam_size), interpolation=cv2.INTER_LINEAR)
    ego_sam = torch.from_numpy(s.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0)
    return image, ego_sam


def heat_overlay(rgb, pred_map, alpha=0.5):
    pred = normalize_map(pred_map, rgb.shape[0])
    return overlay_mask(Image.fromarray(rgb), Image.fromarray(pred), alpha=alpha)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--divide', type=str, default='Seen')
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--sam_type', type=str, default='vit_b')
    p.add_argument('--sam_ckpt', type=str, default='/root/affordance/weights/sam_vit_b_01ec64.pth')
    p.add_argument('--crop_size', type=int, default=224)
    p.add_argument('--iou_range', type=float, nargs=2, default=[0.2, 0.7])
    p.add_argument('--num_samples', type=int, default=6)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', type=str, default='viz_occ')
    p.add_argument('--gpu', type=str, default='0')
    args = p.parse_args()

    torch.cuda.set_device('cuda:' + args.gpu)
    num_classes = 36 if args.divide == 'Seen' else 25
    test_root = os.path.join(args.data_root, args.divide, 'testset', 'egocentric')
    mask_root = os.path.join(args.data_root, args.divide, 'testset', 'GT')

    from data.datatest import TestDataOcc
    ds = TestDataOcc(image_root=test_root, crop_size=args.crop_size,
                       divide=args.divide, mask_root=mask_root)
    syn = OcclusionSynthesizer(iou_range=tuple(args.iou_range), seed=args.seed)

    model = Model(aff_classes=num_classes, use_sam=True, sam_type=args.sam_type,
                  sam_ckpt=args.sam_ckpt).cuda()
    model.load_state_dict(torch.load(args.ckpt, map_location='cuda'))
    model.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    step = max(1, len(ds) // args.num_samples)
    saved = 0

    for idx in range(0, len(ds), step):
        if saved >= args.num_samples:
            break
        image_path = ds.image_list[idx]
        names = image_path.split('/')
        aff_name, obj_name = names[-3], names[-2]
        label = ds.aff_list.index(aff_name)
        mask_path = os.path.join(mask_root, aff_name, obj_name, names[-1][:-3] + 'png')

        raw = np.array(Image.open(image_path).convert('RGB'))
        gt = (cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        gt = cv2.resize(gt, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST)

        r = syn.synthesize(raw, gt)
        if r is None:
            continue
        occ = r['ego_occluded']
        occ_mask = r['occluder']

        image, ego_sam = prep_tensors(occ, args.crop_size)
        cam, amodal_pred = model.test_forward(
            image.cuda(), torch.tensor([label]).long().cuda(), ego_sam.cuda())

        cam_np = normalize_map(np.array(cam.squeeze().cpu()), args.crop_size)
        am_np = normalize_map(torch.sigmoid(amodal_pred).squeeze().cpu().numpy(), args.crop_size)

        disp = lambda arr: cv2.resize(arr, (args.crop_size, args.crop_size))
        gt_disp = (disp(gt) * 255).astype(np.uint8)
        occ_disp = disp(occ)
        raw_disp = disp(raw)
        occ_mask_disp = (disp(occ_mask) * 255).astype(np.uint8)

        panels = [
            (raw_disp, 'Clean'),
            (occ_disp, 'Occluded'),
            (heat_overlay(occ_disp, cam_np), 'CAM'),
            (heat_overlay(occ_disp, am_np), 'AMODAL'),
            (overlay_mask(Image.fromarray(occ_disp), Image.fromarray(gt_disp), alpha=0.5), 'GT'),
            (overlay_mask(Image.fromarray(occ_disp), Image.fromarray(occ_mask_disp), alpha=0.5), 'Occluder'),
        ]

        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for ax, (img, title) in zip(axes.ravel(), panels):
            ax.imshow(np.asarray(img))
            ax.set_title(title)
            ax.axis('off')
        fig.suptitle(f'{aff_name}/{obj_name}  IoU={r["iou"]:.2f}  coverage={r["coverage"]:.2f}')
        out = os.path.join(args.out_dir, f'{saved:02d}_{aff_name}_{obj_name}.jpg')
        fig.tight_layout()
        fig.savefig(out, dpi=120, bbox_inches='tight')
        plt.close(fig)
        print(f'[viz] saved {out}')
        saved += 1

    print(f'[viz] done, {saved} panels in {args.out_dir}')


if __name__ == '__main__':
    main()
