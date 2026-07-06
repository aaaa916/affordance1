"""
遮挡 amodal 训练(设计方案 §4.3)。基于 train.py,不改原文件(保 baseline 可复现)。

新增:
  - TrainDataOcc:在线合成遮挡,产出 ego_dino/ego_sam/amodal/hidden
  - Net(use_sam=True):并联 SAM 高清 amodal 分支
  - L_amodal = weightedBCE + Dice(pred, amodal),hidden 区加权(1+λ)
  - 双路评测:CAM 路(baseline-sanity)+ amodal 头(主指标),可选遮挡子集

用法(base LOCATE 训完 + amodal 伪标签造好后):
  cd /root/affordance/LOCATE-main
  python train_occ.py \
    --data_root /root/autodl-tmp/public/public-a/AGD20K/ --divide Seen \
    --amodal_root /root/autodl-tmp/amodal_labels_seen \
    --sam_ckpt /root/affordance/weights/sam_vit_b_01ec64.pth --sam_type vit_b \
    --lambda_amodal 1.0 --same_cat_prob 0.0
"""
import os
import sys
import time
import shutil
import logging
import argparse

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, "/root/affordance/segment-anything")
from models.locate import Net as model                                    # noqa: E402
from utils.util import set_seed, process_gt, normalize_map, get_optimizer  # noqa: E402
from utils.evaluation import cal_kl, cal_sim, cal_nss, AverageMeter, compute_cls_acc  # noqa: E402


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--amodal_root', type=str, required=True)
    p.add_argument('--save_root', type=str, default='save_models')
    p.add_argument('--divide', type=str, default='Seen')
    p.add_argument('--crop_size', type=int, default=224)
    p.add_argument('--resize_size', type=int, default=256)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--warm_epoch', type=int, default=0)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--weight_decay', type=float, default=5e-4)
    p.add_argument('--show_step', type=int, default=100)
    p.add_argument('--gpu', type=str, default='0')
    # SAM / amodal
    p.add_argument('--sam_type', type=str, default='vit_b')
    p.add_argument('--sam_ckpt', type=str, default='/root/affordance/weights/sam_vit_b_01ec64.pth')
    p.add_argument('--sam_chunk', type=int, default=4)
    p.add_argument('--lambda_amodal', type=float, default=1.0)
    p.add_argument('--same_cat_prob', type=float, default=0.0)
    p.add_argument('--init_from', type=str, default='', help='用 baseline LOCATE 权重初始化(strict=False)')
    p.add_argument('--eval_occlude', action='store_true', help='额外评测遮挡子集')
    p.add_argument('--test_batch_size', type=int, default=1)
    p.add_argument('--test_num_workers', type=int, default=4)
    args = p.parse_args()
    args.num_classes = 36 if args.divide == 'Seen' else 25
    args.exocentric_root = os.path.join(args.data_root, args.divide, "trainset", "exocentric")
    args.egocentric_root = os.path.join(args.data_root, args.divide, "trainset", "egocentric")
    args.test_root = os.path.join(args.data_root, args.divide, "testset", "egocentric")
    args.mask_root = os.path.join(args.data_root, args.divide, "testset", "GT")
    args.save_path = os.path.join(args.save_root, "occ_" + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(args.save_path, exist_ok=True)
    return args


def amodal_loss(pred_logits, amodal, hidden, lam):
    """weightedBCE + Dice。hidden 区按 (1+λ) 加权,奖励"脑补"被遮挡部分。"""
    p = torch.sigmoid(pred_logits)
    w = 1.0 + lam * hidden
    bce = F.binary_cross_entropy(p, amodal, weight=w, reduction='mean')
    num = 2 * (p * amodal).sum((1, 2, 3)) + 1.0
    den = (p + amodal).sum((1, 2, 3)) + 1.0
    dice = (1 - num / den).mean()
    return bce + dice


@torch.no_grad()
def evaluate(model, loader, args, GT_masks):
    model.eval()
    m = {'cam': [[], [], []], 'amodal': [[], [], []]}
    for image, label, ego_sam, mask_path in loader:
        cam, amodal_pred = model.test_forward(image.cuda(), label.long().cuda(), ego_sam.cuda())
        names = mask_path[0].split("/")
        key = names[-3] + "_" + names[-2] + "_" + names[-1]
        gt = cv2.resize(GT_masks[key] / 255.0, (args.crop_size, args.crop_size))

        cam_np = normalize_map(np.array(cam.squeeze().cpu()), args.crop_size)
        for i, fn in enumerate((cal_kl, cal_sim, cal_nss)):
            m['cam'][i].append(fn(cam_np, gt))
        if amodal_pred is not None:
            ap = torch.sigmoid(amodal_pred).squeeze().cpu().numpy()
            ap = normalize_map(ap, args.crop_size)
            for i, fn in enumerate((cal_kl, cal_sim, cal_nss)):
                m['amodal'][i].append(fn(ap, gt))

    def agg(v):
        return [round(sum(x) / len(x), 3) if x else float('nan') for x in v]
    return agg(m['cam']), agg(m['amodal'])


def main():
    args = get_args()
    torch.cuda.set_device('cuda:' + args.gpu)
    set_seed(0)
    shutil.copy('./models/locate.py', args.save_path)
    shutil.copy('./models/sam_branch.py', args.save_path)
    shutil.copy(__file__, args.save_path)
    logging.basicConfig(filename='%s/run.log' % args.save_path, level=logging.INFO, format='%(message)s')
    logger = logging.getLogger(); logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.info("\n".join(f"{k}={v}" for k, v in vars(args).items()))

    from data.datatrain import TrainDataOcc
    from data.datatest import TestDataOcc

    trainset = TrainDataOcc(args.exocentric_root, args.egocentric_root, args.amodal_root,
                            resize_size=args.resize_size, crop_size=args.crop_size,
                            divide=args.divide, same_cat_prob=args.same_cat_prob)
    logger.info(f"train samples (with amodal label) = {len(trainset)}")
    TrainLoader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                                              num_workers=args.num_workers, pin_memory=True, drop_last=True)

    testset = TestDataOcc(image_root=args.test_root, crop_size=args.crop_size,
                          divide=args.divide, mask_root=args.mask_root,
                          occlude=args.eval_occlude, amodal_root=args.amodal_root)
    TestLoader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size,
                                             shuffle=False, num_workers=args.test_num_workers, pin_memory=True)

    net = model(aff_classes=args.num_classes, use_sam=True, sam_type=args.sam_type,
                sam_ckpt=args.sam_ckpt, sam_chunk=args.sam_chunk).cuda()
    if args.init_from:
        miss = net.load_state_dict(torch.load(args.init_from, map_location='cuda'), strict=False)
        logger.info(f"init_from {args.init_from} | missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}")
    optimizer, scheduler = get_optimizer(net, args)

    GT_path = args.divide + "_gt.t7"
    if not os.path.exists(GT_path):
        process_gt(args)
    GT_masks = torch.load(GT_path)

    best = 1e9
    logger.info('Train begining!')
    for epoch in range(args.epochs):
        net.train()
        exo_acc = AverageMeter()
        for step, (exo, ego, label, ego_sam, amodal, hidden) in enumerate(TrainLoader):
            exo, ego = exo.cuda(), ego.cuda()
            label = label.cuda().long()
            ego_sam, amodal, hidden = ego_sam.cuda(), amodal.cuda(), hidden.cuda()

            masks, logits, loss_proto, loss_con, amodal_pred = net(
                exo, ego, label, (epoch, args.warm_epoch), sam_img=ego_sam)

            exo_aff_logits = logits['aff']
            num_exo = exo.shape[1]
            exo_ce = sum(nn.CrossEntropyLoss().cuda()(exo_aff_logits[:, n], label)
                         for n in range(num_exo)) / num_exo
            L_amodal = amodal_loss(amodal_pred, amodal, hidden, args.lambda_amodal)

            loss_dict = {'ego_ce': nn.CrossEntropyLoss().cuda()(logits['aff_ego'], label),
                         'exo_ce': exo_ce,
                         'con_loss': loss_proto,
                         'loss_cen': loss_con * 0.07,
                         'amodal': args.lambda_amodal * L_amodal}
            loss = sum(loss_dict.values())
            optimizer.zero_grad(); loss.backward(); optimizer.step()

            exo_acc.updata(100. * compute_cls_acc(logits['aff'].mean(1), label), exo.size(0))
            if (step + 1) % args.show_step == 0:
                logger.info('epoch %d/%d + %d/%d | exo_acc %.2f | ' % (
                    epoch + 1, args.epochs, step + 1, len(TrainLoader), exo_acc.avg)
                    + ' | '.join('%s %.3f' % (k, float(v)) for k, v in loss_dict.items()))

        scheduler.step()
        cam_m, am_m = evaluate(net, TestLoader, args, GT_masks)
        tag = "OCC" if args.eval_occlude else "clean"
        logger.info(f"[eval/{tag}] epoch {epoch+1} | CAM  KLD/SIM/NSS = {cam_m} "
                    f"| AMODAL KLD/SIM/NSS = {am_m} | best(amodalKLD) {round(best,3)}")

        cur = am_m[0]  # amodal 头 KLD 作主指标
        if cur == cur and cur < best:   # 非 nan 且更优
            best = cur
            torch.save(net.state_dict(), os.path.join(
                args.save_path, f"best_occ_{epoch+1}_{cur}_{am_m[1]}_{am_m[2]}.pth"))
            logger.info(f"  saved best amodalKLD={cur}")


if __name__ == '__main__':
    main()
