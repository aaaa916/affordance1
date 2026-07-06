"""端到端 shape 冒烟:TrainDataOcc → Net(use_sam=True) 前向+反向 + test_forward。
用 dummy amodal 标签(/tmp/dummy_amodal),只验证管线连通与张量形状,不看指标。"""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/root/affordance/segment-anything")
from torch.utils.data import DataLoader
from data.datatrain import TrainDataOcc
from data.datatest import TestDataOcc
from models.locate import Net
import torch.nn.functional as F

torch.cuda.set_device("cuda:0")
DR = "/root/autodl-tmp/public/public-a/AGD20K/Seen"
AM = "/tmp/dummy_amodal"

# --- 训练集 --- #
ds = TrainDataOcc(f"{DR}/trainset/exocentric", f"{DR}/trainset/egocentric", AM,
                  divide="Seen", same_cat_prob=0.5)   # 同时测同类诱饵路径
print("train samples:", len(ds))
loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, drop_last=True)
exo, ego, label, ego_sam, amodal, hidden = next(iter(loader))
print("batch shapes:",
      "exo", tuple(exo.shape), "ego", tuple(ego.shape), "label", tuple(label.shape),
      "ego_sam", tuple(ego_sam.shape), "amodal", tuple(amodal.shape), "hidden", tuple(hidden.shape))
print("ego_sam range [%.1f, %.1f] | amodal frac %.3f | hidden frac %.3f"
      % (ego_sam.min(), ego_sam.max(), amodal.mean(), hidden.mean()))

# --- 模型前向+反向 --- #
net = Net(aff_classes=36, use_sam=True, sam_chunk=4).cuda().train()
exo, ego, label = exo.cuda(), ego.cuda(), label.cuda().long()
ego_sam, amodal, hidden = ego_sam.cuda(), amodal.cuda(), hidden.cuda()
masks, logits, loss_proto, loss_con, amodal_pred = net(exo, ego, label, (1, 0), sam_img=ego_sam)
print("amodal_pred:", tuple(amodal_pred.shape))
p = torch.sigmoid(amodal_pred)
w = 1.0 + 1.0 * hidden
L = F.binary_cross_entropy(p, amodal, weight=w) + (1 - (2*(p*amodal).sum((1,2,3))+1)/((p+amodal).sum((1,2,3))+1)).mean()
total = logits['aff_ego'].float().mean()*0 + L + loss_con.mean()
total.backward()
tr = sum(q.numel() for q in net.parameters() if q.requires_grad and q.grad is not None)
print("backward OK | L_amodal %.4f | params-with-grad %.2fM | peak %.2f GB"
      % (float(L), tr/1e6, torch.cuda.max_memory_allocated()/1e9))

# --- test_forward --- #
net.eval()
ts = TestDataOcc(image_root=f"{DR}/testset/egocentric", crop_size=224,
                 divide="Seen", mask_root=f"{DR}/testset/GT")
img, lb, es, mp = ts[0]
cam, ap = net.test_forward(img.unsqueeze(0).cuda(), torch.tensor([lb]).cuda(), es.unsqueeze(0).cuda())
print("test_forward | cam", tuple(cam.shape), "amodal_pred", tuple(ap.shape))
print("SMOKE OK")
