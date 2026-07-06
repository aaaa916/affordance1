"""
在线 SAM 分支(设计方案 §4.2 / §4.2.1)

冻结 SAM(ViT-B)图像编码器当高清特征骨干,叠加:
  - 类别条件(SAM3 语言侧的 v1 降级):nn.Embedding → FiLM 调制 SAM 特征
  - Adapter(可训):在冻结特征后做轻量适配
  - 融合:SAM(64²×256) + DINO-ego 上采(64²×384) + CAM 先验(64²×1) → 1×1conv
  - 高清头(可训):→ 64²×1 logits(amodal 预测)

设计取舍:SAM 全程 no_grad(Adapter 接在编码器**输出之后**,不插层内),
所以 batch16@1024² 也不用存编码器内部激活 → ViT-B 在线显存可控。
CAM 当空间先验喂融合 → 在两个同类刀刃里只补 CAM 指向的目标(抗 §3.3 诱饵)。
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/affordance/segment-anything")
from segment_anything import sam_model_registry  # noqa: E402

# SAM 官方像素归一化(作用在 0-255 RGB 上)
SAM_PIXEL_MEAN = [123.675, 116.28, 103.53]
SAM_PIXEL_STD = [58.395, 57.12, 57.375]
SAM_IMG_SIZE = 1024
SAM_FEAT_DIM = 256          # ViT neck 输出通道
SAM_FEAT_HW = 64            # 1024/16


class FiLM(nn.Module):
    """类别条件调制:feat = feat*(1+γ) + β,γ/β 由类别嵌入产生。"""
    def __init__(self, emb_dim, feat_ch):
        super().__init__()
        self.to_scale = nn.Linear(emb_dim, feat_ch)
        self.to_shift = nn.Linear(emb_dim, feat_ch)
        nn.init.zeros_(self.to_scale.weight); nn.init.zeros_(self.to_scale.bias)
        nn.init.zeros_(self.to_shift.weight); nn.init.zeros_(self.to_shift.bias)

    def forward(self, feat, emb):                # feat [B,C,H,W], emb [B,E]
        g = self.to_scale(emb)[:, :, None, None]
        b = self.to_shift(emb)[:, :, None, None]
        return feat * (1 + g) + b


class SamBranch(nn.Module):
    def __init__(self, sam_type="vit_b",
                 sam_ckpt="/root/affordance/weights/sam_vit_b_01ec64.pth",
                 aff_classes=36, dino_dim=384, emb_dim=256, fuse_dim=256,
                 freeze_sam=True, sam_chunk=4):
        super().__init__()
        sam = sam_model_registry[sam_type](checkpoint=sam_ckpt)
        self.sam_encoder = sam.image_encoder      # -> [B,256,64,64]
        self.freeze_sam = freeze_sam
        self.sam_chunk = sam_chunk                # 分块过编码器,封顶显存峰值
        if freeze_sam:
            for p in self.sam_encoder.parameters():
                p.requires_grad_(False)
            self.sam_encoder.eval()

        self.register_buffer("pix_mean", torch.tensor(SAM_PIXEL_MEAN).view(1, 3, 1, 1))
        self.register_buffer("pix_std", torch.tensor(SAM_PIXEL_STD).view(1, 3, 1, 1))

        # --- 类别条件 + Adapter(可训) --- #
        self.cat_emb = nn.Embedding(aff_classes, emb_dim)
        self.film = FiLM(emb_dim, SAM_FEAT_DIM)
        self.adapter = nn.Sequential(
            nn.Conv2d(SAM_FEAT_DIM, SAM_FEAT_DIM, 3, 1, 1),
            nn.BatchNorm2d(SAM_FEAT_DIM), nn.ReLU(True),
        )

        # --- 融合(可训):SAM256 + DINO384 + CAM1 --- #
        self.fuse = nn.Sequential(
            nn.Conv2d(SAM_FEAT_DIM + dino_dim + 1, fuse_dim, 1), nn.BatchNorm2d(fuse_dim), nn.ReLU(True),
            nn.Conv2d(fuse_dim, fuse_dim, 3, 1, 1), nn.BatchNorm2d(fuse_dim), nn.ReLU(True),
        )
        # --- 高清头(可训) --- #
        self.head = nn.Sequential(
            nn.Conv2d(fuse_dim, fuse_dim // 2, 3, 1, 1), nn.BatchNorm2d(fuse_dim // 2), nn.ReLU(True),
            nn.Conv2d(fuse_dim // 2, 1, 1),
        )

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_sam:                       # 冻结编码器恒为 eval(不更新 BN/统计)
            self.sam_encoder.eval()
        return self

    def encode_sam(self, ego_sam):
        """ego_sam: [B,3,1024,1024] 0-255 RGB float。返回 [B,256,64,64]。
        冻结时分块(sam_chunk)过编码器,把显存峰值封顶,避免大 batch OOM。"""
        x = (ego_sam - self.pix_mean) / self.pix_std
        if not self.freeze_sam:
            return self.sam_encoder(x)
        with torch.no_grad():
            outs = [self.sam_encoder(x[i:i + self.sam_chunk])
                    for i in range(0, x.shape[0], self.sam_chunk)]
        return torch.cat(outs, dim=0)

    def forward(self, ego_sam, dino_ego, cam, aff_label):
        """
        ego_sam  : [B,3,1024,1024] 0-255 RGB   (SAM 输入)
        dino_ego : [B,384,14,14]               (DINO-ego 特征,来自 LOCATE)
        cam      : [B,14,14] 或 [B,1,14,14]     (gt_ego_cam 空间先验,已归一化)
        aff_label: [B] long
        返回 logits [B,1,64,64](未过 sigmoid)
        """
        feat = self.encode_sam(ego_sam)                       # [B,256,64,64]
        emb = self.cat_emb(aff_label)                         # [B,256]
        feat = self.film(feat, emb)
        feat = self.adapter(feat)

        dino_up = F.interpolate(dino_ego, size=(SAM_FEAT_HW, SAM_FEAT_HW),
                                mode="bilinear", align_corners=False)
        if cam.dim() == 3:
            cam = cam.unsqueeze(1)
        cam_up = F.interpolate(cam, size=(SAM_FEAT_HW, SAM_FEAT_HW),
                               mode="bilinear", align_corners=False)

        fused = self.fuse(torch.cat([feat, dino_up, cam_up], dim=1))
        return self.head(fused)                               # [B,1,64,64]


# ----------------------------- 自测 ----------------------------- #
if __name__ == "__main__":
    torch.cuda.set_device("cuda:0")
    B = 16
    br = SamBranch(sam_type="vit_b", sam_chunk=4).cuda().train()
    ego_sam = torch.rand(B, 3, 1024, 1024).cuda() * 255
    dino = torch.randn(B, 384, 14, 14).cuda()
    cam = torch.rand(B, 14, 14).cuda()
    lbl = torch.randint(0, 36, (B,)).cuda()

    out = br(ego_sam, dino, cam, lbl)
    print("out", tuple(out.shape))                            # 期望 [B,1,64,64]

    # 只 Adapter/融合/头/emb 可训,SAM 编码器冻结
    n_train = sum(p.numel() for p in br.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in br.parameters() if not p.requires_grad)
    print(f"trainable={n_train/1e6:.2f}M  frozen(SAM)={n_frozen/1e6:.2f}M")

    # 反传 + 显存(验证 ViT-B 在线可行性)
    loss = out.mean()
    loss.backward()
    assert br.cat_emb.weight.grad is not None
    assert all(p.grad is None for p in br.sam_encoder.parameters())
    print(f"backward OK | peak GPU {torch.cuda.max_memory_allocated()/1e9:.2f} GB @ B={B}")
    print("SamBranch self-test OK")
