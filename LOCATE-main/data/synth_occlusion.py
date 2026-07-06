"""
合成遮挡 + 三掩码(设计方案 §3.2/§3.3)

给一张干净 Ego 图和它的 amodal 掩码,贴入一个遮挡物,产出:
    ego_occluded = 干净Ego 上硬覆盖 occluder     ← 唯一输入图
    occluder     = 遮挡物掩码(自己贴的,已知)     ← 只给 loss 标 hidden 加权
    visible      = amodal − occluder             ← 遮挡后还看得见
    hidden       = amodal ∩ occluder             ← 被盖住、要"脑补" (loss 重点)

约束(§3.2):
  - IoU(occluder, amodal) ∈ [lo, hi](默认 [0.2,0.7]);太小任务退化,太大无从推断
  - hidden ≠ ∅(确实盖住一部分 amodal),否则重采/丢弃
  - 贴合处边缘融合,减小合成痕迹

两类遮挡物(§3.3):
  - 'random' 异类:普通遮挡(patch 或真实 crop)
  - 'same'   同类诱饵:另一同类物体的可供性 crop → 自带可供性区域,是难点/价值
             诱饵靠网络机制(part_proto + CAM 先验)压制,GT 只含目标(方案A),
             故本模块**不**把 occluder 写进 GT,只在 hidden 上加权。

两档拟真度:
  - mode='patch':纯色/纹理多边形(先跑通、去风险)
  - mode='crop' :从 occluder_pool 采真实物体 crop(拟真、提点)

可离线预生成,也可在线(dataset __getitem__)每 epoch 随机合成做增广。
用 numpy + cv2,无 torch 依赖,便于两处复用。
"""
import numpy as np
import cv2


# ----------------------------- 遮挡物生成 ----------------------------- #
def make_patch_occluder(rng, size):
    """随机纯色/纹理多边形 patch。返回 (rgb HxWx3 uint8, mask HxW uint8{0,1}),画布=size。"""
    h, w = size
    canvas = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)

    kind = rng.choice(["poly", "ellipse", "rect"])
    if kind == "poly":
        k = rng.integers(3, 7)
        cx, cy = w * 0.5, h * 0.5
        ang = np.sort(rng.uniform(0, 2 * np.pi, size=k))
        rad = rng.uniform(0.3, 0.5, size=k) * min(h, w)
        pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    elif kind == "ellipse":
        cv2.ellipse(mask, (w // 2, h // 2),
                    (int(w * rng.uniform(0.3, 0.48)), int(h * rng.uniform(0.3, 0.48))),
                    float(rng.uniform(0, 180)), 0, 360, 1, -1)
    else:
        cv2.rectangle(mask, (int(w * 0.1), int(h * 0.1)), (int(w * 0.9), int(h * 0.9)), 1, -1)

    # 颜色 + 轻纹理
    color = rng.integers(30, 226, size=3)
    canvas[:] = color
    noise = rng.integers(-25, 26, size=(h, w, 3))
    canvas = np.clip(canvas.astype(np.int32) + noise, 0, 255).astype(np.uint8)
    return canvas, mask


def _iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum() + 1e-9
    return inter / union


def _feather(mask, ksize=5):
    """把 0/1 硬掩码羽化成 [0,1] 软 alpha,做边缘融合。"""
    a = cv2.GaussianBlur(mask.astype(np.float32), (ksize, ksize), 0)
    return np.clip(a, 0.0, 1.0)


# ----------------------------- 合成器 ----------------------------- #
class OcclusionSynthesizer:
    def __init__(self, iou_range=(0.2, 0.7), max_tries=25, feather=True,
                 scale_range=(0.5, 1.3), seed=None):
        self.lo, self.hi = iou_range
        self.max_tries = max_tries
        self.feather = feather
        self.scale_range = scale_range
        self.rng = np.random.default_rng(seed)

    def _resize_occluder(self, occ_rgb, occ_mask, target_area):
        """把遮挡物缩放到 面积 ≈ scale · target_area。"""
        cur = max(int(occ_mask.sum()), 1)
        scale = self.rng.uniform(*self.scale_range) * np.sqrt(target_area / cur)
        oh, ow = occ_mask.shape
        nh, nw = max(4, int(oh * scale)), max(4, int(ow * scale))
        r = cv2.resize(occ_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(occ_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        return r, m

    def synthesize(self, img_rgb, amodal, occluder=None):
        """
        img_rgb : HxWx3 uint8 (干净 Ego)
        amodal  : HxW uint8/{0,1} (目标完整答案)
        occluder: 可选 (rgb, mask);None 则用 patch 模式自造
        返回 dict(ego_occluded, occluder, visible, hidden, iou, coverage) 或 None(失败)
        """
        H, W = amodal.shape
        amodal = (amodal > 0).astype(np.uint8)
        am_area = int(amodal.sum())
        if am_area < 16:
            return None
        ys, xs = np.where(amodal)
        cy, cx = int(ys.mean()), int(xs.mean())

        for _ in range(self.max_tries):
            if occluder is None:
                base = int(np.sqrt(am_area)) * 2
                occ_rgb, occ_mask = make_patch_occluder(self.rng, (base, base))
            else:
                occ_rgb, occ_mask = occluder[0].copy(), (occluder[1] > 0).astype(np.uint8)
            occ_rgb, occ_mask = self._resize_occluder(occ_rgb, occ_mask, am_area)
            oh, ow = occ_mask.shape

            # 以 amodal 质心为中心,加抖动放置遮挡物
            jitter = 0.5 * np.sqrt(am_area)
            px = int(cx - ow / 2 + self.rng.uniform(-jitter, jitter))
            py = int(cy - oh / 2 + self.rng.uniform(-jitter, jitter))

            # 放到整幅画布上(裁掉越界部分)
            occ_full = np.zeros((H, W), np.uint8)
            rgb_full = np.zeros((H, W, 3), np.uint8)
            x0, y0 = max(0, px), max(0, py)
            x1, y1 = min(W, px + ow), min(H, py + oh)
            if x1 <= x0 or y1 <= y0:
                continue
            sx0, sy0 = x0 - px, y0 - py
            occ_full[y0:y1, x0:x1] = occ_mask[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
            rgb_full[y0:y1, x0:x1] = occ_rgb[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]

            hidden = np.logical_and(occ_full, amodal)
            if hidden.sum() == 0:                      # hidden ≠ ∅ 校验
                continue
            iou = _iou(occ_full, amodal)
            if not (self.lo <= iou <= self.hi):        # IoU ∈ [lo,hi] 采样
                continue

            # --- 硬覆盖合成(带边缘融合) --- #
            if self.feather:
                alpha = _feather(occ_full)[..., None]
            else:
                alpha = occ_full[..., None].astype(np.float32)
            ego_occluded = (img_rgb * (1 - alpha) + rgb_full * alpha).astype(np.uint8)

            visible = np.logical_and(amodal, np.logical_not(occ_full)).astype(np.uint8)
            return {
                "ego_occluded": ego_occluded,
                "occluder": occ_full.astype(np.uint8),
                "visible": visible,
                "hidden": hidden.astype(np.uint8),
                "iou": float(iou),
                "coverage": float(hidden.sum() / (am_area + 1e-9)),  # 目标被盖比例(遮挡程度)
            }
        return None


# ----------------------------- 自测 ----------------------------- #
if __name__ == "__main__":
    import os
    rng = np.random.default_rng(0)
    img = (rng.random((320, 320, 3)) * 60 + 100).astype(np.uint8)
    amodal = np.zeros((320, 320), np.uint8)
    cv2.circle(amodal, (160, 160), 70, 1, -1)          # 假目标

    syn = OcclusionSynthesizer(iou_range=(0.2, 0.7), seed=1)
    ok = 0
    for i in range(8):
        r = syn.synthesize(img, amodal)
        if r is None:
            print(f"try {i}: FAIL"); continue
        ok += 1
        print(f"try {i}: iou={r['iou']:.2f} coverage={r['coverage']:.2f} "
              f"hidden_px={int(r['hidden'].sum())}")
    # 存一张montage看效果
    r = syn.synthesize(img, amodal)
    if r is not None:
        vis = np.concatenate([
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(r["ego_occluded"], cv2.COLOR_RGB2BGR),
            cv2.cvtColor((amodal * 255)[..., None].repeat(3, 2), cv2.COLOR_RGB2BGR),
            cv2.cvtColor((r["hidden"] * 255)[..., None].repeat(3, 2), cv2.COLOR_RGB2BGR),
        ], axis=1)
        out = os.path.join(os.path.dirname(__file__), "_synth_selftest.jpg")
        cv2.imwrite(out, vis)
        print("montage ->", out)
    print(f"OK {ok}/8")
