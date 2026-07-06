# 评估结果 - λ=0.3 最佳模型

**模型**: occ_20260705_085723/best_occ_1_1.658_0.369_0.86.pth
**配置**: λ=0.3, epoch 1, V2 伪标签
**日期**: 2026-07-05

## 评估层级（重要）

本项目的 baseline **应是原版 LOCATE**，不是 C-1。

| 层级 | 模型 | 含义 |
|------|------|------|
| **主 baseline** | 原版 LOCATE (`train.py`) | 论文方法，仅 DINO 14×14 CAM，KLD/SIM/NSS |
| 内部消融 | C-1 (λ=0.0) | LOCATE + SAM 分支，**无** amodal 损失；CAM≈LOCATE，AMODAL 头未训练 |
| **提出方法** | λ=0.3 (V2) | LOCATE + SAM + amodal 监督 + 遮挡训练 |

**原版 LOCATE baseline（干净测试集）**:
- Checkpoint: `save_models/20260703_111004/best_model_3_1.251_0.399_1.143.pth`
- KLD / SIM / NSS = **1.251 / 0.399 / 1.143**（`train.py` 口径，epoch 3 最佳）

## 与 LOCATE baseline 对比（干净测试集）

| 模型 | 预测头 | KLD ↓ | SIM ↑ | NSS ↑ | vs LOCATE |
|------|--------|-------|-------|-------|-----------|
| **LOCATE（原版）** | CAM 14×14 | **1.251** | **0.399** | **1.143** | — |
| λ=0.3 | CAM 14×14 | 1.780 | 0.278 | 0.651 | 退化 |
| λ=0.3 | AMODAL 64×64 | 1.658 | 0.369 | 0.860 | 仍差于 LOCATE |
| C-1 (λ=0) | CAM 14×14 | 1.240 | 0.397 | 1.158 | ≈ LOCATE |
| C-1 (λ=0) | AMODAL 64×64 | 2.127 | 0.206 | −0.166 | 未训练，不可比 |

**诚实结论（干净集）**: 当前 SAM+amodal 方案在**干净 AGD20K 测试集上尚未超过原版 LOCATE**（1.658 vs 1.251）。SAM 的价值应主要在**遮挡场景**体现，需补跑 **LOCATE 在遮挡测试集上的 CAM 指标**作为公平对比。

## 遮挡测试集（λ=0.3，待与 LOCATE 遮挡 baseline 对比）

| 测试集 | AMODAL KLD | AMODAL SIM | AMODAL NSS |
|--------|-----------|-----------|-----------|
| 干净 | 1.658 | 0.369 | 0.860 |
| 遮挡 (IoU 0.2–0.7) | 1.380 | 0.419 | 1.124 |

> ⚠️ 此前文档误将 C-1 当作 baseline；C-1 仅是「加 SAM 但不训 amodal」的内部消融，不能替代 LOCATE。

## 分档遮挡评估（λ=0.3，AMODAL 头）

| 遮挡程度 | IoU 范围 | AMODAL KLD ↓ | AMODAL SIM ↑ | AMODAL NSS ↑ |
|---------|---------|-------------|-------------|-------------|
| 轻度 | 0.2–0.4 | 1.404 | 0.415 | 1.114 |
| 中度 | 0.4–0.6 | 1.393 | 0.411 | 1.107 |
| 重度 | 0.6–0.8 | 1.532 | 0.383 | 0.963 |
| 全范围 | 0.2–0.7 | 1.380 | 0.419 | 1.124 |

## 核心结论（修正版）

1. **主 baseline 是 LOCATE**（干净 KLD 1.251），C-1 只是内部消融
2. **干净集**: AMODAL 1.658 尚未 beat LOCATE；SAM 高清头的价值需在遮挡集上证明
3. **遮挡集**: λ=0.3 AMODAL 1.380，但缺少 LOCATE 遮挡 baseline（待补跑）
4. **SAM 分支角色**: 粗 CAM 在遮挡下退化；高清 AMODAL 头负责补全

## 待补实验

```bash
# 1. 原版 LOCATE 干净测试（主 baseline）
python test.py \
  --data_root /root/autodl-tmp/public/public-a/AGD20K/ \
  --model_file save_models/20260703_111004/best_model_3_1.251_0.399_1.143.pth

# 2. 原版 LOCATE 遮挡测试（公平对比，需 eval_occ --no_sam 或等价脚本）
# 对比 LOCATE CAM@occluded vs 本方法 AMODAL@occluded
```
