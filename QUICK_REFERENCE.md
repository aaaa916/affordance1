# 快速参考手册

## 🎯 最关键的信息

### 最佳模型
```
路径: /root/affordance/LOCATE-main/save_models/occ_20260705_085723/best_occ_1_1.658_0.369_0.86.pth
配置: λ=0.3, epoch 1, V2 伪标签
性能: AMODAL KLD 1.658 (比 baseline 2.127 提升 22%)
```

### 数据位置（必须遵守）
```
AGD20K 数据集: /root/autodl-tmp/public/public-a/AGD20K/
V2 伪标签:    /root/autodl-tmp/amodal_labels_seen_v2/
SAM 权重:     /root/affordance/weights/sam_vit_b_01ec64.pth

⚠️ 所有数据必须在 /root/autodl-tmp/ 下，不能在 /root/ 里
```

---

## 📝 常用命令

### 评估最佳模型
```bash
cd /root/affordance/LOCATE-main
conda activate locate37

# 干净测试集
python tools/eval_occ.py \
  --data_root /root/autodl-tmp/public/public-a/AGD20K/ \
  --amodal_root /root/autodl-tmp/amodal_labels_seen_v2 \
  --divide Seen \
  --ckpt save_models/occ_20260705_085723/best_occ_1_1.658_0.369_0.86.pth \
  --sam_type vit_b \
  --sam_ckpt /root/affordance/weights/sam_vit_b_01ec64.pth

# 遮挡测试集 (IoU 0.2-0.7)
python tools/eval_occ.py \
  --data_root /root/autodl-tmp/public/public-a/AGD20K/ \
  --amodal_root /root/autodl-tmp/amodal_labels_seen_v2 \
  --divide Seen \
  --ckpt save_models/occ_20260705_085723/best_occ_1_1.658_0.369_0.86.pth \
  --sam_type vit_b \
  --sam_ckpt /root/affordance/weights/sam_vit_b_01ec64.pth \
  --occlude \
  --iou_range 0.2 0.7
```

> 参数: `--ckpt`（非 `--model_file`）、`--occlude`（非 `--eval_occlude`）、`--amodal_root` 必填。评估结果见 `EVALUATION_RESULTS.md`。

### 训练新模型
```bash
# 推荐配置 (λ=0.3)
CUDA_VISIBLE_DEVICES=0 python train_occ.py \
  --data_root /root/autodl-tmp/public/public-a/AGD20K/ \
  --divide Seen \
  --amodal_root /root/autodl-tmp/amodal_labels_seen_v2 \
  --lambda_amodal 0.3 \
  --epochs 15 \
  --batch_size 16 \
  --lr 0.001 \
  --gpu 0 \
  --sam_type vit_b \
  --sam_ckpt /root/affordance/weights/sam_vit_b_01ec64.pth
```

### 生成 V2 伪标签（如需重新生成）
```bash
python tools/build_amodal_labels_v2.py \
  --data_root /root/autodl-tmp/public/public-a/AGD20K/ \
  --divide Seen \
  --cam_ckpt save_models/xxx/best_14.pth \
  --sam_ckpt /root/affordance/weights/sam_vit_h_4b8939.pth \
  --output_dir /root/autodl-tmp/amodal_labels_seen_v2
```

---

## 📊 实验结果速查

| 模型 | Lambda | 伪标签 | AMODAL KLD | 改进 | 状态 |
|------|--------|--------|-----------|------|------|
| C-1 | 0.0 | V1 | 2.127 | baseline | - |
| B-1 | 1.0 | V1 | 3.187 | -50% | ❌ 失败 |
| λ=0.5 | 0.5 | V2 | 1.802 | +15% | ✅ 次优 |
| **λ=0.3** | **0.3** | **V2** | **1.658** | **+22%** | **🏆 最佳** |

---

## 🔑 核心参数

### 训练参数
```python
lambda_amodal = 0.3        # amodal 损失权重（最优）
epochs = 15                # 总轮数（实际 epoch 1 最佳）
batch_size = 16            # 批量大小
lr = 0.001                 # 学习率
sam_type = 'vit_b'         # SAM 模型类型
```

### V2 伪标签质量
```
总样本: 6929
通过: 6435 (92.9%)
Ambiguous: 0% (vs V1 的 64%)
可疑: 5.1% (仅面积异常)
```

---

## 🐛 常见问题

### GPU 错误
```bash
# ❌ 错误
CUDA_VISIBLE_DEVICES=1 python train_occ.py --gpu 1

# ✅ 正确
CUDA_VISIBLE_DEVICES=1 python train_occ.py --gpu 0
```

### 数据路径错误
```bash
# ❌ 错误
--data_root /root/AGD20K/

# ✅ 正确
--data_root /root/autodl-tmp/public/public-a/AGD20K/
```

---

## 📂 关键文件

```
代码:
  /root/affordance/LOCATE-main/train_occ.py
  /root/affordance/LOCATE-main/tools/eval_occ.py
  /root/affordance/LOCATE-main/tools/build_amodal_labels_v2.py

模型:
  /root/affordance/LOCATE-main/save_models/occ_20260705_085723/best_occ_1_1.658_0.369_0.86.pth

数据:
  /root/autodl-tmp/public/public-a/AGD20K/
  /root/autodl-tmp/amodal_labels_seen_v2/

日志:
  /root/affordance/LOCATE-main/logs/train_v2_lambda03_20260705_085722.log

文档:
  /root/affordance/PROJECT_STATUS.md (完整状态)
  /root/affordance/EVALUATION_RESULTS.md (评估结果)
  /root/affordance/设计方案_SAM遮挡可供性.md (技术方案)
  /root/affordance/QUICK_REFERENCE.md (本文件)
```

---

## ✅ 使用检查清单

使用最佳模型前：
- [ ] 确认数据在 `/root/autodl-tmp/` 下
- [ ] 确认 SAM 权重存在
- [ ] 确认模型文件路径正确
- [ ] 确认 GPU 可用（`nvidia-smi`）

训练新模型前：
- [ ] 确认 V2 伪标签已生成 (6435 samples)
- [ ] 确认所有路径正确
- [ ] 使用 `nohup` 后台运行
- [ ] 监控日志文件

---

**最后更新**: 2026-07-05 15:30
