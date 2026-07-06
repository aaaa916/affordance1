#!/usr/bin/env bash
# 分层打包，便于迁移到新 GPU 服务器
# 用法: bash scripts/pack_migration.sh [输出目录，默认 /root/autodl-tmp/migration_pack]

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/root/autodl-tmp/migration_pack}"
mkdir -p "$OUT"

echo "=== affordance 迁移打包 ==="
echo "输出目录: $OUT"
echo

# 1) 代码 + 文档（适合 GitHub，~几十 MB）
echo "[1/3] 打包代码与文档 ..."
tar -czf "$OUT/affordance-code.tar.gz" \
  -C "$ROOT" \
  --exclude='weights' \
  --exclude='LOCATE-main/save_models' \
  --exclude='LOCATE-main/logs' \
  --exclude='LOCATE-main/viz_occ' \
  --exclude='LOCATE-main/*_gt.t7' \
  --exclude='.cursor' \
  --exclude='segment-anything/.git' \
  PROJECT_STATUS.md QUICK_REFERENCE.md EVALUATION_RESULTS.md \
  设计方案_SAM遮挡可供性.md MIGRATION.md .gitignore \
  LOCATE-main segment-anything scripts 2>/dev/null || \
tar -czf "$OUT/affordance-code.tar.gz" \
  -C "$ROOT" \
  --exclude='weights' \
  --exclude='LOCATE-main/save_models' \
  --exclude='LOCATE-main/logs' \
  --exclude='LOCATE-main/viz_occ' \
  --exclude='.cursor' \
  PROJECT_STATUS.md QUICK_REFERENCE.md EVALUATION_RESULTS.md \
  设计方案_SAM遮挡可供性.md MIGRATION.md .gitignore \
  LOCATE-main segment-anything scripts

# 2) 必要模型权重（~600 MB）
echo "[2/3] 打包必要 checkpoint + SAM-B ..."
tar -czf "$OUT/affordance-models.tar.gz" \
  -C "$ROOT" \
  weights/sam_vit_b_01ec64.pth \
  LOCATE-main/save_models/20260703_111004/best_model_3_1.251_0.399_1.143.pth \
  LOCATE-main/save_models/occ_20260705_085723/best_occ_1_1.658_0.369_0.86.pth

# 3) V2 伪标签（~2.7 GB，单独传）
if [[ -d /root/autodl-tmp/amodal_labels_seen_v2 ]]; then
  echo "[3/3] 打包 V2 伪标签（较大，请耐心等待）..."
  tar -czf "$OUT/amodal_labels_seen_v2.tar.gz" \
    -C /root/autodl-tmp amodal_labels_seen_v2
else
  echo "[3/3] 跳过: /root/autodl-tmp/amodal_labels_seen_v2 不存在"
fi

echo
echo "=== 完成 ==="
ls -lh "$OUT"
echo
echo "AGD20K 数据集 (6.7G) 未打包 — 新服务器按 LOCATE README 重新下载即可。"
echo "SAM-H (2.4G) 未打包 — 仅离线造标签需要，可按需单独传或重下。"
du -sh "$OUT"/* 2>/dev/null || true
