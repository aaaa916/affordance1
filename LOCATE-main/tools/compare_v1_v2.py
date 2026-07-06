"""对比 V1 (point-prompted) vs V2 (everything mode) 在相同样本上的质量。"""
import json
import sys

v1_path = sys.argv[1]  # /root/autodl-tmp/amodal_labels_seen/build_stats.json
v2_path = sys.argv[2]  # /tmp/amodal_v2_test100/build_stats_v2.json

with open(v1_path) as f:
    v1_all = json.load(f)
with open(v2_path) as f:
    v2 = json.load(f)

# 构建 V2 样本的 key 集合
v2_keys = {(s['aff'], s['obj'], s['name']) for s in v2['samples']}
v2_map = {(s['aff'], s['obj'], s['name']): s for s in v2['samples']}

# 从 V1 中找到相同样本
v1_samples = []
for s in v1_all['samples']:
    key = (s['aff'], s['obj'], s['name'])
    if key in v2_keys:
        v1_samples.append(s)

v1_map = {(s['aff'], s['obj'], s['name']): s for s in v1_samples}

print("=" * 60)
print("V1 vs V2 质量对比 (相同 {} 张样本)".format(len(v2_keys)))
print("=" * 60)

# 统计通过情况
v1_passed = len(v1_samples)
v2_passed = len(v2['samples'])
print(f"V1 通过: {v1_passed}/{len(v2_keys)} ({100*v1_passed/len(v2_keys):.1f}%)")
print(f"V2 通过: {v2_passed}/{len(v2_keys)} ({100*v2_passed/len(v2_keys):.1f}%)")

# CAM IoU 对比
v1_ious = [s['cam_iou'] for s in v1_samples]
v2_ious = [s['cam_iou'] for s in v2['samples']]

print(f"\nCAM IoU 分布:")
print(f"  V1: min={min(v1_ious):.3f} med={sorted(v1_ious)[len(v1_ious)//2]:.3f} max={max(v1_ious):.3f}")
print(f"  V2: min={min(v2_ious):.3f} med={sorted(v2_ious)[len(v2_ious)//2]:.3f} max={max(v2_ious):.3f}")

# 可疑样本对比
v1_suspects = []
for s in v1_samples:
    reasons = []
    if s['cam_iou'] < 0.15:
        reasons.append('low_iou')
    if s.get('margin', 1.0) < 0.1:
        reasons.append('ambiguous')
    if reasons:
        v1_suspects.append((s, reasons))

v2_suspects = []
for s in v2['samples']:
    reasons = []
    if s['cam_iou'] < 0.15:
        reasons.append('low_iou')
    if reasons:
        v2_suspects.append((s, reasons))

print(f"\n可疑样本 (cam_iou<0.15 或 margin<0.1):")
print(f"  V1: {len(v1_suspects)}/{v1_passed} ({100*len(v1_suspects)/v1_passed:.1f}%)")
print(f"  V2: {len(v2_suspects)}/{v2_passed} ({100*len(v2_suspects)/v2_passed:.1f}%)")

# Margin 分布 (只有 V1 有)
v1_margins = [s.get('margin', 1.0) for s in v1_samples]
v1_ambiguous = sum(1 for m in v1_margins if m < 0.1)
print(f"\nV1 ambiguous (margin<0.1): {v1_ambiguous}/{v1_passed} ({100*v1_ambiguous/v1_passed:.1f}%)")
print(f"   → V2 无此问题 (everything mode 候选数更多)")

# 逐样本对比:在两者都通过的样本上
common_keys = set(v1_map.keys()) & set(v2_map.keys())
print(f"\n两者都通过的样本: {len(common_keys)} 张")

iou_diffs = []
for key in common_keys:
    v1_s = v1_map[key]
    v2_s = v2_map[key]
    diff = v2_s['cam_iou'] - v1_s['cam_iou']
    iou_diffs.append(diff)

if iou_diffs:
    avg_diff = sum(iou_diffs) / len(iou_diffs)
    better = sum(1 for d in iou_diffs if d > 0.05)
    worse = sum(1 for d in iou_diffs if d < -0.05)
    print(f"  CAM IoU 差异 (V2 - V1):")
    print(f"    平均: {avg_diff:+.3f}")
    print(f"    V2 明显更好 (Δ>0.05): {better}/{len(common_keys)} ({100*better/len(common_keys):.1f}%)")
    print(f"    V2 明显更差 (Δ<-0.05): {worse}/{len(common_keys)} ({100*worse/len(common_keys):.1f}%)")

# 噪声估计
v1_suspicious_rate = len(v1_suspects) / v1_passed
v2_suspicious_rate = len(v2_suspects) / v2_passed
print(f"\n质量估计:")
print(f"  V1 高质量样本: ~{100*(1-v1_suspicious_rate):.1f}%")
print(f"  V2 高质量样本: ~{100*(1-v2_suspicious_rate):.1f}%")
print(f"  质量提升: {100*(v2_suspicious_rate - v1_suspicious_rate):+.1f} 百分点")

print("\n结论:")
if v2_suspicious_rate < v1_suspicious_rate * 0.7:
    print("  ✅ V2 质量明显更好，推荐全量生成")
elif v2_suspicious_rate < v1_suspicious_rate:
    print("  ✓ V2 质量略好，可考虑全量生成")
else:
    print("  ⚠ V2 未显著改善，建议保留 V1 或尝试其他方案")
