# 服务器迁移指南

当前项目**不是 git 仓库**，总数据约 **18 GB**。不建议全部上传 GitHub。

## 体积一览

| 内容 | 路径 | 大小 | 迁移方式 |
|------|------|------|---------|
| 代码 + 文档 + SAM 源码 | `/root/affordance/` | ~100 MB | **GitHub 私有仓库** |
| 必要 checkpoint | `save_models/` 精选 | ~600 MB | tar 或网盘 |
| SAM-B 权重 | `weights/sam_vit_b_01ec64.pth` | 358 MB | 含在上项，或 Meta 重下 |
| SAM-H 权重 | `weights/sam_vit_h_4b8939.pth` | 2.4 GB | 仅造伪标签需要，可重下 |
| V2 伪标签 | `/root/autodl-tmp/amodal_labels_seen_v2/` | 2.7 GB | **必须单独传** |
| AGD20K 数据集 | `/root/autodl-tmp/public/public-a/AGD20K/` | 6.7 GB | **新服务器重新下载** |

## 推荐方案（GitHub + 大文件网盘）

### 为什么不用 GitHub 传全部？

- GitHub 单文件限制 100 MB，仓库建议 < 1 GB
- `.pth` checkpoint、SAM 权重、伪标签、数据集都不适合 git
- **GitHub 只同步代码**；大文件用 tar + 网盘/scp

### Step 1：本机打包

```bash
cd /root/affordance
bash scripts/pack_migration.sh
# 输出到 /root/autodl-tmp/migration_pack/
```

生成三个文件：

| 文件 | 内容 | 约 |
|------|------|-----|
| `affordance-code.tar.gz` | 代码、文档、脚本 | 50 MB |
| `affordance-models.tar.gz` | LOCATE baseline + 最佳 occ + SAM-B | 600 MB |
| `amodal_labels_seen_v2.tar.gz` | V2 伪标签 | 2.7 GB |

### Step 2：代码 → GitHub（持续同步）

```bash
cd /root/affordance
git init
git add .gitignore MIGRATION.md PROJECT_STATUS.md QUICK_REFERENCE.md \
  EVALUATION_RESULTS.md 设计方案_SAM遮挡可供性.md scripts/ LOCATE-main/
# segment-anything 已在目录中；也可新机器 git clone facebookresearch/segment-anything
git commit -m "Initial: LOCATE+SAM occlusion affordance project"

# 在 GitHub 创建私有仓库后：
git remote add origin git@github.com:<你>/<仓库名>.git
git branch -M main
git push -u origin main
```

后续改代码：`git push` 即可两边同步。

### Step 3：大文件 → 新服务器

任选其一：

**A. AutoDL 网盘**（两台都是 AutoDL 最省事）

- 本机：把 `migration_pack/` 上传到 AutoDL 网盘
- 新实例：从网盘下载解压

**B. scp / rsync**（有 SSH 直连）

```bash
# 在本机执行，把打包目录传到新服务器
scp -r /root/autodl-tmp/migration_pack user@新服务器:/root/
```

**C. 对象存储 / 网盘**（阿里云 OSS、百度网盘、Google Drive）

- 上传三个 tar.gz，新服务器 wget/curl 下载

### Step 4：新服务器解压与目录布局

```bash
# 代码
mkdir -p /root/affordance && tar -xzf affordance-code.tar.gz -C /root/affordance

# 模型（解压到 affordance 根目录，保持相对路径）
tar -xzf affordance-models.tar.gz -C /root/affordance

# 伪标签（必须在 autodl-tmp）
mkdir -p /root/autodl-tmp
tar -xzf amodal_labels_seen_v2.tar.gz -C /root/autodl-tmp

# AGD20K — 重新下载（见 LOCATE-main/README.md）
# 放到 /root/autodl-tmp/public/public-a/AGD20K/
```

### Step 5：新服务器环境

```bash
conda create -n locate37 python=3.7 -y
conda activate locate37
cd /root/affordance/LOCATE-main && pip install -r requirements.txt
pip install torch torchvision  # 按 CUDA 版本安装

# 验证
python test.py \
  --data_root /root/autodl-tmp/public/public-a/AGD20K/ \
  --model_file save_models/20260703_111004/best_model_3_1.251_0.399_1.143.pth
```

## 最小迁移清单（省流量）

若带宽有限，只传这些也能继续实验：

1. `affordance-code.tar.gz` — 代码
2. `affordance-models.tar.gz` — 两个 best checkpoint + SAM-B
3. `amodal_labels_seen_v2.tar.gz` — 伪标签
4. 新机器重下 AGD20K +（可选）SAM-H

## 不必迁移的内容

- `save_models/occ_20260704_103105/` 下多个中间 checkpoint（已有 best）
- `LOCATE-main/logs/` — 日志已在文档中摘要
- `sam_vit_h_4b8939.pth` — 除非要重新跑 `build_amodal_labels_v2.py`
- `Seen_gt.t7` — 评测时会自动重新生成

## 两台服务器持续同步

| 内容 | 方式 |
|------|------|
| 代码改动 | GitHub push / pull |
| 新 checkpoint | 手动 tar 上传或 OSS；不进 git |
| 数据集 / 伪标签 | 一次性迁移，一般不频繁变 |
