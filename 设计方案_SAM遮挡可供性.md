# 设计方案：SAM 迁移到可供性遮挡定位（LOCATE + 合成遮挡 + amodal 补全）

> 本文件是**定盘的设计文档**,给后续改代码用。觉得乱时回来看第 1、2 节即可。
> 前提:`LOCATE-main/` 原版 LOCATE;`segment-anything/` 为 SAM v1 源码(无权重);**条件注入采用 SAM3 语言侧**。
> 定位(老实命名):**合成遮挡下,以 SAM 高清特征 + 精修伪标签做 amodal 补全的可供性定位**。不是复现 A2A,是把 SAM 的两种用法迁过来 + 用合成设定省掉 Agent。

---

## 1. 核心心智模型(先记这个)

> **SAM 出现两次,但从不同时出现。一次是"开工前离线造标签(工具)",一次是"训练时在线当骨干(特征)"。**

- **离线**:SAM 是工具,把粗 CAM 变成高清"标准答案",造完存盘。
- **在线**:SAM 是冻结的高清特征提取器,只出特征,不造标签。

记住这条"离线造标签 / 在线出特征"的分界线,方案就不乱。

## 2. 三步数据流(脑子里只装这张图)

```
【第0步·离线,只做一次】造数据
  干净Ego → CAM(在哪) + SAM精修(描边) → 高清"完整答案"掩码(amodal)
          → 合成贴遮挡物 → 存(遮挡图, amodal, occluder位置)

【第1步·训练】
  Exo×3 ─DINO(14×14)─► 原LOCATE跨视角/KMeans part_proto        ← 不动
  Ego(遮挡)─┬─DINO(14×14)──┐
            └─SAM3骨干(64×64,冻结)+Adapter─┐
                          上采DINO→64  融合 ► 高清头 ► 64×64预测
       预测 vs amodal(完整答案) → 被遮挡处(hidden)罚重点

【第2步·评测】
  原 testset,用 LOCATE 原 KLD/SIM/NSS 指标。
```

**其余(Adapter 插哪、融合尺度、loss 公式)都是第1步内部细节,见后文。**

---

## 3. 阶段0:离线造高清 amodal 伪标签

**输入**:trainset 的干净 Ego 图(trainset 无像素 GT,所以必须自造)。
**产物**:每张 Ego 对应 `(遮挡图 Ego_occluded, amodal 掩码, occluder 掩码)`,离线存盘。

> **离线只产第一人称(Ego)**:Exo×3 在离线阶段**完全不参与**——它只在训练时喂 DINO→KMeans 出 `part_proto`(跨视角辅助信号,**永远不需要像素监督**,不是预测目标)。所以造标签只造 Ego,给 Exo 造标签没有意义。这与 §4.1"SAM 只跑 Ego"是一体两面:在线只跑 Ego,离线也只造 Ego。

### 3.1 造"完整答案"(amodal)
```
1) 干净Ego → 跑一次 LOCATE 前向 → CAM(14×14)          # CAM 说"在哪"
2) CAM 峰值点/外接框 → 当 point/box prompt 喂 SAM      # 无 Agent,CAM 当种子
3) SAM 出高清掩码(64×64+)                               # SAM 说"精确边界"
4) 门控裁回交互区域: amodal = SAM_mask ∩ (CAM>阈值)     # ★ 必须,见下
```
> ★ **可供性特有坑**:SAM 分割的是**整个物体**,可供性要的是**交互区域(子部位)**。不门控会把整只杯子圈进去。用 CAM 把 SAM 掩码裁回交互区域。

> 造标签用的 SAM 可以用大号(ViT-H / SAM3)追求质量,与在线骨干用哪个**互不影响**。

> **这套用法沿用 amodal-SAM 的成熟打法**:SAM 本身不是 amodal(只分割看得见的部分),这类工作都是「**离线**用 SAM 分完整可见形状 + **合成贴遮挡**造出免费 amodal 配对」当数据引擎,再「**在线**冻结 SAM 编码器 + 可训解码器/Adapter 学补全」。本方案就是把这 A+B 两用法搬到可供性场景,唯一增补是 **CAM 门控**这个可供性特有环节(裁子部位)。

> ★ **"高清"是伪标签,不是真值**:这张高清 amodal 的**边界精度**来自 SAM(真高清、可信),但**位置/范围(圈哪、圈多大)**只有 CAM 的 14×14 粗定位精度。所以它是"边界清晰、范围近似"的**伪标签**,质量天花板 = `CAM 定位 × SAM 边界`(见 §7)。它当"自举伪标签"用(带质控),别当"高清真值"用——本方案主打抗遮挡,不刷清晰 testset。

### 3.2 合成遮挡 + 三掩码
```
Ego_occluded = 干净Ego 上贴 occluder   # 硬覆盖合成
occluder  = 遮挡物掩码(已知,自己贴的)
visible   = amodal − occluder      # 遮挡后还看得见的
hidden    = amodal ∩ occluder      # 被盖住、要"脑补"的  ← loss 重点
```

**遮挡范式(拍板)**:第一人称**场景/物体遮挡**——干净 Ego 上贴入**别的物体**把目标盖住一部分,**不是**交互(手/被操作物)遮挡。据此设计遮挡物:

- **两档拟真度**:先 `纯色/纹理 patch` 跑通(去风险),再换 `真实物体 crop`(拟真、TAOS 式)提点。
- **两类遮挡物**:
  - `随机物体`(异类)——普通遮挡;
  - `同类物体`(如另一把刀)——自带可供性区域,构成**诱饵**(见 §3.3),是本设定的难点与价值。
- **IoU 约束采样**:`IoU(occluder, amodal) ∈ [0.2, 0.7]` ——太小(<0.2)几乎没遮到、任务退化;太大(>0.7)目标被埋没、无从推断。
- **合法性校验**:合成后必须 `hidden ≠ ∅`(确实盖住了一部分 amodal),否则丢弃重采;贴合处做**边缘融合**减小合成痕迹(缩小 §7 的合成-真实域差)。

### 3.3 同类遮挡的诱饵可供性 + 标注口径(拍板)

同类遮挡物(如刀 A 被另一把刀 B 盖住)**自己也有可供性区域**(B 的刀刃/刀柄),完整露在画面里,会诱导模型误点。**GT 标谁?拍板:只标目标实例(方案 A)。**

| | **方案 A:只标目标实例(采用)** | 方案 B:标图内所有同类 |
| :--- | :--- | :--- |
| GT 内容 | 只有目标 A 的完整 amodal(含被 B 盖住那半) | A+B 的可供性都算对 |
| 与流水线一致性 | **天然一致**:amodal 在**贴 B 之前**的干净图上算,里面根本没有 B → GT 天生只含 A | 不一致,须额外给遮挡物造标签 |
| 任务性质 | **抗遮挡 + 抗诱饵**:补出 A 被盖部分、**不去点 B** | 退化为类别显著性,遮挡/诱饵难度被抹掉 |

- **为什么选 A**:① 离线流水线天然只产 A,零成本;② 同类遮挡的价值就在诱饵,标了 B 诱饵就不成立;③ 立意是第一人称抗遮挡,A 自洽。
- **抑制诱饵靠网络机制,不靠标注**:`part_proto`(目标部位原型)+ `CAM→融合空间先验`(§4.2)合力锁目标实例,让高清头在"两把刀刃"里只补 CAM 指向的那把。
- ⚠️ **B 区域不硬标负例**:B 的刀刃客观上也是刀刃,硬标"背景/负样本"会教出"刀刃不是可供性"的错误概念。正确做法是让它**只是"未被 GT 覆盖"的隐式负**,靠先验区分实例,而非显式否定。

---

## 4. 阶段1:模型与训练

### 4.1 架构决策(拍板,可改)
| 决策 | 选择 | 理由 |
| :--- | :--- | :--- |
| 是否替换 DINO | **否,并联加 SAM 分支** | LOCATE 弱监督核心(Exo→Ego 的 KMeans part_proto)全建在 DINO 上,拆了要重写 |
| SAM 跑哪些图 | **只跑 Ego** | Exo 只喂粗粒度 KMeans,不需要高清;省显存(4张→1张/样本) |
| 融合尺度 | **64×64** | DINO ego 上采 14→64,与 SAM 原生 64 拼接,loss 在 64 上算 |
| 目标实例锁定 | **CAM(14×14)当空间先验喂融合** | 在线版"CAM 门控";在两个同类刀刃里只补 CAM 指向的目标,抗 §3.3 诱饵 |
| 监督目标 | **完整 amodal(不减遮挡)** | 见 4.3,这是成败关键 |

### 4.2 SAM3 语言侧条件注入(替代 A2A 文本条件)
目的:让冻结的 SAM3 适配"任务导向可供性定位",并**顺带修 LOCATE 的 train/test 不一致**。
```
可供性类别(如 "hold"/"cut") → SAM3 语言编码器(冻结) → 文本特征
      → 通过 Adapter 注入 SAM3 的视觉/融合/解码模块(文本条件视觉提示注入)
冻结: SAM3 图像编码器 + 语言编码器
可训: 插入的 Adapter + 下面的 LOCATE 头/融合/高清头
```
> SAM3 的具体模块名(语言编码器/融合模块接口)**须拿到 SAM3 真源码后核对**,本文按"语言编码器 + Adapter 注入"的通用形态设计。
> 若最终只能用 SAM v1:把"文本条件"降级为 `nn.Embedding(aff_classes)` 类别嵌入注入,骨架不变。

### 4.2.1 前向图与模块清单

```
Exo×3 ─DINO(冻结,14×14×384)─►[原LOCATE:aff_proj/KMeans part_proto/aff_fc]
                                     │        ↓ 原损失 exo_ce+ego_ce+proto+con(14×14,不动)
                                     │        └─► CAM(14×14) ──┐(空间先验,锁目标实例)
Ego_occluded ─┬─DINO(冻结,14×14×384)─► 同上路径 ───────────────┤
              │                                                │
              └─SAM3图像编码器(冻结,64×64×256)                  │
                      ▲                                        │
 "cut"─SAM3语言编码器(冻结)─►文本特征─Adapter(可训)─►文本条件调制─┘
                      │                                        │
               SAM特征(文本条件化,64×64×256)                    │
                      │            DINO-ego 上采14→64×384 ──────┤
                      └──────融合(concat+1×1conv,64×64)◄────────┘
                                    │
                              高清头(可训) ─► 预测(64×64×1,sigmoid)
                                    │
                        L_amodal = Dice/BCE(pred, amodal)·(1+λ·[hidden])
```

| 模块 | 输入→输出 | 状态 |
| :--- | :--- | :--- |
| DINO-ViT-S | 图→14×14×384 | 冻结 |
| 原 LOCATE 头 + KMeans part_proto | 14×14→CAM + 原损失 | 可训(同原版) |
| SAM3 图像编码器 | Ego_occluded→64×64×256 | 冻结 |
| SAM3 语言编码器 | 类别文本→文本特征 | 冻结 |
| Adapter | 文本特征调制 SAM 视觉特征 | **可训(新增)** |
| 融合(SAM 64² + DINO上采 64² + **CAM 64² 先验**) | →64×64×C | **可训(新增)** |
| 高清头 | 融合→64×64×1 | **可训(新增)** |

> 两个头**并存互不干扰**:14×14 旧头保 part_proto 弱监督引擎;64×64 新头吃 amodal。`test_forward` 走**同一条** SAM+融合路径,修 train/test 不一致([locate.py:198](/root/affordance/LOCATE-main/models/locate.py#L198))。
> `SAM 特征 256 通道`按 SAM ViT neck 输出,**须拿真源码核对**。

### 4.3 损失(把"反向目标"bug 定死)

**先理清谁进网络、谁当 GT**(最易混):

| 东西 | 进网络? | 角色 |
| :--- | :--- | :--- |
| `Ego_occluded`(遮挡图) | ✅ 进,当**输入图像** | **唯一输入** |
| `amodal`(完整掩码) | ❌ 不进 | **唯一 GT / 监督目标** |
| `occluder`(遮挡物掩码) | ❌ 不进 | 只用来标出 hidden 区**给 loss 加权**(训练时的"裁判用具",不是考卷) |

模型只看见"被遮挡的图",却被要求输出"完整答案"(连被盖住那半也脑补),这就是 amodal completion。

```
输入   = Ego_occluded
目标   = 完整 amodal(64×64,★不减 occluder★)          # 这才是 amodal completion
L_amodal = Dice/BCE(pred, amodal) · (1 + λ·[hidden])    # hidden 区域加权,奖励"脑补"

总损失 = 原 exo_ce + ego_ce + loss_proto + loss_con(DINO侧,弱监督保留)
       + λ_amodal · L_amodal
```
> ★ **千万不要用 `amodal − occluder`(visible)当目标**——那等于教模型"一遮挡就缩小预测",是反鲁棒性。occluder 只用于给 hidden 加权,不减目标。

### 4.4 冻结 / 可训练 一览
| 模块 | 状态 |
| :--- | :--- |
| DINO-ViT-S | 冻结(同原版) |
| SAM3 图像编码器 / 语言编码器 | 冻结 |
| 插入 SAM3 的 Adapter | **可训** |
| LOCATE 头 aff_proj/aff_ego_proj/aff_exo_proj/aff_fc | 可训 |
| 融合模块 + 高清头 + 文本条件注入 | **可训(新增)** |

---

## 5. 阶段2:评测
- 原 testset(Seen/Unseen),原指标 **KLD / SIM / NSS**。
- 建议加**遮挡子集**评测(在 testset 上合成遮挡)以体现本方案价值,按三维切分:

| 维度 | 分档 | 看什么 |
| :--- | :--- | :--- |
| 遮挡程度 | IoU 低 / 中 / 高 | 越遮越难,抗遮挡是否稳 |
| 遮挡物类型 | 异类 / **同类诱饵** | 同类档专测抗诱饵(§3.3),预期最难 |
| 区域类型 | 可抓握 / 功能 | 分别报,看两类区域鲁棒性差异 |

> 高清 amodal 只是伪标签,**别拿"64×64 有多锐"当卖点**;主打**遮挡子集掉点少**(相对原版/无 SAM 分支)。
- **消融**:`类别 embedding` vs 原 `part_proto`;有/无 `L_amodal`;有/无 SAM 高清分支;有/无 `CAM 空间先验`(§4.2);(可选)在线加 SAM 解码器分支。

---

## 6. 代码改动映射(方便改代码)

| 文件 | 改动 | 说明 |
| :--- | :--- | :--- |
| `tools/build_amodal_labels.py` | **新建** | 阶段0:CAM种子→SAM精修→CAM门控→存 amodal(§3.1) |
| `data/synth_occlusion.py` | **新建** | 贴遮挡 + 生成 occluder/visible/hidden;两类遮挡物 + IoU∈[0.2,0.7] 采样 + `hidden≠∅` 校验(§3.2/§3.3) |
| `models/sam_branch.py` | **新建** | 封装 SAM3 图像编码器 + Adapter + 语言侧文本条件注入(§4.2) |
| `models/locate.py` `Net.__init__` | 改 | 加 SAM 分支实例、Adapter、文本/类别条件、融合模块、64×64 高清头 |
| `models/locate.py` `Net.forward` | 改 | Ego 加走 SAM 分支 → 融合(含 CAM 空间先验)→ 高清预测;计算 `L_amodal` |
| `models/locate.py` `Net.test_forward` | 改 | 推理走**同一条** SAM+融合路径 → **修 train/test 不一致**([locate.py:198](/root/affordance/LOCATE-main/models/locate.py#L198)) |
| `data/datatrain.py` | 改 | 除 3 Exo+1 Ego,另加载 `Ego_occluded / amodal / occluder`([datatrain.py 加载逻辑](/root/affordance/LOCATE-main/data/datatrain.py)) |
| `train.py` | 改 | `loss_dict` 加 `L_amodal` 项及权重 `λ_amodal`([train.py:140](/root/affordance/LOCATE-main/train.py#L140));加 `--lambda_amodal` 等 argparse |

> 已核对的真实数字:DINO 特征 **14×14**([locate.py:216](/root/affordance/LOCATE-main/models/locate.py#L216));SAM v1 默认 1024 输入 → **64×64**([build_sam.py:64](/root/affordance/segment-anything/segment_anything/build_sam.py#L64))。

---

## 7. 待确认 / 风险
| 项 | 状态 | 处理 |
| :--- | :--- | :--- |
| SAM3 权重 + 真源码 | 待获取 | 模块名以真源码为准核对 §4.2 |
| 显存 | 🟡 | SAM 冻结 + 只跑 Ego(16张/batch);不够则砍 batch / 用小号骨干 |
| 伪 GT 质量天花板 | 🟡 | amodal 由 CAM+SAM 造(边界=SAM 高清、范围=CAM 14×14 粗定位);低置信度样本(CAM 峰值弱/掩码与 CAM 交集过小)**直接丢**,调门控阈值 + 抽样目检;本方案主打抗遮挡,非刷清晰 testset |
| 合成-真实遮挡域差 | 🟡 | 先 patch 后真实 crop + 边缘融合;评测遮挡子集也用同一合成器,口径一致 |
| hidden 可推断性 | 🟡 | IoU∈[0.2,0.7] + `hidden≠∅` 校验(§3.2),避免遮太多无从推断 / 遮太少任务退化 |
| 同类诱饵误点 | 🟡 | 靠 part_proto + CAM 空间先验锁实例(§3.3/§4.2),标注取实例级、不硬标负例 |
| 物体掩码 vs 交互区域 | 🟡 | 靠 §3.1 的 CAM 门控解决,需调阈值 |
| 遮挡物库 | 待定 | 先 patch 后真实 crop |

---

## 8. 关键决策为什么这么定(给未来的自己)
1. **不拆 DINO**:LOCATE 的弱监督引擎在 DINO 上,拆=重写。SAM 只在 Ego 出图处加高清。
2. **SAM 只跑 Ego**:Exo 只喂粗 KMeans,不值得高清,省 4× 显存。
3. **CAM 当 prompt 种子**:合成设定让"该点哪"免费可得,省掉 A2A 的 VLM Agent。
4. **目标=完整 amodal**:否则训练信号反向。
5. **SAM3 语言侧当条件**:替代 A2A 文本条件,同时修 train/test 不一致。
6. **同类遮挡标实例级(方案A)**:amodal 在遮挡前算,GT 天然只含目标;标遮挡物则诱饵失效、且要额外造标签。诱饵靠 part_proto+CAM 先验压制,不靠标注。
7. **SAM 用法沿用 amodal-SAM 的 A+B(离线数据引擎 + 在线冻结骨干)**,只增 CAM 门控;在线**暂不接 SAM 解码器**(会盖过 LOCATE 弱监督引擎,违背决策1),留作后期消融。
