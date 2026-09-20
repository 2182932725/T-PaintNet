# 小目标增强实验总结（v5 – v10）

> 项目：PointPainting（图像语义分割 painted 点云 + BERT 文本特征融合 + PointPillars）
> 目标：增强小目标（Pedestrian / Cyclist）检测精度
> 数据集：KITTI（Car / Pedestrian / Cyclist）
> 评价指标：**R40 3D AP（moderate）**，重点关注小目标 **Ped+Cyc**

---

## 一、Baseline（对照基准）

| 项目 | 配置 |
|------|------|
| 模型 | PointPillars + 图像语义分割 painted 点云 + BERT sentence 文本融合 |
| 配置文件 | `pointpillar_painted.yaml`（纯 sentence 融合） |
| 训练 | 80 epoch，BS=2/GPU，D_MODEL=128，DOWN_STRIDE=4，USE_WORD_BRANCH=False |
| 关键参数 | `TEXT_LOSS_WEIGHT=0.5`（alignment loss） |

**Baseline 性能（epoch 80，R40 3D moderate）**

| Car | Pedestrian | Cyclist | **Ped+Cyc** |
|-----|-----------|---------|-------------|
| 94.29 | 79.52 | 82.97 | **162.49** |

---

## 二、各版本改进与数据总览

### 表 1：各版本最佳性能对比

| 版本 | 改进方法 | 改动层面 | Car | Ped | Cyc | **Ped+Cyc** | vs Baseline |
|------|---------|---------|-----|-----|-----|------------|-------------|
| **Baseline** | 纯 sent 融合 | — | 94.29 | 79.52 | 82.97 | **162.49** | — |
| **v5** | 类别加权对齐损失 + 文本辅助分类头 | 融合层（multi-task） | 94.48 | 76.38 | 69.81 | **146.19** | **-16.30** ❌ |
| **v6** | InfoNCE 对比学习损失 | 融合层（contrastive） | 92.42 | 78.78 | 83.70 | **162.48** | -0.01 ❌ |
| **v7** | **Class-adaptive Focal Loss** | **损失层** | 94.26 | 79.45 | **87.08** | **166.53** | **+4.04** ✅ |
| **v8** | 密度感知 VFE 门控 + 密度辅助 anchor 采样 | 特征层 + 分配层 | 91.91 | 79.56 | 83.98 | **163.54** | +1.05 ⚠️ |
| **v9a** | 密度感知 VFE 门控（单独消融） | 特征层 | 94.17 | 77.53 | 79.86 | **157.39** | -5.10 ❌ |
| **v10** | 尺度感知 Focal Loss（面积缩放） | 损失层 | 95.17 | 80.03 | 83.85 | **163.89** | +1.40 ⚠️ |

> 说明：v8 / v9a / v10 均以 **v7** 为基数做单变量验证，故与 Baseline 的对比同时体现 v7 的增益。

### 表 2：epoch 80（最终轮）对比

| 版本 | Car | Ped | Cyc | Ped+Cyc |
|------|-----|-----|-----|---------|
| Baseline | 94.29 | 79.52 | 82.97 | 162.49 |
| v5 | 94.11 | 77.45 | **62.83** | 140.28 |
| v6 | 94.39 | 78.30 | 80.38 | 158.67 |
| **v7** | 94.29 | 79.26 | **87.21** | **166.47** |
| v8 | 92.24 | 80.02 | 81.76 | 161.78 |
| v9a | 85.00\* | 65.06\* | 63.22\* | 128.28\* |
| v10 | 93.28 | 78.81 | 82.52 | 161.33 |

> \* v9a 的 epoch 80 数据异常（单卡续训时 batch=1 导致 BN 统计异常），应以 **best epoch（Ped+Cyc=157.39）** 为准。

---

## 三、各版本改进详解与缺陷分析

### v5：类别加权对齐 + 文本辅助分类头 ❌

**改进内容**
- 方向 B：alignment loss 按类别加权 `TEXT_LOSS_CLASS_WEIGHT=[1.0, 3.0, 5.0]`
- 方向 C：在 fused BEV 特征上加 CE 分类头 `TEXT_CLS_LOSS_WEIGHT=0.3`（类别权重 `[1,3,5]`）

**数据**：Ped+Cyc = 146.19（**-16.30，最差之一**）

**缺陷 / 根因**
- **CE 分类头在 epoch 10 就坍塌到 0**，并通过残差连接**污染 backbone**
- 导致 Cyclist AP 崩到 62.83（**-20.14**）

**教训**：**额外分类头会干扰主任务**，多任务设计需极度谨慎。

---

### v6：InfoNCE 对比学习损失 ❌

**改进内容**
- 关闭 v5 的方向 B/C
- 新增 `TEXT_CONTRASTIVE_LOSS_WEIGHT=0.5` + 投影头（PROJ_DIM=128）+ 温度 0.1
- 用 InfoNCE 替代 CE 头（负样本动态变化，**避免坍塌**）

**数据**：Ped+Cyc = 162.48（**与 baseline 持平，无增益**）

**缺陷 / 根因**
- **无类别的全局对比**，缺乏类别区分度
- Ped/Cyc 的特征没有被有效区分，对齐信号太弱

**教训**：**无类别感知的对比学习难以带来增益**。

---

### v7：Class-adaptive Focal Loss ✅（唯一显著有效）

**改进内容**（仅 LOSS_CONFIG 两处）
- `FOCAL_ALPHA`：标量 0.25 → **per-class `[0.25, 0.5, 0.5]`**（Car/Ped/Cyc）
- `FOCAL_GAMMA`：保持 2.0

**数据**：Ped+Cyc = **166.53（+4.04，全部实验最佳）**

- Cyclist = **87.08（+4.11）** ← 提升最显著
- Pedestrian = 79.45（-0.07，基本持平）
- Car = 94.26（-0.03，基本持平）

**成功原因**
- 直接对准 **类别不平衡** 这个真实痛点（Cyc 样本最少 → 最难）
- 改动在 **损失层**，不扰动特征/融合，风险最低

**唯一小缺陷**：Ped/Car 略有下降（可忽略），换来 Cyc 大幅提升。

---

### v8：密度感知 VFE 门控 + 密度辅助 anchor 采样 ⚠️

**改进内容**（在 v7 基础上）
- 方向一：`DensityAwareGate` —— VFE 中按 voxel 点密度对 pillar 特征做通道级缩放
- 方向二：`AxisAlignedTargetAssigner` —— IoU ∈ [0.30, 0.50) 且点密度 ≥ 3 的 anchor 也判为正样本

**数据**：Ped+Cyc = 163.54（+1.05，但**低于 v7 的 166.53**）

**缺陷 / 根因**
- **Car 掉 2.02 点**（92.24）
- 方向二与 v7 的 Focal Loss **机制冲突**：两者都在做"难例/正样本挖掘"，叠加后低质量边界样本主导梯度

**教训**
- **"点密度"不是可靠先验**
- **多变量叠加会互相干扰**（在 v7 上叠加反而下降 3 点）

---

### v9a：密度感知 VFE 门控（单独消融）❌

**改进内容**
- 在 **纯 baseline（无 Focal）** 上单独加方向一（密度门控），做消融验证

**数据**：Ped+Cyc = 157.39（**-5.10，全面下降**）

- Car 94.17（-0.12）
- Ped 77.53（-1.99）
- Cyc 79.86（-3.11）

**缺陷 / 根因**
- 三个类别**全部下降**，说明密度门控本身无效
- VFE 是最底层特征，在此扰动会**放大到整个网络**

**教训**：密度信息在 VFE 中本就冗余，**特征层早期改动风险极高**。

---

### v10：尺度感知 Focal Loss（面积缩放）⚠️

**改进内容**（在 v7 基础上）
- 把 α/γ 从"仅按类别"升级为**按 anchor BEV 面积自适应缩放**：
  - `scale_c = sqrt(min_area / area_c)`
  - `alpha_c = alpha_base_c × scale_c`，`gamma_c = gamma_base × scale_c`
- 论文依据：Area-Scaled & Dynamic Focal Loss (IEEE 2025)、Tiny Focal Loss (2025)

**数据**：Ped+Cyc = 163.89（+1.40，但**低于 v7**）

**缺陷 / 根因（关键）**
- **面积缩放反而削弱了 Cyclist**：
  - Cyc 的 anchor 面积（1.76×0.6=1.056）> Ped（0.8×0.6=0.48）
  - 尺度因子对 Cyc 仅 0.674 → **Cyc 的 α 从 0.5 降到 0.337（-33%）**
  - → 削弱了 v7 对 Cyclist 的增强
- 最终 Cyc 稳定在 82（v7 是 87），差约 4.7 点

**教训**：**"面积小 = 难"的物理假设错误**——Cyc 面积中等但样本最少、点云最稀疏，才是真正需要最强增强的类别。

---

## 四、核心结论

### 结论 1：只有"损失层的类别加权"有效

| 改动层面 | 尝试版本 | 结果 |
|---------|---------|------|
| 特征层 | v8（密度门控）、v9a（密度门控） | ❌ 全部失败 |
| 融合层 | v5（分类头）、v6（InfoNCE） | ❌ 全部失败 |
| 分配层 | v8（密度辅助采样） | ❌ 失败 |
| **损失层** | **v7（per-class Focal Loss）** | ✅ **唯一有效（+4.04）** |

### 结论 2：v7 是当前最佳方案

| 指标 | Baseline | v7 | 提升 |
|------|----------|-----|------|
| Ped+Cyc | 162.49 | **166.53** | **+4.04** |
| Cyclist | 82.97 | **87.08** | **+4.11** |
| Pedestrian | 79.52 | 79.45 | -0.07 |
| Car | 94.29 | 94.26 | -0.03 |

- 改动极小（仅 2 个 loss 参数），收益显著，风险最低

### 结论 3：三条失败教训

1. **特征层 / 融合层的改动无效**
   → 小目标的瓶颈在点云信息本身（Cyc 平均仅几十个点），后续加工是"无源之水"。

2. **物理先验（密度 / 面积）不可靠**
   → 真实难度是"**样本数少**"，不是"面积小 / 密度低"。

3. **多变量叠加会互相干扰**
   → v8 在 v7 上叠加两个模块，反而下降；机制重叠的改进不宜简单叠加。

---

## 五、后续方向建议

基于"只有损失层有效"的规律，后续优化应聚焦：

1. **样本数驱动的自适应加权**
   把 v7 人工设定的 `[0.25, 0.5, 0.5]`，替换为按**训练样本数倒数**自动计算
   （Cyc 样本最少 → 权重最大），修正 v10 的"面积"错误假设。

2. **数据层类别均衡（CBGS 思想）**
   调整 `SAMPLE_GROUPS`（如 `[Car:8, Pedestrian:20, Cyclist:30]`），
   让 Cyc 在训练中出现频率更高，与 v7 的损失层平衡正交互补。

3. **类别原型对齐（创新点 1，进行中）**
   为 Car/Ped/Cyc 维护可学习类别原型，让前景 cell 对齐到其 GT 类别原型，
   强化小目标类别语义（相比 v6 的无类别 InfoNCE，是"类别感知"的精细对齐）。

---

## 六、v10 / v11 参考论文与借鉴点

### 6.1 v10 参考论文：Area-Scaled and Dynamic Focal Loss

**论文**：《Improving Small Object Detection with Area-Scaled and Dynamic Focal Loss》(IEEE 2025)

**创新点**

1. **Inverse Quadratic Scaling（逆二次缩放）**
   - 小目标 loss 贡献天然偏小（面积小 → anchor 少 → 梯度贡献少），被大目标淹没
   - 按目标面积的倒数（平方/开方）缩放 loss，放大**小目标的贡献**
2. **Dynamic Focal Loss（动态 Focal Loss）**
   - 标准 Focal Loss 用固定 γ，无法适应训练中"难度分布的变化"
   - 让 γ 在训练中动态调整，早期温和、后期聚焦难例
3. **协同**：面积缩放解决"尺度不平衡"，动态 Focal 解决"难易不平衡"

**你的借鉴（v10）**

| 论文思想 | 你的实现 | 备注 |
|---------|---------|------|
| Inverse Quadratic Scaling | `scale_c = sqrt(min_area / area_c)` | ✅ 借鉴 |
| Area-Scaled α | `alpha_c = alpha_base_c × scale_c` | ✅ 借鉴 |
| Area-Scaled γ | `gamma_c = gamma_base × scale_c` | ✅ 借鉴 |
| Dynamic Focal | — | ❌ **未借鉴**（你用的是静态面积缩放）|

> 缺陷提示：论文的精髓是"**动态**适应"，你只实现了静态面积缩放；且"面积小=难"的假设在 KITTI 不成立（Cyc 面积中等但最难）。

---

### 6.2 v11 参考论文①：OV3D 系列（Open-Vocabulary 3D Detection）

**论文**：《Unlocking Textual and Visual Wisdom: Open-Vocabulary 3D Object Detection》(arXiv 2024)、OV-GT3D (Pattern Recognition 2025)

**创新点**

1. **CLIP 文本嵌入作为类别原型**
   - 类别名（"car"/"pedestrian"/"cyclist"）经 CLIP 文本编码器 → 固定类别文本嵌入（语义中心）
2. **点云特征 ↔ 文本原型的对比对齐**
   - 把 3D 特征投影到文本嵌入空间，用对比学习拉近同类、推远异类
   - 实现"零样本"检测：新类别只需提供类别名
3. **文本 + 视觉双知识融合**
   - 文本侧（CLIP 嵌入）提供语义泛化，视觉侧（2D 检测区域特征）提供外观细节
4. **无需 3D 标注的开放词汇能力**

**你的借鉴（v11）**

| 论文思想 | 你的实现 | 备注 |
|---------|---------|------|
| 类别原型 | `self.class_proto = nn.Parameter(3 × d_model)` | ✅ 借鉴 |
| 原型对比对齐 | `L_proto = CE(fg_feat·proto^T / τ, gt_cls)` | ✅ 借鉴 |
| 前景对齐到类别原型 | `_build_cls_target` 提供 GT 类别 | ✅ 借鉴 |
| CLIP 初始化原型 | 随机初始化 `randn × 0.01` | ❌ 未借鉴（缺语义先验）|
| 开放词汇 | 闭集（固定 3 类）| 场景不同 |

---

### 6.3 v11 参考论文②：CLSESSP（语义原型对比学习）

**论文**：《Contrastive Learning of Sentence Embedding with Strong Semantic Prototypes》(Knowledge-Based Systems 2024)

**创新点**

1. **强语义原型（Strong Semantic Prototypes）**
   - 用 prompt 为每个样本构造三个原型：**basic**（原始）/ **enhanced**（prompt 改写）/ **negative**（语义相反）
   - 用"多原型"替代"单一正负样本"，提供更丰富的监督信号
2. **原型对比学习框架**
   - 基于分布散度设计对比损失，拉近句子嵌入与正原型、推远负原型
3. **缓解"各向异性"问题**
   - 对比学习易导致嵌入空间退化（向量挤在一起），强语义原型增强语义区分度

**你的借鉴**

| 论文思想 | 你的借鉴情况 |
|---------|-------------|
| 语义原型 + 对比对齐 | ✅ 借鉴核心范式 |
| 多原型（basic/enhanced/negative）| ❌ 未借鉴（你只用单一类别原型）|
| Prompt 构造原型 | ❌ 未借鉴 |

> 注：CLSESSP 属**句子嵌入**领域，你借鉴的是其"用语义原型做对比对齐"的**通用范式**，迁移到 3D 检测的类别原型对齐。

---

### 6.4 借鉴关系汇总

| 论文 | 领域 | 借鉴的核心 | 借鉴程度 |
|------|------|-----------|---------|
| Area-Scaled & Dynamic Focal Loss | 2D 小目标检测 | 面积缩放 α/γ | 部分（缺"动态"）|
| OV3D 系列 | 3D 开放词汇检测 | 类别原型 + 对比对齐 | 主要（缺 CLIP 初始化）|
| CLSESSP | 句子嵌入对比学习 | 语义原型对比范式 | 思想（单原型）|

---

## 七、v11 架构框图（Mermaid）

### 7.1 整体架构数据流

```mermaid
flowchart TB
    subgraph IN["输入层"]
        IMG["RGB Image<br/>H×W×3"]
        PC["LiDAR Points<br/>(N, 4)"]
        TXT["Text per GT<br/>'A cyclist is far<br/>ahead...'"]
    end

    subgraph P2D["2D 语义分割"]
        SEG["2D Semantic Seg<br/>(DeepLabV3+)"]
        SEGS["seg scores (4类)"]
    end

    subgraph PAINT["Point Painting"]
        PP["分割分数渲染到点云<br/>painted points (N, 8)"]
    end

    subgraph BACKBONE["3D 主干 (PointPillars)"]
        VOX["Voxelization (0.16m)<br/>16000×32×8"]
        VFE["PillarVFE (PFN)<br/>pillar feat (N, 64)"]
        SCAT["PointPillarScatter<br/>BEV (B,64,432,496)"]
        BB2D["BaseBEVBackbone<br/>BEV (B,128,108,124)"]
    end

    subgraph FUSION["MMFusion 文本融合"]
        BERT["BERT Text Encoder<br/>sentence feat (384)<br/>token feats (L, 768)"]
        TPROJ["Text Projection<br/>384 → 128"]
        XATTN["Cross-Attention (4 heads)<br/>Q: BEV cells<br/>K,V: text tokens"]
        GATE["Gated Fusion<br/>fused = q + g·attn"]
        FUSED["fused_bev_seq<br/>(B, Hs*Ws, 128)"]
    end

    subgraph LOSSES["损失模块"]
        LPROTO["★ L_proto 类别原型对齐 (v11)<br/>proto ∈ R^3×128<br/>前景cell → GT类别原型"]
        LALIGN["L_text 文本对齐 (v7保留, w=0.5)"]
        LCLS["★ L_cls Class-adaptive Focal Loss<br/>α=[0.25,0.5,0.5], γ=2.0"]
        LLOC["L_loc (w=2.0)"]
        LDIR["L_dir (w=0.2)"]
    end

    subgraph HEAD["检测头"]
        AHS["AnchorHeadSingle<br/>cls / reg / dir branches"]
    end

    IMG --> SEG --> SEGS --> PP
    PC --> PP
    PP --> VOX --> VFE --> SCAT --> BB2D
    BB2D --> XATTN

    TXT --> BERT --> TPROJ --> XATTN
    XATTN --> GATE --> FUSED

    FUSED --> LPROTO
    FUSED --> LALIGN
    FUSED --> AHS

    AHS --> LCLS
    AHS --> LLOC
    AHS --> LDIR

    LPROTO -.-> LOSS_SUM(("总 Loss"))
    LALIGN -.-> LOSS_SUM
    LCLS -.-> LOSS_SUM
    LLOC -.-> LOSS_SUM
    LDIR -.-> LOSS_SUM

    style LPROTO fill:#ffe6cc,stroke:#d79b00,stroke-width:2px
    style LCLS fill:#d5e8d4,stroke:#82b366,stroke-width:2px
    style FUSION fill:#f5f5f5,stroke:#666
    style BACKBONE fill:#eaf2fb,stroke:#666
```

### 7.2 已验证有效 vs 失败模块

```mermaid
flowchart LR
    subgraph OK["✔ 已验证有效（保留）"]
        direction TB
        V7["★ Class-adaptive Focal Loss (v7)<br/>改动: FOCAL_ALPHA 标量 → [0.25,0.5,0.5]<br/>效果: Ped+Cyc 162.49 → 166.53 (+4.04)<br/>位置: 损失层"]
        V11["★ Class-Prototype Alignment (v11)<br/>改动: 前景cell 对齐 GT 类别原型<br/>效果: 待验证<br/>位置: 融合层"]
    end

    subgraph NG["✘ 已验证失败（剔除）"]
        direction TB
        T1["✘ Top-K 稀疏融合 (topk v1-v4)<br/>融合层"]
        T2["✘ 文本辅助分类头 (v5)<br/>融合层, Cyc 崩到 62.83"]
        T3["✘ 无类别 InfoNCE (v6)<br/>融合层, 无增益"]
        T4["✘ 密度感知 VFE 门控 (v8/v9a)<br/>特征层, -5.10"]
        T5["✘ 密度辅助 anchor 采样 (v8)<br/>分配层, Car -2.02"]
        T6["✘ 尺度/面积缩放 Focal (v10)<br/>损失层, -2.64"]
    end

    style OK fill:#d5e8d4,stroke:#82b366
    style NG fill:#f8cecc,stroke:#b85450
```

### 7.3 改进层面与效果（结论图）

```mermaid
flowchart LR
    BASE["Baseline (纯 sent 融合)<br/>Ped+Cyc = 162.49"]

    BASE --> FEAT["特征层<br/>✘ v8/v9a 密度门控<br/>157.39 (-5.10)"]
    BASE --> FUSE["融合层<br/>✘ v5 分类头 146.19<br/>✘ v6 InfoNCE 162.48<br/>★ v11 原型对齐 (待验证)"]
    BASE --> ASSIGN["分配层<br/>✘ v8 密度采样<br/>Car -2.02"]
    BASE --> LOSS["损失层<br/>✔ v7 Focal 166.53 (+4.04)<br/>✘ v10 面积缩放 163.89"]

    style LOSS fill:#d5e8d4,stroke:#82b366,stroke-width:2px
    style FEAT fill:#f8cecc,stroke:#b85450
    style FUSE fill:#f8cecc,stroke:#b85450
    style ASSIGN fill:#f8cecc,stroke:#b85450
```
