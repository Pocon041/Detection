# Fine-Scale Feasible-Fibre Characteristic Stein 从零入门

_像老师一样逐模块讲解 · 固定 128×128 粗结构，检验 256×256 最细条件创新 · 对齐 2026-08-28 expanded 开发结果_

---

## 📋 方法概述

### 为什么这项工作值得做

开放世界 AI 图像检测最困难的地方，不是把某一批已知生成器分开，而是在训练时不依赖这些生成器，仍然找到能够迁移到未知生成机制的证据。监督分类器可以学习训练生成器的边界，却容易把特定解码器、数据源或后处理当成答案；严格 real-only 路线避免了这种标签依赖，但也失去了一个直接告诉模型“fake 应该往哪个方向偏”的监督信号。

这使问题出现一个关键张力：**我们既要只用 real 定义正常规律，又要让检测统计主动暴露未知的违约方向。** 如果只是计算一张图离真实中心有多远，方法容易退化成静态包络；如果随意施加 JPEG、模糊或 down-up 等扰动，又无法保证真实图响应天然为零。一般 OOD 理论也表明，在不对异常分布施加结构条件时，real-only 检测不存在识别任意 OOD 的无条件保证。[^8]

本项目的价值，就在于没有停留在“再换一个异常分数”，而是把问题收缩为一个可推导、可审计、可证伪的条件检验：

> 固定 128×128 粗尺度结构后，256×256 最细子像素创新是否满足真实图条件概率模型诱导的局部平衡关系？

这个问题不声称覆盖所有 fake；它选择了一个与最终像素形成直接相关、能够由真实条件概率定义零假设、又能在单张图内部积累大量证据的检测对象。

### 前面的工作成功在哪里，又缺少什么

Fine-Scale Stein 不是临时想到的算子，而是此前实验逐步排除错误解释后得到的收缩结果。

```mermaid
flowchart LR
    accTitle: Fine-Scale Stein 研究证据链
    accDescr: 项目从条件惊讶、局部形成关系和 real-only 零假设三条证据出发，在全量实验否定未经校准多尺度求和后收缩为最细可行纤维 Stein 检验。

    subgraph prior_evidence ["📚 前序证据"]
        p4_signal[📊 P4 条件惊讶有效] --> scalar_limit[⚠️ 标量投影会抵消]
        fsd_signal[🔍 FSD 局部自描述] --> formation_target[🎯 关注形成微结构]
        ood_limit[⚠️ OOD 无条件不可学] --> declared_null[🔒 声明可检验零假设]
    end

    subgraph mechanism_design ["⚙️ 机制构造"]
        stein_identity[🔄 Stein 零均值恒等式]
        fine_fibre[⚙️ 最细可行纤维]
        joint_witness[🔍 Characteristic 见证]
        stein_identity --> joint_witness
        fine_fibre --> joint_witness
    end

    subgraph empirical_audit ["🧪 全量审计"]
        multiscale_audit{🧪 多尺度假设成立?}
        fine_method([✅ Fine-Scale 方法])
        multiscale_audit -->|直接求和失败| fine_method
    end

    scalar_limit --> stein_identity
    formation_target --> fine_fibre
    declared_null --> fine_fibre
    joint_witness --> multiscale_audit

    classDef evidence_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef risk_style fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef method_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef result_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class p4_signal,fsd_signal,formation_target,declared_null evidence_style
    class scalar_limit,ood_limit,multiscale_audit risk_style
    class stein_identity,fine_fibre,joint_witness method_style
    class fine_method result_style
```

| 已验证结论 | 它告诉了我们什么 | 仍未解决的缺口 |
| --- | --- | --- |
| P4 的 `NLL−H` 和尺度响应具有排序信号 | 真实条件概率模型确实含有生成检测信息 | 把数十万个条件分布压成少数均值，只检查有限投影，正负违约可能抵消 |
| FSD 的局部 forensic self-description 能跨生成器工作[^10] | 形成微结构和大量局部关系比粗语义更接近可迁移取证证据 | FSD 的成功不直接给出我们的 real-only 零恒等式，也不定义 SReC 中应检验的合法变化 |
| Stein discrepancy 能把 goodness-of-fit 写成模型零均值条件[^2][^3][^4] | 不必预先规定 fake 是“过难”还是“过易” | 通用 Stein 扰动若改变粗内容，就不能解释为最细形成一致性 |
| 2×2 平均下采样给出精确守恒关系 | 可以固定粗结构，只在条件高频自由度内检验 | 仍需丰富见证和可计算的单图聚合 |
| Expanded 全量实验中最细尺度在 7 个生成器上全部优于 direct sum | 未经真实尺度校准的多尺度相加不是有效统一 | 应删除失败模块，而不是继续用 fake 调权重刷分 |

因此，这项工作的真正推进不是“给 P4 加一个 Stein 分支”，而是完成了三次概念升级：

1. 从**低概率检测**升级为**条件分布一致性检验**
2. 从**任意图像扰动**升级为**保持粗结构的可行纤维运动**
3. 从**事后选择异常方向**升级为**模型下零均值、方向未知的 characteristic probability-flow 检验**

### 核心洞察与论文逻辑骨架

这是一条以机制为中心的 technique paper 路线。其一句话核心思想是：

> 把真实图概率编码器的 128→256 最细预测写成保持 2×2 块均值的条件可行纤维，并用以真实条件 PMF 为平稳分布的 characteristic Stein 流，检测未知方向的局部形成违约。

整个逻辑可以严格映射为三个挑战和三个模块：

| 逻辑位置 | 具体问题 | 对应设计 |
| --- | --- | --- |
| 限制 1 | NLL 或 `NLL−H` 只检查一个或少数平均方向，不同分布可以具有相同平均惊讶 | 使用一组状态–上下文联合核函数形成丰富 Stein witness |
| 限制 2 | 任意像素扰动会同时改变低频内容，真假响应差异缺少干净含义 | 用 SReC 的 2×2 总和约束定义精确 feasible fibre，只在合法最细创新内运动 |
| 限制 3 | 单图有大量相关位置，完整核又计算昂贵；阈值还必须保持 real-only | 使用真实 Nyström landmarks、去偏 U 统计和 fit/calibration/heldout real gate |
| 挑战 1 | 如何在不使用 fake 的情况下获得方向未知的异常敏感性 | Barker 可逆生成元提供模型零均值恒等式，characteristic kernel 扩展见证方向 |
| 挑战 2 | 如何让“主动干预”不破坏被固定的粗尺度内容 | 顺序阶段的精确上下界把状态链封闭在 fibre 内 |
| 挑战 3 | 如何把条件级概率流变成稳定、可复现的单图分数 | Nyström 白化、跨位置 U 统计、来源平衡真实阈值与数值审计 |

这条映射很重要：可行纤维不是为了让名字更复杂，Barker 链不是为了“用上 Stein”，Nyström 也不是单纯加速。它们分别回答**检验什么、为什么零均值、如何单图计算**三个不可替代的问题。

当前能够站得住的项目价值有四层：

- **问题价值：** 把 real-only 检测的核心矛盾明确为“没有 fake 方向时，如何构造主动而非静态的违约证据”
- **方法价值：** 将图像压缩模型的精确 2×2 条件约束与离散 KSD 连接，得到保持粗内容的局部概率流检验
- **实验价值：** 用 1,920 张多来源 real 和 7,000 张开发测试图否定 tiny pilot 与未经校准的 Multiscale 叙事，并据此收缩方法
- **可信度价值：** 同时报告 real gate、数值平稳性、失败生成器、格式混杂和方法选择偏差，不把开发结果包装成 untouched confirmation

如果按一篇方法论文组织，当前贡献应当收敛为三项，而不是把每个实现组件都包装成独立创新：

| 论文贡献 | 文档中的证据位置 | 当前边界 |
| --- | --- | --- |
| 提出保持 2×2 粗尺度均值的 Fine-Scale feasible-fibre Stein 检验，把最细图像形成一致性写成条件概率流平衡问题 | 模块一至模块三 | “首次”与完整 novelty 仍需系统 related-work 检索确认 |
| 构造状态–完整 PMF 联合核、纯真实 Nyström 近似和单图去偏 U 统计，使方向未知的条件检验可计算 | 模块四至模块五 | 有限 landmarks 不等于完整 characteristic 理论保证 |
| 建立多来源 real gate 和扩量审计，实证否定未校准 Multiscale direct sum，并冻结更简洁的 Fine-Scale 方法 | 模块六与最终结果 | 当前 7,000 张图是开发集，且格式/resize 混杂尚未排除 |

### 名称与方法角色

| 名称 | 在本方法中的准确含义 |
| --- | --- |
| **Fine-Scale** | 只检查 SReC 最细的 128→256 预测尺度，隔离最接近最终像素形成的局部创新 |
| **Feasible-Fibre** | 只允许像素在保持 2×2 块平均值和已知子像素不变的精确可行区间内运动 |
| **Characteristic** | 用状态 RBF 与完整条件 PMF 的 Hellinger-RBF 联合核，避免只检查少量手工矩；当前有限 Nyström 实现只是其有限维近似 |
| **Stein** | 构造以模型条件分布为平稳分布的 Barker 生灭链，使模型下的生成元期望严格为零 |

最简洁的直觉是：SReC 先固定 128×128 粗尺度内容，并给出“在这个粗结构和已知邻域下，256 尺度当前像素的 256 个取值各有多大概率”；本方法再在不改变 2×2 块平均值的可行区间内，让像素做一个以该条件分布为平衡态的虚拟随机运动。真实模型成立时，各方向平均概率流应平衡；系统性违约则由联合核相干累积。

### 最终分数与诚实边界

固定 SReC 的最细内部尺度 $$s=2$$，它对应 128→256 的预测。该尺度有三个顺序预测阶段 $$t\in\{0,1,2\}$$，每个阶段有 RGB 三个条件通道 $$c\in\{R,G,B\}$$。主分数是三个阶段和 RGB 通道的去偏 Stein U 统计量之和：

$$
T_{\mathrm{FSFCS}}(x)
=
\sum_{t=0}^{2}
\sum_{c\in\{R,G,B\}}
U_{2,t,c}(x).
$$

对某个固定的 $$t,c$$，若一张图产生 $$n=128^2$$ 个条件位置，每个位置产生一个 Nyström 白化后的 Stein 特征 $$\boldsymbol\psi_i\in\mathbb R^M$$，则：

$$
U_{2,t,c}(x)
=
\frac{1}{n(n-1)}
\sum_{i\ne j}
\boldsymbol\psi_i^\top\boldsymbol\psi_j.
$$

这个分数越大，表示大量不同位置在同一组状态–上下文 Stein 方向上形成了更一致的非零偏移。它不是 fake 概率，也不是某个像素的异常概率。

为了让项目价值可信，必须同时说明它不是什么：

- 用 real/fake 标签训练的二分类器
- 把 P4 分数与另一个分数训练融合
- 直接对 RGB 做 FFT、SWT 或手工高频统计
- 只比较 NLL 或压缩率
- 在像素上随意加减 1 的扰动实验
- 能保证任意未来生成器都与真实图可分的定理
- 严格的 no-LSUN 方法；当前冻结 SReC checkpoint 的历史真实适配包含 LSUN
- 在当前 7,000 张开发测试图之外已经完成 untouched confirmation 的方法

## 🔄 模块化完整数据流

方法可以分成三层。第一层回答**什么是被固定的内容、什么是被检验的创新**：SReC 与 feasible fibre 给出条件样本空间。第二层回答**什么量在真实模型下应当为零**：Barker 生成元与 characteristic kernel 给出方向未知的 Stein witness。第三层回答**如何把数十万个相关条件变成一个可信的单图判断**：Nyström、U 统计和纯真实门控完成计算与校准。

### 总体数据流

```mermaid
flowchart TB
    accTitle: 最细尺度可行纤维 Stein 数据流
    accDescr: 输入图像经统一视图和 SReC 128 到 256 条件分解，再经过精确可行域、离散 Stein 流、联合核和 Nyström 白化形成单图 U 统计分数。

    input_image([📥 输入 RGB 图像]) --> canonical_view[⚙️ 构造 256 视图]

    subgraph probability_model ["🧠 最细条件模型"]
        canonical_view --> srec_pyramid[🧠 SReC 概率金字塔]
        srec_pyramid --> exact_blocks[📊 128 到 256 三阶段]
    end

    subgraph feasible_operator ["🔒 可行纤维算子"]
        exact_blocks --> enumerate_pmf[⚙️ 枚举 256 符号]
        enumerate_pmf --> truncate_fibre[🔒 截断并重新归一化]
        truncate_fibre --> barker_flow[🔄 Barker 平衡流]
    end

    subgraph characteristic_witness ["🔍 特征见证"]
        barker_flow --> joint_kernel[🔍 状态与上下文联合核]
        joint_kernel --> nystrom_whiten[⚙️ 真实 Nyström 白化]
        nystrom_whiten --> u_statistic[📊 去偏 U 统计量]
    end

    u_statistic --> stage_sum[⚙️ 三阶段 RGB 求和]
    stage_sum --> real_gate{🛡️ 真实门控通过?}
    real_gate -->|通过| frozen_eval([📊 冻结后 fake 评估])
    real_gate -->|失败| diagnostic_only([⚠️ 仅诊断结果])

    classDef input_style fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef model_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef output_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class input_image input_style
    class canonical_view,exact_blocks,enumerate_pmf,truncate_fibre,barker_flow,joint_kernel,nystrom_whiten,u_statistic,stage_sum process_style
    class srec_pyramid model_style
    class real_gate,frozen_eval,diagnostic_only output_style
```

### 模块清单

| 模块 | 输入 | 核心操作 | 输出 |
| --- | --- | --- | --- |
| 1. 图像与 SReC 条件层 | 任意尺寸图像 | EXIF 修正、RGB、Lanczos resize、中心裁剪、一次 2×2 平均下采样 | 128→256 的三个顺序条件块 |
| 2. 精确可行纤维 | 名义 256 符号 PMF、上下界 | 按 2×2 平均约束截断并归一化 | 精确可行条件 PMF |
| 3. 离散 Stein 流 | 可行 PMF、实际符号 | Barker 左右跳转率与生成元 | 条件零均值状态流 |
| 4. Characteristic 核 | 状态流、完整 PMF | 状态 RBF × Hellinger 上下文 RBF | 联合 Stein 核行 |
| 5. Nyström 近似 | 纯真实 landmarks | Gram 矩阵、ridge、逆平方根白化 | 有限维 Stein 特征 |
| 6. 单图聚合 | 所有条件位置特征 | 去除自相似对角项的 U 统计 | Fine-Scale 单图异常分数 |
| 7. 真实门控 | 多来源 fit/calibration/heldout real | 来源平衡阈值与数值审计 | 冻结阈值和可晋升状态 |
| 8. 测试评估 | 冻结算子和测试图 | 不再拟合，只计算分数 | AUROC、AP、bACC、每生成器结果 |

### 一张图实际经历的顺序

1. 读取文件，按照 EXIF 元数据修正视觉方向
2. 转成 RGB，不转灰度
3. 使用 Lanczos 把短边缩放到 256，再中心裁剪为 256×256
4. 把像素转换成 $$3\times256\times256$$、范围 $$[0,1]$$ 的张量
5. 进入冻结 SReC，内部恢复到 0–255；方法只读取 128→256 最细预测尺度
6. 将 256 图像按 2×2 phase 分解，提取前三个顺序预测阶段；第四 phase 由块总和确定
7. 对每个阶段、每个 RGB 条件枚举全部 256 个离散取值的概率
8. 根据 2×2 块总和约束，截掉不可能的符号并重新归一化
9. 在可行符号线上构造最近邻 Barker 生灭链
10. 将 Stein 状态流与完整条件 PMF 的上下文核相乘
11. 用纯真实 landmarks 的 Nyström Gram 逆平方根进行白化
12. 对同一块内的大量条件位置计算去偏 U 统计量
13. RGB 求和、三个阶段求和，直接得到 Fine-Scale 分数
14. 使用纯真实校准阈值判断异常，并在冻结后计算测试指标

## 🧠 模块一：输入视图与 SReC 最细条件分解

第一步不是直接计算真假特征，而是把图像改写成一组有明确条件语义的概率问题。只有先获得完整的 $$p_\theta(y\mid C)$$，后续才能区分“观察值概率低”与“整个条件分布的平衡关系被破坏”。本模块因此负责定义检测的概率坐标系。

### 输入图像如何处理

当前实现调用 `evaluation_tensor(path, 256)`。具体步骤为：

1. `Image.open` 读取文件
2. `ImageOps.exif_transpose` 将相机方向标签真正应用到像素排列
3. `.convert("RGB")` 统一成三个颜色通道
4. 令原图宽高为 $$W,H$$，计算缩放因子：

$$
a=\frac{256}{\min(W,H)}.
$$

5. 用 Lanczos 缩放为：

$$
W'=\max(256,\operatorname{round}(aW)),
\qquad
H'=\max(256,\operatorname{round}(aH)).
$$

6. 从缩放后的长边中心裁出 256×256
7. 除以 255，得到浮点张量；SReC 前向时再乘回 255

因此，BigGAN 的 128×128 图像也会被上采样到 256×256，不会像原始 native P4 那样因为尺寸不足而拒绝。

> ⚠️ **重要边界：** Lanczos resize 是当前实验协议，不是 Stein 理论所必需的步骤。real 与不同生成器的原始尺寸分布不同，resize 是否发生以及缩放比例可能与标签相关，因此当前结果仍可能包含重采样混杂。文档后面会单独解释这一点。

### SReC 在这里输出什么

SReC 是一个真实图无损压缩概率模型。它不是只输出一张重建图，而是对待编码像素输出离散逻辑斯蒂混合条件分布。[^1]

对位置 $$i$$，通道 $$c$$ 和已有上下文 $$C_i$$，模型提供：

$$
p_\theta(y_{i,c}\mid C_i),
\qquad
y_{i,c}\in\{0,1,\ldots,255\}.
$$

实现中 `channel_log_probabilities` 不只读取观察值的概率，而是分 8 个 symbol chunks，每块 32 个取值，精确枚举 0–255 的全部符号。最终得到的张量形状是：

$$
[B,256,H_s,W_s].
$$

为了避免 SReC 上游 RGB 参数解析函数对 logits 视图做原地修改，代码会先执行 `isolated_logits = logits.clone()`。这是一个必要的实现修复：否则同一个 block 第二次评分时可能悄悄对应不同的概率参数。

由于离散 logistic 质量计算存在浮点截断，枚举后的 log PMF 再通过 `logsumexp` 做一次 FP64 精确归一化：

$$
\log p(y)
\leftarrow
\log \widehat p(y)
-
\log\sum_{v=0}^{255}\widehat p(v).
$$

### SReC 有三个尺度，为什么方法只读取最细尺度

对 256×256 输入，SReC 连续执行三次 2×2 平均池化：

$$
256\times256
\rightarrow
128\times128
\rightarrow
64\times64
\rightarrow
32\times32.
$$

最粗的 32×32 图像按 uniform code 处理。随后模型从粗到细预测：

| 内部尺度 | 粗条件 | 要恢复的分辨率 | 每个预测阶段的空间网格 | 每通道每阶段条件数 |
| --- | --- | --- | --- | ---: |
| $$s=0$$ | 32×32 | 64×64 | 32×32 | 1,024 |
| $$s=1$$ | 64×64 | 128×128 | 64×64 | 4,096 |
| $$s=2$$ | 128×128 | 256×256 | 128×128 | 16,384 |

代码按照 $$s=(2,1,0)$$ 保存，即从最细预测尺度到最粗预测尺度。P4 中的 `gap0` 对应内部尺度 $$s=2$$。

Fine-Scale 方法只读取：

$$
s=2:
128\times128
\rightarrow
256\times256.
$$

理由不是“最细尺度数值更大”，而是它在固定 128 粗结构后直接描述最终 256 子像素如何形成，最接近生成器解码、上采样和真实图局部成像微结构。中、粗尺度更多混入场景布局、物体结构和真实来源内容差异。FSD 的成功也提示我们，应优先描述大量局部形成关系，而不是把粗语义与细取证信号未经校准地求和。[^10]

历史 Multiscale 开发实验曾把 $$s=2,1,0$$ 的 U 统计直接相加，但全量结果显示最细尺度在 7 个生成器上全部更强。当前 7,000 张测试图因此属于尺度选择的开发证据；Fine-Scale 选择从现在起被冻结，仍需要新的格式匹配清单做 untouched confirmation。

### 为什么最细尺度有三个阶段而不是四个

一个高分辨率 2×2 块有四个位置：左上、右上、左下、右下。SReC 依次预测前三个位置，第四个位置由粗像素平均值和前三个值唯一确定。

```mermaid
flowchart LR
    accTitle: 单尺度二乘二解码顺序
    accDescr: 每个粗像素约束一个高分辨率二乘二块，SReC 依次预测三个子像素，最后一个由块总和守恒确定。

    coarse_value([📥 粗尺度像素]) --> stage_zero[⚙️ 预测左上]
    stage_zero --> stage_one[⚙️ 预测右上]
    stage_one --> stage_two[⚙️ 预测左下]
    stage_two --> last_pixel([🔒 确定右下])

    classDef input_style fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef fixed_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class coarse_value input_style
    class stage_zero,stage_one,stage_two process_style
    class last_pixel fixed_style
```

设某个颜色通道的四个高分辨率像素为 $$y_0,y_1,y_2,y_3$$，粗尺度平均像素为 $$x$$。在没有边界 padding 的 256 协议下：

$$
y_0+y_1+y_2+y_3=4x.
$$

因此只需概率预测前三个像素：

$$
y_3=4x-y_0-y_1-y_2.
$$

这条等式正是“feasible fibre”不是随意命名的原因。

### 一张 256 图像总共检查多少条件

最细尺度有 3 个阶段和 3 个颜色通道；每通道每阶段有 $$128^2=16{,}384$$ 个条件位置。因此：

$$
N_{\mathrm{fine}}
=
3\times3\times128^2
=
147{,}456.
$$

U 统计不会把 147,456 个条件一次性混在一起。代码在每个阶段、通道内分别以 $$n=16{,}384$$ 形成去偏 U 统计，再对 RGB 和三个阶段固定求和。

## 🔒 模块二：精确可行纤维

上一模块给出了条件 PMF，但名义的 0–255 符号空间仍然过大：给定粗像素和已经观察的 phase 后，许多像素值在 2×2 守恒关系下根本不可能出现。如果直接在全部 256 个状态上施加 Stein 运动，所谓“主动检验”会离开被固定的粗结构。本模块的任务，就是把状态空间收缩到真正合法的条件自由度。

### 什么叫“纤维”

把 2×2 平均下采样看成算子 $$A$$。对已知粗像素 $$x$$，所有能够产生同一粗像素的高分辨率四元组构成一个逆像集合：

$$
\mathcal F_x
=
\left\{
(y_0,y_1,y_2,y_3)\in\{0,\ldots,255\}^4:
y_0+y_1+y_2+y_3=4x
\right\}.
$$

这个集合就是平均下采样算子在 $$x$$ 上的 fibre。它代表：粗尺度内容完全不变时，高频子像素仍然可以如何变化。

### 顺序预测阶段的精确可行区间

在阶段 $$t$$ 之前，已经观察了 $$y_0,\ldots,y_{t-1}$$。剩余总和为：

$$
R_t
=
4x-
\sum_{j=0}^{t-1}y_j.
$$

当前待预测像素必须给剩余的 $$3-t$$ 个像素留下合法的 0–255 空间，因此其上下界是：

$$
L_t
=
\max\left(0,R_t-(3-t)\times255\right),
$$

$$
U_t
=
\min(255,R_t).
$$

例如阶段 0 还剩三个未知像素；如果 $$4x$$ 很小，当前像素不能大于总剩余；如果 $$4x$$ 很大，当前像素也不能太小，否则其余三个像素即使都取 255 仍无法补足总和。

### 为什么必须截断 SReC 的名义 PMF

SReC 的 logistic mixture 会在 0–255 上给出名义概率 $$p_\theta(y\mid C)$$。但是一旦粗尺度平均值和此前阶段像素固定，区间外的符号在几何上不可能出现。

代码构造：

$$
Z(C,L,U)
=
\sum_{v=L}^{U}
p_\theta(v\mid C),
$$

$$
\widetilde p_\theta(y\mid C,L,U)
=
\frac{
p_\theta(y\mid C)\mathbf 1\{L\le y\le U\}
}{Z(C,L,U)}.
$$

区间外概率被设为精确零，区间内用 FP64 重新归一化。这样构造出来的 Stein 链不可能离开 fibre。

### `invalid_mass` 和 `feasible_width` 是什么

被名义模型放在 fibre 外的概率质量为：

$$
m_{\mathrm{invalid}}=1-Z(C,L,U).
$$

可行区间宽度为：

$$
w_{\mathrm{feasible}}=U-L+1.
$$

实现会记录 `invalid_mass_mean`、`invalid_mass_maximum`、`feasible_width_mean` 和 `feasible_width_minimum`。它们用于审计模型和约束的关系，不直接进入 expanded 主分数。

旧 pilot 的平均 invalid mass 约为 0.00189，但最大值接近 1。这表示大多数条件中名义模型已经尊重可行范围，但个别条件几乎把全部质量放在不可行区间，随后依靠截断重新归一化。数值上可以归一化并不等于建模上没有风险；极端 invalid mass 是当前方法应继续关注的模型失配信号。

### 为什么 observed 必须在区间内

根据 SReC 的 2×2 总和构造，实际目标必然满足：

$$
L_t\le y_t\le U_t.
$$

代码对每个阶段显式检查这一点。若失败，会直接抛出 `observed state outside fibre`，而不是继续给出一个看似正常的分数。这是对实现是否真正遵守 fibre 约束的硬审计。

### 相比“任意像素加一减一”好在哪里

若直接让像素 $$y\rightarrow y\pm1$$，可能改变 2×2 低频平均值，因此变化同时混入粗结构和高频创新。可行 fibre 的作用是先固定 SReC 已经观察到的粗尺度量，再研究条件创新内部的概率平衡。

必须精确表述：当前代码在每个顺序条件的可行标量区间上构造链，而不是一次性在完整四维 fibre 上联合移动四个像素。由于 SReC 本身采用顺序条件分解，若三个条件分布都被充分检验，原则上可以约束对应的联合分布；但有限 landmarks 和上下文别名会削弱这种完整性。

## 🔄 模块三：离散 Barker Stein 生成元

可行纤维只回答了“允许在哪里动”，还没有回答“真实图模型成立时，什么响应应该严格居中”。这一缺口不能靠经验均值或 fake 标签填补。本模块用以截断条件 PMF 为平稳分布的 Barker 生灭链，把合法状态运动转化为一个模型下期望为零的概率流恒等式。

### 为什么要有 Stein 算子

只看 $$-\log p(y)$$ 会选择一个固定的“低概率”方向，而生成图可能比真实模型预期更复杂，也可能更规则、更容易预测。Stein 方法不先指定偏离方向，而是寻找一类在模型成立时都应满足的零均值恒等式。

这里最容易产生一个误解：NLL 确实是单个观察值相对模型的惊讶程度，但“更容易预测”对应的是更高的 $$p(y)$$ 和更低的 NLL，而不是更高的 NLL。设：

$$
p(0)=0.9,
\qquad
p(1)=0.1.
$$

模型自己采样时的平均 NLL 为：

$$
\mathbb E_{Y\sim p}[-\log p(Y)]
=
-0.9\log0.9-0.1\log0.1
\approx
0.325.
$$

若另一个分布 $$q=(1,0)$$ 永远选择模型最可能的状态 0，它显然不等于 $$p$$，但其平均 NLL 反而为：

$$
\mathbb E_{Y\sim q}[-\log p(Y)]
=
-\log0.9
\approx
0.105.
$$

因此，“NLL 高就异常”会漏掉过度规则、过度集中或总是选择高概率状态的分布。对 `NLL−H` 取绝对值可以同时检查过难和过易，但仍然只约束一个标量期望；在 256 状态空间中，许多不同的 $$q$$ 都可以满足：

$$
\mathbb E_q[-\log p(Y)]
=
\mathbb E_p[-\log p(Y)],
$$

却仍有 $$q\ne p$$。这正是从 P4 的低维条件惊讶继续走向 characteristic Stein witness 的数学动机：不是否定惊讶，而是把一个惊讶方向扩展为一族模型平衡条件。

对一个目标条件 PMF $$p$$，若算子 $$\mathcal L_p$$ 满足：

$$
\mathbb E_{Y\sim p}
\left[
\mathcal L_p f(Y)
\right]
=0
$$

对足够丰富的函数 $$f$$ 成立，那么测试图的经验平均显著不为零就构成模型违约证据。

### 可行符号线上的 Barker 生灭链

对相邻且概率均为正的两个状态 $$y$$ 和 $$y+1$$，向右跳转率定义为：

$$
r_p(y)
=
\frac{p(y+1)}{p(y)+p(y+1)}.
$$

向左跳转率定义为：

$$
\ell_p(y)
=
\frac{p(y-1)}{p(y-1)+p(y)}.
$$

如果某条边任一端概率为零，代码把该边速率设为零。特别地，截断 fibre 外的概率为零，所以不会发生离开区间的跳转。Barker balancing function 是离散局部平衡 MCMC 中的标准构造之一。[^5]

### 生成元如何作用在函数上

对任意定义在符号线上的测试函数 $$f$$：

$$
(\mathcal L_p f)(y)
=
\ell_p(y)[f(y-1)-f(y)]
+
r_p(y)[f(y+1)-f(y)].
$$

在边界处不存在的方向自动为零。

### 为什么模型下期望严格为零

Barker 速率满足相邻状态的 detailed balance：

$$
p(y)r_p(y)
=
\frac{p(y)p(y+1)}{p(y)+p(y+1)}
=
p(y+1)\ell_p(y+1).
$$

将所有状态的正向流和反向流配对后得到：

$$
\sum_y p(y)(\mathcal L_p f)(y)=0.
$$

这不是通过真实样本把均值“拟合成 0”，而是由 Markov 生成元与目标 PMF 的可逆性直接推出。实现还随机抽取条件上下文，枚举全部 256 个状态，计算 `stationarity_error`。expanded gate 要求最大误差不超过 $$10^{-12}$$。

### 实际使用的状态测试函数

对第 $$m$$ 个 landmark 状态 $$z_m$$，状态核为：

$$
k_y(y,z_m)
=
\exp\left(
-\frac{(y-z_m)^2}{\sigma_y^2}
\right).
$$

代码直接计算：

$$
\mathcal L_p k_y(y,z_m)
=
\ell_p(y)
[k_y(y-1,z_m)-k_y(y,z_m)]
+
r_p(y)
[k_y(y+1,z_m)-k_y(y,z_m)].
$$

因此每个观察像素不是只贡献一个 NLL，而是对全部 $$M$$ 个 landmark 状态贡献一行方向性概率流。

### 条件零均值与真实自然图不是同一个命题

Stein 恒等式严格成立于模型 PMF $$p_\theta$$：

$$
\mathbb E_{Y\sim p_\theta(\cdot\mid C)}
[\mathcal L_{p_\theta}f(Y)]=0.
$$

它不会自动证明真实自然图条件分布 $$P_R(Y\mid C)$$ 等于 $$p_\theta(Y\mid C)$$。如果 SReC 对某个真实来源校准较差，真实图也可能得到高分；如果某种生成器恰好更接近 SReC 的条件规律，fake 也可能得到低分。这就是为什么后面仍然必须有多来源真实校准和 heldout gate。

## 🔍 模块四：Characteristic 状态–上下文核与 Nyström

一个 Stein 恒等式只对应一个测试方向；如果函数类太贫乏，异常分布仍可能让有限几个期望同时为零。项目此前低维统计的失败已经说明，关键不只是“有没有零均值”，还在于见证类是否足够丰富。本模块用状态核与完整 PMF 上下文核扩展检验方向，再用纯真实 Nyström landmarks 把无限维思想变成可计算近似。

### 为什么只对像素状态做核还不够

同一个像素值 128 在天空、草地和边缘处的含义完全不同。每个位置的条件 PMF 都不同，Stein 算子也是位置相关的。如果只把所有状态流直接平均，不同条件上下文可能抵消。

当前方法不用另一个网络编码上下文，而是把 SReC 输出的完整可行 PMF 本身当作上下文表示：

$$
\mathbf p_i
=
[p_i(0),p_i(1),\ldots,p_i(255)]^\top.
$$

这样，两个位置是否处于相似上下文，由“模型认为哪些像素取值合理”来定义，而不是由语义标签或 fake 监督定义。

### 为什么使用平方根 PMF

代码把 PMF 映射为：

$$
\sqrt{\mathbf p}
=
[\sqrt{p(0)},\ldots,\sqrt{p(255)}]^\top.
$$

因为概率归一化，所以：

$$
\|\sqrt{\mathbf p}\|_2^2=1.
$$

两个 PMF 的代码距离为：

$$
d_p(\mathbf p,\mathbf q)
=
\|\sqrt{\mathbf p}-\sqrt{\mathbf q}\|_2^2
=
2-2\sqrt{\mathbf p}^{\,\top}\sqrt{\mathbf q}.
$$

若采用标准定义 $$H^2(p,q)=\frac12\|\sqrt p-\sqrt q\|_2^2$$，那么代码中的距离等于 $$2H^2$$。常数因子最终被核带宽吸收。

### 上下文核和联合核

上下文 RBF 为：

$$
k_p(\mathbf p,\mathbf q_m)
=
\exp\left(
-\frac{
\|\sqrt{\mathbf p}-\sqrt{\mathbf q_m}\|_2^2
}{\sigma_p^2}
\right).
$$

状态与上下文联合核为：

$$
k((y,\mathbf p),(z_m,\mathbf q_m))
=
k_y(y,z_m)k_p(\mathbf p,\mathbf q_m).
$$

对当前条件位置 $$i$$ 和 landmark $$m$$，未经白化的 Stein 行为：

$$
g_{i,m}
=
[\mathcal L_{p_i}k_y(y_i,z_m)]
k_p(\mathbf p_i,\mathbf q_m).
$$

其作用是：只有状态偏移方向和条件分布上下文都相似的违约，才会在同一个核方向上相干累积。

### “Characteristic”应该如何严格理解

高斯 RBF 在适当空间上具有 characteristic/universal 性质；配合能够刻画目标分布的 Stein 算子，完整 RKHS discrepancy 可以比少量手工矩检查更丰富。连续空间 KSD 的基础工作由 Liu 等和 Chwialkowski 等系统提出；离散序列上的 KSD 工作进一步说明了连通状态图、平稳生成元和丰富核见证的重要性。[^2][^3][^4]

但当前实现只有有限的 $$M=64$$ 个 landmarks，因此严格说是 characteristic kernel 的 Nyström 有限维近似，不是完整无限维 characteristic 保证。若异常方向落在有限 landmark 子空间之外，分数仍然可能接近零。

### landmarks 如何只用真实图确定

expanded 配置从四个真实来源的 fit 集中，每个来源确定性选择 16 张图，共 64 张 landmark images。每张图对 Fine-Scale 的每个阶段、通道选择一个位置，所以每个 stage/channel 都得到：

$$
M=64\times1=64
$$

个 landmark pairs：

$$
(z_m,\sqrt{\mathbf q_m}).
$$

位置不是永远取左上角，也不调用随机数。代码对下列 identity 做 SHA-256：

```text
path | scale | stage | channel
```

哈希决定循环偏移；当每图取多个位置时，再在全部空间位置上等间隔展开。这保证同一路径和配置重复运行得到完全相同的 landmarks。

### 核带宽如何确定

对一个固定的 Fine-Scale stage/channel，代码计算 landmark 间的两类成对平方距离。状态带宽使用所有正状态距离的中位数：

$$
\sigma_y^2
=
\operatorname{median}_{m\ne n,+}
(z_m-z_n)^2.
$$

上下文带宽使用正 Hellinger 几何距离的中位数：

$$
\sigma_p^2
=
\operatorname{median}_{m\ne n,+}
\|\sqrt{\mathbf q_m}-\sqrt{\mathbf q_n}\|_2^2.
$$

如果所有正距离为空，则状态带宽回退到 1，上下文带宽回退到 $$10^{-6}$$。这属于只由 real landmark 几何决定的 median heuristic，没有读取 fake 来选带宽。

### Nyström Gram 矩阵

每个 Fine-Scale stage/channel 单独形成一个 $$64\times64$$ Gram 矩阵：

$$
K_{mn}
=
k((z_m,\mathbf q_m),(z_n,\mathbf q_n)).
$$

Fine-Scale 总共有：

$$
1\ \text{scale}
\times3\ \text{stages}
\times3\ \text{channels}
=9
$$

个独立 Gram 矩阵。

Nyström 方法用有限 landmark 子集近似大规模核特征，是核机器中经典的计算降维手段。[^6]

### ridge 和逆平方根白化

为了避免 Gram 矩阵接近奇异，代码加入：

$$
\lambda
=
10^{-4}
\frac{\operatorname{tr}(K)}{M}.
$$

若：

$$
K+\lambda I
=
V\Lambda V^\top,
$$

则保存：

$$
W
=
(K+\lambda I)^{-1/2}
=
V\Lambda^{-1/2}V^\top.
$$

每个原始 Stein 行 $$\mathbf g_i$$ 被映射为：

$$
\boldsymbol\psi_i
=
\mathbf g_iW.
$$

直观上，如果两个 landmarks 高度冗余，未经白化的坐标会把同一个方向重复计算多次；逆平方根把 landmark 坐标转成近似正交、尺度可比较的 RKHS 坐标。

真实门控要求所用 Gram 矩阵的最大条件数不超过 $$10^8$$。当前 landmark cache 的全部矩阵均通过该数值条件。

### 特征维度到底是多少

expanded 使用 $$M=64$$：

| 聚合层级 | 核特征维度 |
| --- | ---: |
| 一个通道 | 64 |
| 一个阶段的 RGB | $$3M=192$$ |
| Fine-Scale 三个阶段 | $$9M=576$$ |

Fine-Scale 主流程不会把 576 维向量交给分类器，而是在每个通道内直接形成 U 统计量，然后固定求和。因此 576 是隐式 witness 坐标总量，不是一个用于 fake 监督训练的“检测特征”。

## 📊 模块五：单图 U 统计与最细尺度聚合

上一模块为每个条件位置生成一个 Stein 向量，但检测单位是一张图，而不是单个像素。简单求特征范数会把每个位置必然存在的自能量也计入异常；把所有位置当 IID 又会夸大有效样本数。本模块使用去偏 U 统计，只累计不同位置之间相干的概率流，并坚持在图像层面做后续阈值校准。

### 从条件位置到均值见证

对固定的 Fine-Scale stage/channel 的 $$n=128^2$$ 个条件位置，白化特征均值为：

$$
\overline{\boldsymbol\psi}
=
\frac1n
\sum_{i=1}^{n}
\boldsymbol\psi_i.
$$

若每个观察符号都服从其对应模型 PMF，理论上的条件均值为零；系统性违约会让大量位置在某些共同方向上形成非零均值。

### V 统计量是什么

最直接的平方范数为：

$$
V
=
\|\overline{\boldsymbol\psi}\|_2^2
=
\frac{1}{n^2}
\sum_{i,j}
\boldsymbol\psi_i^\top\boldsymbol\psi_j.
$$

它包括 $$i=j$$ 的自相似对角项。即使跨位置平均流接近零，每个位置自身的特征能量仍为正，因此 V 统计有有限样本正偏。

旧 P2 把 V 作为诊断分数；Fine-Scale 方法只使用 U 统计为主指标。

### U 统计量如何去掉自相似偏差

代码使用：

$$
U
=
\frac{n}{n-1}
\|\overline{\boldsymbol\psi}\|_2^2
-
\frac{1}{n(n-1)}
\sum_{i=1}^{n}
\|\boldsymbol\psi_i\|_2^2.
$$

展开可得：

$$
U
=
\frac{1}{n(n-1)}
\sum_{i\ne j}
\boldsymbol\psi_i^\top\boldsymbol\psi_j.
$$

所以 U 只保留不同位置之间相干的 Stein 流，而不奖励某个位置单独拥有很大的特征能量。

### U 统计量为什么可能为负

总体 KSD 平方是非负的，但有限样本去偏 U 估计可以略小于零，因为不同位置的 Stein 向量可能反向相关。代码不会把负数截断为零，因为截断会重新引入偏差并改变排序。

此外，图像空间位置并非 IID。上述对角去除在代数上完全正确，但“无偏估计某个 IID 总体 KSD”的统计解释需要额外独立或交换性条件。当前方法把 U 当作单图异常统计量，并通过独立真实图做图像级校准，不把像素数当作独立样本数来报告 p-value。

### RGB 和三个阶段如何聚合

对一个阶段：

$$
U_{2,t}
=
U_{2,t,R}+U_{2,t,G}+U_{2,t,B}.
$$

最终分数只在最细尺度的三个阶段间求和：

$$
T_{\mathrm{FSFCS}}
=
U_{2,0}+U_{2,1}+U_{2,2}.
$$

因此没有尺度权重、尺度选择网络或 fake 监督融合头。阶段与 RGB 的等权来自同一尺度、同一 landmark 数和同一 U 统计定义；尺度之间则不再假设数值可以直接相加。

### 为什么删除 Multiscale direct sum

历史版本直接使用 $$T_2+T_1+T_0$$。但三个尺度的条件数量、Gram 几何、真实方差和尾部并不相同，U 统计分别归一化位置数并不意味着它们处于同一个可加坐标系。全量开发实验给出：

- 最细尺度 pooled/macro AUROC：0.8217/0.8227
- 中尺度 pooled/macro AUROC：0.7270/0.7272
- 粗尺度 pooled/macro AUROC：0.6772/0.6767
- 未校准 direct sum pooled/macro AUROC：0.7611/0.7615

最细尺度在 7 个生成器上全部超过 direct sum；分层 bootstrap 的 AUROC 差值 95% 区间为 $$[0.0532,0.0682]$$。因此删除 direct sum 是对一个被全量实验证伪的聚合假设进行收缩，不是增加新的工程融合器。

### `score_tangent` 是什么，主分数有没有使用它

`channel_characteristic_summary` 还计算了一个 proper-score tangent：

$$
t
=
\frac1n
\sum_i
\left[
-\log p_i(y_i)-H(p_i)
\right].
$$

它就是 P4 熟悉的实际信息量减模型熵，只不过这里基于截断后的可行 PMF。代码把 RGB 的三个 tangent 保存在 `score_tangent` 中，主要用于兼容、诊断或未来比较。

**Fine-Scale 最终分数没有使用 tangent，也没有把 tangent 与 U 统计融合。** 因此当前方法的主要结果来自 characteristic Stein probability-flow，而不是把 P4 的 `NLL−H` 偷偷加回来。

### 分块计算如何控制显存

完整计算需要枚举 256 个符号，并对每个位置计算 64 个 landmark 核。实现使用两个互不改变数学结果的计算分块：

- `symbol_chunk=32`：每次枚举 32 个像素符号，共 8 次拼成完整 PMF
- `position_chunk=256`：每次处理 256 个空间条件位置

symbol chunk 和 position chunk 只是内存调度，不是抽样近似。真正的统计近似来自 64-landmark Nyström 子空间。

## 🛡️ 模块六：纯真实拟合、阈值门控与冻结评估

Stein 恒等式对模型分布精确，却不自动保证 SReC 等于所有真实图来源。一个理论上正确的算子仍可能因为模型失配而把 ImageNet、COCO 或高质量摄影图误判为异常。因此，real-only 不是一句训练声明，而是一套数据角色隔离与失败门控协议：fit real 定义 witness，calibration real 冻结阈值，heldout real 决定方法是否有资格读取 fake 做评估。

### 哪些部分需要“拟合”

这个方法没有二分类训练。Fine-Scale 阶段只拟合或确定：

1. 最细尺度每个 stage/channel 的真实 landmark pairs
2. 状态核和上下文核的 median bandwidth
3. Nyström Gram ridge 与逆平方根
4. 每个真实来源的 95% 校准阈值
5. 真实来源之间的稳定性审计

这些操作全部只读取 real。

### 概率模型 checkpoint 的来源

当前实现加载 `outputs/srec_paired_adapt_p4_continual_groupdro/srec_paired_adapt.pt`。其基础 SReC checkpoint 在真实 Open Images 上训练，项目侧 P4 适配使用 COCO、ImageNet 和 LSUN 的真实图，没有使用 fake。

因此准确表述是：

- 方法是 real-only
- 当前 Fine-Scale landmark/gate 不使用 LSUN
- 但底层冻结 SReC checkpoint 的历史真实适配包含 LSUN
- 所以不能把整体方法称为 no-LSUN

### Fine-Scale 真实数据如何划分

四个真实来源为 COCO Train、ImageNet、DIV2K Train HR 和 Flickr2K HR。每个来源使用：

| 角色 | 每来源 | 四来源合计 | 用途 |
| --- | ---: | ---: | --- |
| fit | 320 | 1,280 | 真实分数稳定性；landmarks 从其中抽取 |
| calibration | 80 | 320 | 冻结来源平衡阈值 |
| heldout | 80 | 320 | 独立真实误报门控 |
| 合计 | 480 | 1,920 | 全部唯一 real 路径 |

64 张 landmark images 是 1,280 张 fit real 的子集；其他 fit real 不进入 Gram landmark 构造，但会参与 fit 来源中位数稳定性检查。

### 路径如何确定性选择

脚本使用：

```text
SHA256(seed | lowercase absolute path)
```

对每个来源内部排序，然后按角色取固定数量。这样同一数据根目录、种子和参数会产生相同清单，不依赖文件系统枚举顺序。

fit、calibration、heldout 路径不得重复；如果 real manifest 含 `content_sha256`，内容哈希也不得重复。发现非 real 标签、缺文件、路径重复或内容重复时，脚本直接失败。

### 来源平衡阈值如何确定

对每个真实来源 $$r$$ 的 80 张 calibration scores，计算 empirical 95% `higher` quantile：

$$
\tau_r
=
Q_{0.95}^{\mathrm{higher}}
\left(
\{T(x):x\in\mathcal C_r\}
\right).
$$

最终阈值取最保守来源：

$$
\tau
=
\max_r\tau_r.
$$

图像被判为异常的规则与 gate 完全统一：

$$
T(x)\ge\tau.
$$

这种做法避免样本更多或分数更低的真实来源支配 pooled threshold。它是来源平衡的真实经验次序阈值；在交换性和恰当次序统计量条件下与 split conformal 校准思想一致，但当前实现不应脱离目标真实域宣称任意分布下的 FPR 保证。[^7]

Fine-Scale 专属阈值只从 calibration real 重新计算，不能复用 Multiscale 阈值。当前值为：

$$
\tau_{\mathrm{fine}}
=
1.9971436267\times10^{-7}.
$$

### heldout real gate 检查什么

Fine-Scale gate 同时要求：

| 门控项 | 通过条件 |
| --- | ---: |
| PMF 最大归一化误差 | ≤ $$10^{-12}$$ |
| Stein 最大平稳性误差 | ≤ $$10^{-12}$$ |
| 所有分数为有限数 | 必须为真 |
| 最大 Gram 条件数 | ≤ $$10^8$$ |
| 320 张 heldout real 总 FPR | ≤ 10% |
| 任一真实来源 heldout FPR | ≤ 20% |
| fit 来源中位数跨度 | ≤ 2 个全局 MAD |

Fine-Scale 的实际 gate 结果为：

- 320 张 heldout real 总 FPR：3.125%
- COCO/Div2K/Flickr2K/ImageNet FPR：1.25%/6.25%/3.75%/1.25%
- fit 来源中位数跨度：0.555 MAD
- 所有 Fine-Scale 分数有限

因此 Fine-Scale 自己的 real gate 通过；这不是沿用 Multiscale 的 gate 结论。

fit 来源跨度具体定义为：

$$
m_r
=
\operatorname{median}
\{T(x):x\in\mathcal F_r\},
$$

$$
s
=
1.4826
\operatorname{median}_{x\in\mathcal F}
|T(x)-\operatorname{median}_{\mathcal F}T|+10^{-8},
$$

$$
\operatorname{spread}
=
\frac{\max_r m_r-\min_r m_r}{s}.
$$

### 为什么 fake 要在真实门控之后读取

严格模式的数据访问顺序为：

```mermaid
flowchart LR
    accTitle: 纯真实冻结协议
    accDescr: 模型、landmarks、核参数和阈值先在三段互斥真实数据上冻结，只有真实门控通过后才读取 GenImage fake 并计算指标。

    real_fit[(💾 Fit real)] --> fit_operator[⚙️ 拟合 landmarks]
    real_calibration[(💾 Calibration real)] --> freeze_threshold[🛡️ 冻结阈值]
    real_heldout[(💾 Heldout real)] --> check_gate{🔍 检查 FPR}
    fit_operator --> freeze_threshold
    freeze_threshold --> check_gate
    check_gate -->|通过| read_fake[📥 读取 fake]
    read_fake --> report_metrics([📊 报告指标])

    classDef data_style fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef guard_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class real_fit,real_calibration,real_heldout data_style
    class fit_operator,read_fake process_style
    class freeze_threshold,check_gate,report_metrics guard_style
```

如果使用 `-AllowFailedRealGateDiagnostic`，真实门控失败后也可以读取 fake，但报告会标记 `promotable=false`。该选项不会让 fake 进入 landmark、带宽、阈值或权重拟合，只是允许完成非晋升性质的诊断。

### expanded 开发测试如何构造

GenImage-Tiny 包含 7 个生成器上下文：ADM、BigGAN、GLIDE、Midjourney、SD-v1.5、VQDM 和 Wukong。每个上下文确定性选择：

- 500 张该目录的 `nature` 图像
- 500 张该目录的 `ai` 图像

因此：

$$
N_{\mathrm{test,real}}=7\times500=3{,}500,
$$

$$
N_{\mathrm{test,fake}}=7\times500=3{,}500,
$$

$$
N_{\mathrm{test,total}}=7{,}000.
$$

每生成器 AUROC/AP/bACC 使用该生成器自己的 500 nature 与 500 fake；pooled 指标使用全部 3,500 real 与 3,500 fake。还会报告 macro AUROC 和 minimum-generator AUROC，避免 pooled 数字掩盖困难生成器。

必须明确：这 7,000 张图已经被用于比较三个尺度并选择 Fine-Scale，因此它们现在是**开发结果**，不是 Fine-Scale 冻结后的 untouched confirmation。阈值仍然完全 real-only，但方法选择读取过 fake 指标。

### 指标如何计算

AUROC 只依赖连续分数排序。AP 同时受正类比例影响；expanded pooled 和每生成器测试都是 1:1，因此 AP 的随机基准为 0.5。

冻结阈值下：

$$
\operatorname{bACC}
=
\frac12
\left(
\operatorname{TPR}+\operatorname{TNR}
\right).
$$

只有 real gate 通过的阈值结果才具有当前协议规定的数值门控地位；是否能够成为论文主结果还需要格式匹配和 untouched confirmation。

### 断点续跑保存什么

expanded 使用逐图 JSONL：

- `real_scores.jsonl`
- `test_scores.jsonl`

每完成一张图就追加一行，只缓存成功路径。重新运行时成功样本会跳过，失败样本会重试。历史 expanded cache 保存三个单尺度 U 分数和 Multiscale 总分；Fine-Scale 最终只读取 `T_SCALE2_FIBRE_KSD_U`，不读取中、粗尺度或 direct sum。

## 📈 最终开发结果、当前地位与局限

这一节的价值不只是给出一个 AUROC。它要回答三个更重要的问题：Stein 信号在扩量后是否仍存在、Multiscale 的设计假设是否成立、以及真实门控与测试排序之间究竟差在哪里。结果支持 Fine-Scale 条件流具有可重复信号，同时也否定了 tiny pilot 的强结论和未校准尺度求和。

### 为什么从 Multiscale 收缩到 Fine-Scale

最初 P2 的 4 real/12 fake tiny pilot 中，Multiscale U 达到 0.9792 AUROC，但样本极小且路径被反复使用。随后 12/group 和 Chameleon 复用实验分别降到 0.6794，并在 Chameleon-B 出现接近随机或反转。这个过程说明 tiny 结果严重高估稳定性。

最终 expanded 实验使用 1,920 张 gate real，并对 7 个生成器各取 500 real + 500 fake。三个单尺度和 direct sum 的结果为：

| 读出 | Pooled AUROC | Macro AUROC | AP |
| --- | ---: | ---: | ---: |
| **Fine-Scale $$T_2$$** | **0.8217** | **0.8227** | **0.8015** |
| Middle $$T_1$$ | 0.7270 | 0.7272 | 0.6837 |
| Coarse $$T_0$$ | 0.6772 | 0.6767 | 0.6788 |
| Multiscale direct sum | 0.7611 | 0.7615 | 0.7348 |

Fine-Scale 在 7 个生成器上全部超过 direct sum。以生成器和标签分层的 1,000 次 bootstrap 给出：

$$
\operatorname{AUROC}(T_2)
-
\operatorname{AUROC}(T_{\mathrm{sum}})
=
0.0606,
$$

$$
95\%\ \mathrm{CI}
=
[0.0532,0.0682].
$$

因此，当前方法删除未经尺度校准的 direct sum，只保留理论上最接近最终像素形成的 128→256 fibre。

### Fine-Scale 专属真实门控

Fine-Scale 阈值只用 320 张 calibration real 冻结，不读取 fake：

$$
\tau_{\mathrm{fine}}
=
1.9971436267\times10^{-7}.
$$

320 张 heldout real 的总体 FPR 为 3.125%；COCO、DIV2K、Flickr2K、ImageNet 分别为 1.25%、6.25%、3.75%、1.25%；fit 来源中位数跨度为 0.555 MAD。Fine-Scale real gate 全部通过。

### 7,000 张开发测试最终结果

| 生成器 | AUROC | AP | 冻结阈值 bACC | Real FPR | Fake TPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADM | 0.6855 | 0.7045 | 0.5420 | 1.8% | 10.2% |
| BigGAN | **0.9394** | **0.9306** | **0.7160** | 1.8% | 45.0% |
| GLIDE | **0.9182** | **0.8930** | **0.6690** | 2.6% | 36.4% |
| Midjourney | 0.8048 | 0.7613 | 0.5450 | 1.8% | 10.8% |
| SD-v1.5 | 0.8182 | 0.7494 | 0.5220 | 2.0% | 6.4% |
| VQDM | 0.8153 | 0.7726 | 0.5720 | 2.6% | 17.0% |
| Wukong | 0.7775 | 0.7184 | 0.5240 | 2.8% | 7.6% |

总体结果：

- pooled AUROC：0.8217
- macro AUROC：0.8227
- minimum-generator AUROC：0.6855
- AP：0.8015
- 冻结阈值 bACC：0.5843
- test real FPR：2.20%
- fake TPR：19.06%
- 分层 bootstrap pooled AUROC 95% 区间：$$[0.8122,0.8316]$$

相较 Multiscale 阈值的 6.2% fake TPR，Fine-Scale 专属真实阈值把 TPR 提升到 19.06%，但对 ADM、SD-v1.5 和 Wukong 仍然较弱。

### 这些结果的统计地位

landmarks、带宽、白化和 Fine-Scale 阈值全部只用 real，因此检测器拟合仍是 real-only。但 Fine-Scale 是在查看 expanded fake 的三个尺度结果后选定的，所以当前 7,000 张图是**开发证据**，不是 untouched confirmation。正式论文必须在新清单或新数据集上冻结确认。

0.8217 不是一个可以单独证明方法成功的数字，但它仍然给出了三项有价值的机制证据：

1. 七个生成器 AUROC 全部高于 0.5，说明 Fine-Scale Stein 流不是只在某一个 tiny 生成器块上偶然有效
2. pooled AUROC 的分层 bootstrap 95% 区间为 $$[0.8122,0.8316]$$，说明在当前开发总体上存在稳定排序，而不是数十张样本造成的大幅随机波动
3. 独立 heldout real gate 通过，说明信号不是依靠把多来源真实图整体推到高误报区域换来的

同时，这个数字也清楚地暴露了方法尚未解决的部分：ADM 只有 0.6855，冻结阈值的总体 fake TPR 只有 19.06%，而格式和 resize 混杂仍未消除。因此项目当前最有价值的产出不是“已经超过所有方法”，而是形成了一个理论上可审计、全量实验中可复现、失败边界明确的 real-only 形成一致性检验，并准确定位了下一步必须解决的因果混杂与条件模型覆盖问题。

### 方法当前最重要的理论优点

- **零均值来自算子：** Stein null 由模型 PMF 的 detailed balance 推出，不靠真实训练集把特征均值强行调成零
- **固定粗结构：** 状态运动被限制在 128→256 的 2×2 平均可行纤维，只改变最细条件创新
- **不猜 fake 方向：** characteristic joint kernel 比固定 NLL、偏度或少量 DCT 矩更丰富
- **没有 fake 分类头：** landmarks、带宽、白化和阈值都只依赖 real
- **不再错误融合尺度：** 删除被全量实验证伪的未校准 direct sum
- **U 统计去掉自能量：** 主分数关注跨位置一致的违约，而不是单位置特征范数

### 方法当前最重要的漏洞

#### 格式与 resize 混杂

当前 3,500 张 real 全为 JPEG，3,500 张 fake 全为 PNG，格式标签本身可达到 1.0 AUROC；real/fake 原始宽高没有任何完全相同的组合。最细尺度尤其可能放大 JPEG、插值和历史重采样痕迹。当前 AUROC 不能全部解释为生成机制差异。图像重采样本身可以留下可检测痕迹。[^9]

#### 方法选择不是 untouched

Fine-Scale 是根据本次 7,000 张开发集的尺度消融确定的。现在可以冻结方法，但必须用新的格式匹配、尺寸有共同支持的清单确认。

#### 模型真实分布差距

Stein identity 对 $$p_\theta$$ 精确，对真实自然图分布不自动精确。SReC 条件模型的来源偏差可能直接变成真实误报。

#### 只处理 256 支持

输入被统一到 256，可能抹掉原生高分辨率微结构，也可能对 real/fake 施加不同强度的 resize。当前还没有实现 native high-resolution fibre。

#### 有限 landmark 与上下文别名

64 个 landmarks 只能覆盖有限 witness 子空间；上下文只用预测 PMF $$\mathbf p_\theta(\cdot\mid C)$$ 表示。两个不同空间上下文如果被模型映射成相同 PMF，核会把它们视为相同。

#### 空间依赖与一般 OOD 边界

同一图中的位置高度相关。U 统计的对角去偏不等于获得 147,456 个独立样本，因此输出是图像异常分数，不是像素级显著性 p-value。在不对 OOD 施加结构条件时，real-only 方法也不能无条件保证识别所有未知分布。[^8]

### 创新点应该如何表述

比较稳妥的论文式表述是：

> 我们固定真实图概率编码器的 128×128 粗尺度结构，把 128→256 最细预测中的 2×2 平均约束显式写成顺序可行纤维；在每个可行区间上构造以真实条件 PMF 为平稳分布的 Barker Stein 生成元，并用状态–完整条件 PMF 的联合 characteristic kernel 与纯真实 Nyström landmarks，形成无需 fake 方向的单图去偏 Stein discrepancy。

不要把创新说成“第一次使用 KSD”，因为 KSD、离散 KSD、Barker 局部平衡和 Nyström 都有现成理论。可能的新意是把这些对象与 SReC 精确最细可行纤维、单图 AI 检测和严格 real-only 门控组合起来；正式 novelty 边界仍需系统 related-work 检索确认。

### 60 秒答辩讲法

> 这个方法建立在只用真实图训练的 SReC 条件概率模型上。我固定 128×128 粗结构，只检查它恢复 256×256 图像时的最细条件创新。每个粗像素对应一个高分辨率 2×2 块，前三个子像素被顺序预测，第四个由块平均守恒确定，因此每一步都有精确可行区间。我把模型的 256 符号分布截断到这个 fibre，在可行符号线上构造以该条件分布为平稳态的 Barker 生灭链。模型成立时，Stein 概率流对任意测试函数的期望为零；为了不预先猜生成图违背哪个矩，我使用像素状态 RBF 与完整条件 PMF 的 Hellinger-RBF 联合核，并用多来源真实图拟合 Nyström landmarks。最后在三个 2×2 phase 和 RGB 上计算去偏 U 统计并求和，不使用 fake 分类头。开发集 pooled/macro AUROC 为 0.8217/0.8227，但格式混杂和 untouched confirmation 仍待解决。

### 快速记忆卡

| 问题 | 一句话答案 |
| --- | --- |
| 输入 | EXIF 修正后的 RGB，Lanczos resize + center crop 到 256 |
| 条件尺度 | 只读取 128→256 的 Fine-Scale |
| fibre | 保持 2×2 块总和不变的顺序可行像素区间 |
| Stein 链 | 可行区间内的最近邻 Barker 生灭链 |
| 零均值来源 | 模型 PMF 下的 detailed balance |
| 上下文表示 | 完整截断条件 PMF 的平方根 |
| 联合核 | 状态 RBF × Hellinger-PMF RBF |
| 近似 | 每个 stage/channel 64 个真实 Nyström landmarks |
| 主统计 | 去掉对角自能量的 U 统计 |
| 聚合 | Fine-Scale 三阶段与 RGB 固定求和 |
| fake 是否参与拟合/阈值 | 否 |
| 开发结果 | pooled/macro AUROC 0.8217/0.8227 |
| 最大优点 | 有模型零恒等式，不猜 fake 偏移方向 |
| 最大问题 | 格式/resize 混杂与尚无 untouched confirmation |
| 数据规模 | 1,920 gate real；3,500 test real；3,500 fake |

## 🔗 参考文献与实现位置

### 主要实现

- [Fine-Scale real/fake 完整数据流可视化](../visualizations/DATAFLOW_VISUALIZATION.md)：39 步成对 PNG 与逐模块解释
- `../operator.py`：Fine-Scale block 提取、U 统计评分与冻结 detector
- `../stein.py`：精确 PMF、可行 fibre、Barker rates、联合核、Nyström 和 U 统计
- `../preprocessing.py`：EXIF/RGB/Lanczos/center-crop 输入协议
- `../scripts/fit_landmarks.py`：纯真实 Nyström landmarks 拟合
- `../scripts/calibrate_real.py`：calibration/heldout real 阈值与门控
- `../scripts/score_manifest.py`：可断点续跑的单图评分与指标汇总
- `../artifacts/fine_scale_landmarks.pt`：可用 `weights_only=True` 读取的纯数据 landmark artifact
- `../results/genimage_tiny_development.json`：7,000 张开发集结果和方法选择披露
- `../../../third_party/srec/src/network.py`：仓库内置 SReC 多尺度 2×2 顺序概率分解

### 参考文献

[^1]: Cao, S., Wu, C.-Y., & Krähenbühl, P. (2020). “Lossless Image Compression through Super-Resolution.” _CVPR 2020_. https://arxiv.org/abs/2004.02872

[^2]: Liu, Q., Lee, J., & Jordan, M. (2016). “A Kernelized Stein Discrepancy for Goodness-of-fit Tests.” _ICML 2016_. https://proceedings.mlr.press/v48/liub16.html

[^3]: Chwialkowski, K., Strathmann, H., & Gretton, A. (2016). “A Kernel Test of Goodness of Fit.” _ICML 2016_. https://proceedings.mlr.press/v48/chwialkowski16.html

[^4]: Amin, A. N., Weinstein, E. N., & Marks, D. S. (2023). “A Kernelized Stein Discrepancy for Biological Sequences.” _ICML 2023_. https://proceedings.mlr.press/v202/amin23a.html

[^5]: Zanella, G. (2020). “Informed Proposals for Local MCMC in Discrete Spaces.” _Journal of the American Statistical Association_. https://doi.org/10.1080/01621459.2019.1585255

[^6]: Williams, C. K. I., & Seeger, M. (2000). “Using the Nyström Method to Speed Up Kernel Machines.” _NeurIPS 2000_. https://proceedings.neurips.cc/paper/2000/hash/19de10adbaa1b2ee13f77f679fa1483a-Abstract.html

[^7]: Angelopoulos, A. N., & Bates, S. (2021). “A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.” https://arxiv.org/abs/2107.07511

[^8]: Fang, Z., Li, Y., Lu, J., Dong, J., Han, B., & Liu, F. (2022). “Is Out-of-Distribution Detection Learnable?” _NeurIPS 2022_. https://arxiv.org/abs/2210.14707

[^9]: Popescu, A. C., & Farid, H. (2005). “Exposing Digital Forgeries by Detecting Traces of Resampling.” _IEEE Transactions on Signal Processing_. https://farid.berkeley.edu/downloads/publications/sp05.pdf

[^10]: Nguyen, T. D., Azizpour, A., & Stamm, M. C. (2025). “Forensic Self-Descriptions Are All You Need for Zero-Shot Detection, Open-Set Source Attribution, and Clustering of AI-generated Images.” _CVPR 2025_. https://arxiv.org/abs/2503.21003

---

_最后更新：2026-08-29 · 当前方法：Fine-Scale Feasible-Fibre Characteristic Stein · expanded 结果为尺度选择后的开发证据_
