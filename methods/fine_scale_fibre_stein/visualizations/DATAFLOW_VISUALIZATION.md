# Fine-Scale Feasible-Fibre 完整数据流可视化

_左侧始终为 ADM fake，右侧始终为 ImageNet real；所有 PNG 内部均无文字、坐标、标题和图例。_

---

## 📋 阅读说明

### 两张样本

- Fake：`D:\Genimage-Tiny\imagenet_ai_0508_adm\train\ai\992_adm_24.PNG`
- Real：`D:\Genimage-Tiny\imagenet_ai_0508_adm\train\nature\n12998815_2743.JPEG`

沿用 P4 可视化中的同一对红色蘑菇。Fake 原图为 256×256，real 原图为 1200×1123。Fake 不发生几何缩放，real 会先把短边缩到 256，再中心裁剪。

### 当前样本的最终数值

| 样本 | Fine-Scale 分数 | 真实阈值 | Margin | 判断 |
| --- | ---: | ---: | ---: | --- |
| Fake | $$2.5022\times10^{-8}$$ | $$1.9971\times10^{-7}$$ | $$-1.7469\times10^{-7}$$ | 低于阈值 |
| Real | $$1.9755\times10^{-8}$$ | $$1.9971\times10^{-7}$$ | $$-1.7996\times10^{-7}$$ | 低于阈值 |

这对样本用于解释完整数据流，不是挑选出来展示检测成功的例子。两张图都低于冻结阈值；方法的总体能力来自 7,000 张开发测试图的排序，而不能由一对样本证明。

### 如何阅读成对图片

每一组均按照同一顺序排列：

1. 左侧：fake
2. 右侧：real

图片本身没有文字。步骤名称、计算方法和真实/fake 对比全部写在图片外。

### 颜色和纯色图是什么意思

- `magma`：越亮表示非负量越大，用于 invalid mass 和条件惊讶
- `viridis`：越亮表示 fibre 宽度或 witness 能量越大
- `coolwarm`：蓝色表示负贡献，浅色接近 0，红色表示正贡献
- 同一种空间量的 fake、real 和三个阶段共享完全相同的颜色范围
- 步骤 32–37 是全局标量，没有空间位置，所以使用 256×256 纯色图编码数值
- 步骤 38 绿色表示低于阈值，红色表示达到或超过阈值

## 🔄 总体流程

```mermaid
flowchart TB
    accTitle: Fine-Scale fibre 可视化流程
    accDescr: 输入图经过统一视图和 128 到 256 条件分解，三个顺序 phase 分别形成可行区间、条件概率、Stein witness 和局部 U 贡献，最后聚合为单图分数。

    input_image([📥 输入图像]) --> canonical_view[⚙️ 256 标准视图]
    canonical_view --> coarse_condition[🧠 128 粗条件]
    coarse_condition --> phase_split[⚙️ 分解二乘二 phase]
    phase_split --> feasible_interval[🔒 计算可行区间]
    feasible_interval --> truncated_pmf[📊 截断条件 PMF]
    truncated_pmf --> barker_flow[🔄 Barker Stein 流]
    barker_flow --> joint_witness[🔍 联合核 witness]
    joint_witness --> nystrom_whiten[⚙️ Nyström 白化]
    nystrom_whiten --> local_u[📊 局部 U 贡献]
    local_u --> fine_score[🎯 Fine-Scale 分数]
    fine_score --> decision{🔍 是否越过阈值}
    decision -->|否| normal_result([✅ 低于阈值])
    decision -->|是| anomaly_result([⚠️ 高于阈值])

    classDef input_style fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef model_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef output_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class input_image input_style
    class canonical_view,phase_split,feasible_interval,truncated_pmf,barker_flow,nystrom_whiten,local_u process_style
    class coarse_condition,joint_witness model_style
    class fine_score,decision,normal_result,anomaly_result output_style
```

## ⚙️ 模块一：图像读取与统一视图

### 步骤 00：原始文件转换为 RGB

按原始像素尺寸读取文件并转换为 RGB。Fake 是 256×256 PNG；real 是 1200×1123 JPEG。

<p align="center">
  <img src="fake/00_original_rgb.png" width="48%" alt="Fake 原始 RGB 图">
  <img src="real/00_original_rgb.png" width="48%" alt="Real 原始 RGB 图">
</p>

### 步骤 01：EXIF 方向修正

将 EXIF 中记录的旋转或翻转真正应用到像素。当前两张样本没有可见方向变化，因此步骤 00 与 01 看起来相同。

<p align="center">
  <img src="fake/01_exif_rgb.png" width="48%" alt="Fake EXIF 修正图">
  <img src="real/01_exif_rgb.png" width="48%" alt="Real EXIF 修正图">
</p>

### 步骤 02：短边 Lanczos 缩放

缩放因子为：

$$
a=\frac{256}{\min(W,H)}.
$$

Fake 的短边已经是 256，real 从 1200×1123 缩到约 274×256。这个不对称 resize 是当前协议的重要混杂，不能从可视化中隐藏。

<p align="center">
  <img src="fake/02_lanczos_resized.png" width="48%" alt="Fake Lanczos 缩放图">
  <img src="real/02_lanczos_resized.png" width="48%" alt="Real Lanczos 缩放图">
</p>

### 步骤 03：256×256 中心裁剪

从缩放图中心裁出模型实际输入。Fake 保持原图；real 去掉长边两侧少量区域。

<p align="center">
  <img src="fake/03_canonical_256.png" width="48%" alt="Fake 256 输入">
  <img src="real/03_canonical_256.png" width="48%" alt="Real 256 输入">
</p>

## 🧠 模块二：Fine-Scale 条件与二乘二 phase

### 步骤 04：SReC 256 输入层

这是恢复到 0–255 数值范围并取整后的 SReC 输入。视觉上应与步骤 03 一致；该步骤用于确认张量转换没有改变图像。

<p align="center">
  <img src="fake/04_pyramid_256.png" width="48%" alt="Fake SReC 256 层">
  <img src="real/04_pyramid_256.png" width="48%" alt="Real SReC 256 层">
</p>

### 步骤 05：128×128 粗条件

对 256 图执行一次 2×2 平均池化，得到 Fine-Scale 唯一使用的 128 粗条件。导出时用最近邻放大到 256 方便观察，所以能看到块状像素；模型内部仍使用 128×128。

<p align="center">
  <img src="fake/05_condition_128.png" width="48%" alt="Fake 128 粗条件">
  <img src="real/05_condition_128.png" width="48%" alt="Real 128 粗条件">
</p>

### 步骤 06–09：四个二乘二 phase

每个 2×2 块被拆成左上、右上、左下、右下四个 phase。SReC 顺序预测前三个，第四个由块总和守恒确定：

$$
y_3=4x-y_0-y_1-y_2.
$$

#### 步骤 06：左上 phase，阶段 0 观察值

<p align="center">
  <img src="fake/06_phase0_top_left.png" width="48%" alt="Fake 左上 phase">
  <img src="real/06_phase0_top_left.png" width="48%" alt="Real 左上 phase">
</p>

#### 步骤 07：右上 phase，阶段 1 观察值

<p align="center">
  <img src="fake/07_phase1_top_right.png" width="48%" alt="Fake 右上 phase">
  <img src="real/07_phase1_top_right.png" width="48%" alt="Real 右上 phase">
</p>

#### 步骤 08：左下 phase，阶段 2 观察值

<p align="center">
  <img src="fake/08_phase2_bottom_left.png" width="48%" alt="Fake 左下 phase">
  <img src="real/08_phase2_bottom_left.png" width="48%" alt="Real 左下 phase">
</p>

#### 步骤 09：右下 phase，由守恒式确定

<p align="center">
  <img src="fake/09_phase3_bottom_right.png" width="48%" alt="Fake 确定性右下 phase">
  <img src="real/09_phase3_bottom_right.png" width="48%" alt="Real 确定性右下 phase">
</p>

步骤 09 不产生概率分数，因为在给定粗平均和前三个 phase 后，它已没有剩余自由度。

## 🔒 模块三：阶段零的可行纤维与 Stein 见证

阶段 0 尚未观察任何高分辨率 phase。设剩余块总和为 $$R_0=4x$$，可行上下界为：

$$
L_0=\max(0,R_0-3\times255),
$$

$$
U_0=\min(255,R_0).
$$

### 步骤 10：阶段零可行下界

RGB 三通道上下界直接保存为 RGB 数值图。大面积黑色表示下界接近 0，不是导出失败。

<p align="center">
  <img src="fake/10_stage0_feasible_lower.png" width="48%" alt="Fake 阶段零可行下界">
  <img src="real/10_stage0_feasible_lower.png" width="48%" alt="Real 阶段零可行下界">
</p>

### 步骤 11：阶段零可行上界

<p align="center">
  <img src="fake/11_stage0_feasible_upper.png" width="48%" alt="Fake 阶段零可行上界">
  <img src="real/11_stage0_feasible_upper.png" width="48%" alt="Real 阶段零可行上界">
</p>

### 步骤 12：阶段零可行宽度

显示 RGB 三通道的平均 $$U_0-L_0+1$$。越亮表示当前 phase 可选择的符号越多。

<p align="center">
  <img src="fake/12_stage0_width.png" width="48%" alt="Fake 阶段零可行宽度">
  <img src="real/12_stage0_width.png" width="48%" alt="Real 阶段零可行宽度">
</p>

### 步骤 13：阶段零 fibre 外概率质量

SReC 名义 PMF 落在可行区间之外的质量为：

$$
m_{\mathrm{invalid}}=1-\sum_{v=L_0}^{U_0}p_\theta(v\mid C).
$$

越亮表示截断重新归一化对名义模型改动越强。

<p align="center">
  <img src="fake/13_stage0_invalid_mass.png" width="48%" alt="Fake 阶段零 invalid mass">
  <img src="real/13_stage0_invalid_mass.png" width="48%" alt="Real 阶段零 invalid mass">
</p>

### 步骤 14：阶段零可行条件惊讶

显示观察符号在截断 PMF 下的 RGB 平均 $$-\log\widetilde p(y)$$。这是可解释旁路图，不直接作为最终分数。

<p align="center">
  <img src="fake/14_stage0_surprisal.png" width="48%" alt="Fake 阶段零条件惊讶">
  <img src="real/14_stage0_surprisal.png" width="48%" alt="Real 阶段零条件惊讶">
</p>

### 步骤 15：阶段零白化前 witness 能量

每个位置对 64 个状态–上下文 landmarks 产生联合 Stein 行 $$\mathbf g_i$$；图中显示 RGB 平均 $$\|\mathbf g_i\|_2$$。它包含 landmark 冗余，因此还不是最终 RKHS 坐标。

<p align="center">
  <img src="fake/15_stage0_raw_witness_energy.png" width="48%" alt="Fake 阶段零原始 witness 能量">
  <img src="real/15_stage0_raw_witness_energy.png" width="48%" alt="Real 阶段零原始 witness 能量">
</p>

### 步骤 16：阶段零白化后局部 U 贡献

Nyström 白化后得到 $$\boldsymbol\psi_i=\mathbf g_i(K+\lambda I)^{-1/2}$$。位置 $$i$$ 的可加 U 贡献定义为：

$$
u_i
=
\frac{
\boldsymbol\psi_i^\top
(\sum_j\boldsymbol\psi_j-\boldsymbol\psi_i)
}{n(n-1)}.
$$

所有位置求和精确等于阶段 0 U 统计。红色表示正相干贡献，蓝色表示反向贡献。

<p align="center">
  <img src="fake/16_stage0_u_contribution.png" width="48%" alt="Fake 阶段零局部 U 贡献">
  <img src="real/16_stage0_u_contribution.png" width="48%" alt="Real 阶段零局部 U 贡献">
</p>

## 🔒 模块四：阶段一的可行纤维与 Stein 见证

阶段 1 已观察左上 phase，因此：

$$
R_1=4x-y_0,
$$

$$
L_1=\max(0,R_1-2\times255),
\qquad
U_1=\min(255,R_1).
$$

### 步骤 17–18：阶段一可行上下界

<p align="center">
  <img src="fake/17_stage1_feasible_lower.png" width="48%" alt="Fake 阶段一可行下界">
  <img src="real/17_stage1_feasible_lower.png" width="48%" alt="Real 阶段一可行下界">
</p>

<p align="center">
  <img src="fake/18_stage1_feasible_upper.png" width="48%" alt="Fake 阶段一可行上界">
  <img src="real/18_stage1_feasible_upper.png" width="48%" alt="Real 阶段一可行上界">
</p>

### 步骤 19：阶段一可行宽度

<p align="center">
  <img src="fake/19_stage1_width.png" width="48%" alt="Fake 阶段一可行宽度">
  <img src="real/19_stage1_width.png" width="48%" alt="Real 阶段一可行宽度">
</p>

### 步骤 20：阶段一 fibre 外概率质量

<p align="center">
  <img src="fake/20_stage1_invalid_mass.png" width="48%" alt="Fake 阶段一 invalid mass">
  <img src="real/20_stage1_invalid_mass.png" width="48%" alt="Real 阶段一 invalid mass">
</p>

### 步骤 21：阶段一可行条件惊讶

<p align="center">
  <img src="fake/21_stage1_surprisal.png" width="48%" alt="Fake 阶段一条件惊讶">
  <img src="real/21_stage1_surprisal.png" width="48%" alt="Real 阶段一条件惊讶">
</p>

### 步骤 22：阶段一白化前 witness 能量

<p align="center">
  <img src="fake/22_stage1_raw_witness_energy.png" width="48%" alt="Fake 阶段一原始 witness 能量">
  <img src="real/22_stage1_raw_witness_energy.png" width="48%" alt="Real 阶段一原始 witness 能量">
</p>

### 步骤 23：阶段一白化后局部 U 贡献

<p align="center">
  <img src="fake/23_stage1_u_contribution.png" width="48%" alt="Fake 阶段一局部 U 贡献">
  <img src="real/23_stage1_u_contribution.png" width="48%" alt="Real 阶段一局部 U 贡献">
</p>

## 🔒 模块五：阶段二的可行纤维与 Stein 见证

阶段 2 已观察左上和右上 phase：

$$
R_2=4x-y_0-y_1,
$$

$$
L_2=\max(0,R_2-255),
\qquad
U_2=\min(255,R_2).
$$

### 步骤 24–25：阶段二可行上下界

<p align="center">
  <img src="fake/24_stage2_feasible_lower.png" width="48%" alt="Fake 阶段二可行下界">
  <img src="real/24_stage2_feasible_lower.png" width="48%" alt="Real 阶段二可行下界">
</p>

<p align="center">
  <img src="fake/25_stage2_feasible_upper.png" width="48%" alt="Fake 阶段二可行上界">
  <img src="real/25_stage2_feasible_upper.png" width="48%" alt="Real 阶段二可行上界">
</p>

### 步骤 26：阶段二可行宽度

<p align="center">
  <img src="fake/26_stage2_width.png" width="48%" alt="Fake 阶段二可行宽度">
  <img src="real/26_stage2_width.png" width="48%" alt="Real 阶段二可行宽度">
</p>

### 步骤 27：阶段二 fibre 外概率质量

<p align="center">
  <img src="fake/27_stage2_invalid_mass.png" width="48%" alt="Fake 阶段二 invalid mass">
  <img src="real/27_stage2_invalid_mass.png" width="48%" alt="Real 阶段二 invalid mass">
</p>

### 步骤 28：阶段二可行条件惊讶

<p align="center">
  <img src="fake/28_stage2_surprisal.png" width="48%" alt="Fake 阶段二条件惊讶">
  <img src="real/28_stage2_surprisal.png" width="48%" alt="Real 阶段二条件惊讶">
</p>

### 步骤 29：阶段二白化前 witness 能量

<p align="center">
  <img src="fake/29_stage2_raw_witness_energy.png" width="48%" alt="Fake 阶段二原始 witness 能量">
  <img src="real/29_stage2_raw_witness_energy.png" width="48%" alt="Real 阶段二原始 witness 能量">
</p>

### 步骤 30：阶段二白化后局部 U 贡献

<p align="center">
  <img src="fake/30_stage2_u_contribution.png" width="48%" alt="Fake 阶段二局部 U 贡献">
  <img src="real/30_stage2_u_contribution.png" width="48%" alt="Real 阶段二局部 U 贡献">
</p>

## 📊 模块六：空间贡献对齐与全局分数

### 步骤 31：三个 phase 对齐后的局部 U 贡献

把阶段 0、1、2 的 128×128 贡献分别放回 256 网格的左上、右上、左下位置；确定性的右下位置填 0。该图能显示哪些原始像素位置对最终 U 统计作正向或反向贡献。

<p align="center">
  <img src="fake/31_aligned_u_contribution.png" width="48%" alt="Fake 对齐 U 贡献">
  <img src="real/31_aligned_u_contribution.png" width="48%" alt="Real 对齐 U 贡献">
</p>

局部颜色不能独立解释为“此像素为 fake”。最终 U 统计来自跨位置内积，图中只是一种严格可加的空间分解。

### 步骤 32–34：三个阶段 U 统计

阶段分数分别为：

| 样本 | Stage 0 | Stage 1 | Stage 2 |
| --- | ---: | ---: | ---: |
| Fake | $$1.7069\times10^{-8}$$ | $$3.3576\times10^{-9}$$ | $$4.5948\times10^{-9}$$ |
| Real | $$1.9159\times10^{-9}$$ | $$6.8945\times10^{-9}$$ | $$1.0945\times10^{-8}$$ |

<p align="center">
  <img src="fake/32_stage0_u.png" width="48%" alt="Fake stage 0 U 标量">
  <img src="real/32_stage0_u.png" width="48%" alt="Real stage 0 U 标量">
</p>

<p align="center">
  <img src="fake/33_stage1_u.png" width="48%" alt="Fake stage 1 U 标量">
  <img src="real/33_stage1_u.png" width="48%" alt="Real stage 1 U 标量">
</p>

<p align="center">
  <img src="fake/34_stage2_u.png" width="48%" alt="Fake stage 2 U 标量">
  <img src="real/34_stage2_u.png" width="48%" alt="Real stage 2 U 标量">
</p>

### 步骤 35：Fine-Scale 总分

$$
T_{\mathrm{FSFCS}}
=
U_{2,0}+U_{2,1}+U_{2,2}.
$$

当前 fake 分数略高于 real，但两者都远低于阈值。

<p align="center">
  <img src="fake/35_fine_scale_score.png" width="48%" alt="Fake Fine-Scale 分数">
  <img src="real/35_fine_scale_score.png" width="48%" alt="Real Fine-Scale 分数">
</p>

### 步骤 36：纯真实冻结阈值

两个分支显示同一个阈值，因为它是方法的全局参数，不随测试图变化：

$$
\tau_{\mathrm{fine}}
=
1.9971436267\times10^{-7}.
$$

<p align="center">
  <img src="fake/36_fine_scale_threshold.png" width="48%" alt="Fake 显示 Fine-Scale 阈值">
  <img src="real/36_fine_scale_threshold.png" width="48%" alt="Real 显示 Fine-Scale 阈值">
</p>

### 步骤 37：阈值 margin

$$
M(x)=T_{\mathrm{FSFCS}}(x)-\tau_{\mathrm{fine}}.
$$

两张图 margin 均为负，所以纯色都偏向负侧。

<p align="center">
  <img src="fake/37_threshold_margin.png" width="48%" alt="Fake 阈值 margin">
  <img src="real/37_threshold_margin.png" width="48%" alt="Real 阈值 margin">
</p>

### 步骤 38：最终判断

绿色表示低于阈值，红色表示达到或超过阈值。当前两张样本均为绿色。

<p align="center">
  <img src="fake/38_decision.png" width="48%" alt="Fake 最终绿色判断图">
  <img src="real/38_decision.png" width="48%" alt="Real 最终绿色判断图">
</p>

这说明冻结阈值会漏掉当前 fake，和全量开发结果只有 19.06% fake TPR 的事实一致。

## 🔍 不能直接画成普通图像的步骤

以下步骤已经发生并进入最终分数，但不是普通二维 RGB 变换：

1. 每个 stage/channel 枚举 0–255 的完整条件 PMF
2. 在可行区间外设置精确零概率并重新归一化
3. 构造最近邻 Barker 左右跳转率
4. 对 64 个 landmark 状态计算 Stein 生成元
5. 用完整 PMF 的平方根计算 Hellinger 上下文核
6. 状态核与上下文核相乘形成联合 witness
7. 乘以真实 Gram 矩阵逆平方根完成 Nyström 白化
8. 去除 $$i=j$$ 自能量项形成 U 统计

文档用步骤 13/20/27 显示 fibre 截断强度，用步骤 15/22/29 显示白化前 witness 能量，用步骤 16/23/30 显示白化后的最终局部 U 贡献。landmarks、Gram 矩阵和阈值是由真实训练集得到的全局对象，不应为 fake 和 real 各画一套不同版本。

## ⚠️ 如何正确解释这组可视化

### 能从图中看出的内容

- 128 粗条件如何保留主体结构并丢弃部分细节
- 2×2 四个 phase 如何把最细像素重新排列为三个条件预测和一个确定性位置
- 可行区间如何随粗像素和已观察 phase 改变
- 条件惊讶与 Stein witness 为什么集中在纹理和边缘区域
- 正负局部贡献如何在空间中抵消或相干累积
- 全局标量为何最终变成纯色图

### 不能从一对图中推出的结论

- 不能因为某处更亮就断言它是生成痕迹
- 不能因为 fake 总分略高就证明检测有效
- 不能因为两张图都低于阈值就否定 AUROC 排序能力
- 不能忽略 fake 为 PNG、real 为 JPEG 的格式差异
- 不能忽略 real 发生 Lanczos 缩小而 fake 没有发生几何缩放

### 与全量结果的关系

全量开发结果使用 7 个生成器、每个 500 real + 500 fake：

- pooled AUROC：0.8217
- macro AUROC：0.8227
- AP：0.8015
- Fine-Scale 专属阈值 bACC：0.5843
- test real FPR：2.20%
- fake TPR：19.06%

因此，这组图的角色是解释**分数如何产生**，全量结果才用于评估**分数是否通常把 fake 排在 real 之前**。

### 文件与复现入口

- [Fine-Scale 完整方法教程](../docs/METHOD_TUTORIAL.md)
- `metadata.json`：两个样本的原始路径、共享色界、阶段分数、最终阈值和审计数值
- `STEPS.md`：78 张 PNG 的逐文件索引
- `fake/`：39 张 fake 单图无字输出
- `real/`：39 张 real 单图无字输出
- `../docs/METHOD_TUTORIAL.md`：完整方法原理、公式、协议与最终开发结果
- `../results/genimage_tiny_development.json`：Fine-Scale 最终开发指标
- `metadata.json`：这对样例的阶段统计、阈值和共享色界

---

_最后更新：2026-08-28 · 可视化协议：`fine-scale-feasible-fibre-complete-visualization-v1`_
