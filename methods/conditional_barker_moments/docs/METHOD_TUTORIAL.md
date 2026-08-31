# 从零理解一阶与二阶 Conditional Barker Moments

_面向第一次接触本项目的读者：从研究动机、条件概率、Barker 算子到两个独立图像级分数的完整教学文档。_

---

## 📍 如何阅读这份文档

这份文档不假设读者提前理解 SReC、Stein 方法、Barker 动力学或
U-statistic。建议按照下面的顺序阅读：

1. 先读“项目究竟在解决什么问题”，建立研究目标
2. 再读“完整数据流”，知道一张图片经过哪些模块
3. 重点理解共享底座：条件 PMF、witness 与 Barker response
4. 分别学习一阶和二阶分数，不要把两者混成同一个概念
5. 最后阅读实验结果、负结果和当前局限

本目录暂时不提供一阶与二阶融合分数。代码会在一次前向过程中计算两个值，
但返回时仍然分开：

```text
first_order
second_order
```

这样做不是因为融合在工程上做不到，而是因为我们尚未找到一种同时满足下列条件
的融合方法：

- 不读取 fake 选择权重
- 不损伤一阶在 GenImage 上的排序
- 不损伤二阶在 Chameleon 上的排序
- 仍然具有简单、明确的数学含义

## 🎯 项目究竟在解决什么问题

### 任务定义

输入一张图像 (x)，判断它更像真实自然图像，还是更像由未知生成器产生的图像。

训练阶段只能使用真实图像：

$$
\mathcal D_{\mathrm{fit}}
=
\{x_i:x_i\sim P_{\mathrm{real}}\}.
$$

不允许使用：

- fake 图像训练分类边界
- fake 标签选择特征
- fake AUROC 调整阈值
- 某一个已知生成器的伪影作为监督信号

因此这不是普通的二分类问题，而是一个 real-only 条件模型检验问题：

$$
H_0:
x\text{ 遵守真实图像条件规律},
$$

$$
H_1:
x\text{ 至少违反一个真实图像条件规律}.
$$

### 为什么只看 NLL 不够

假设模型为某个像素给出条件概率 (p(y\mid c))，其中 (c) 是周围和低分辨率
上下文。最直接的异常量是：

$$
-\log p(y\mid c).
$$

它表示观察到 (y) 时模型有多惊讶。

问题是，生成图并不一定总比真实图更惊讶。它可能：

- 包含模型没有见过的局部结构，导致 NLL 增大
- 过于平滑或规则，导致 NLL 反而减小
- 在不同区域产生方向相反的偏差，最终相互抵消
- 在平均值上接近真实图，但在波动强度上不正常

相关取证工作也表明，稳定信号往往来自大量像素中反复出现的微观结构，而不是单个
像素的异常幅度。[^4] 因此，我们需要的不是一个预先规定方向的 NLL，而是一组在真实条件模型成立时
必须满足的零均值恒等式。

### 本项目的核心思想

我们的核心路线是：

$$
\boxed{
\text{学习真实条件 PMF}
\rightarrow
\text{构造精确零均值 Barker innovation}
\rightarrow
\text{分别检验一阶和二阶条件矩}
}
$$

一阶回答：

> 观察到的 Barker innovation 是否具有稳定的非零平均方向？

二阶回答：

> 观察到的 Barker innovation 能量，是否偏离该条件 PMF 自己预期的能量？

两者使用同一模型、同一 PMF、同一 witness 和同一白化坐标，只改变最后检验的
统计阶数。

## 🔄 完整数据流

```mermaid
flowchart TB
    accTitle: Conditional Barker moments complete data flow
    accDescr: The input image is converted into SReC conditional probability maps, passed through a real-trained Barker witness frame, and evaluated by separate first- and second-order moment tests.

    input_image["🖼️ 输入图像"]
    exif_rgb["🔄 EXIF 修正与 RGB 解码"]
    common_view["⚙️ Lanczos 缩放与中心裁剪"]
    srec_pyramid["🧠 SReC 128→256 条件预测"]
    phase_groups["🧩 三阶段 × 三通道"]
    feasible_pmf["🔒 可行区间 PMF"]
    pmf_encoder["📐 PMF 上下文编码"]
    witness_frame["🧠 16 维条件 witness"]
    barker_flow["🔄 Barker h=1,4 response"]
    group_whitening["⚖️ 九组真实白化"]
    guarded_positions["🧱 Guarded checkerboard 位置"]
    first_moment["1️⃣ 向量均值 U-statistic"]
    conditional_energy["2️⃣ 条件能量残差"]
    second_moment["📊 标量均值 U-statistic"]
    first_score["📤 一阶分数 T1"]
    second_score["📤 二阶分数 T2"]

    input_image --> exif_rgb --> common_view --> srec_pyramid
    srec_pyramid --> phase_groups --> feasible_pmf --> pmf_encoder
    pmf_encoder --> witness_frame --> barker_flow --> group_whitening
    group_whitening --> guarded_positions
    guarded_positions --> first_moment --> first_score
    guarded_positions --> conditional_energy --> second_moment --> second_score

    classDef input_style fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef model_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef output_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class input_image input_style
    class srec_pyramid,pmf_encoder,witness_frame model_style
    class exif_rgb,common_view,phase_groups,feasible_pmf,barker_flow,group_whitening,guarded_positions,first_moment,conditional_energy,second_moment process_style
    class first_score,second_score output_style
```

从图中可以看到，一阶和二阶在绝大多数步骤上完全相同。真正分叉只发生在
`group_whitening` 之后：

- 一阶直接聚合 32 维 Barker response
- 二阶先把 32 维 response 变成一个条件中心化能量残差，再聚合

## 🧱 模块一：图像读取与共同 256 视图

### EXIF 方向修正

部分 JPEG 文件的像素矩阵没有物理旋转，而是在 EXIF 元数据中记录“显示时应该
旋转多少度”。代码首先调用 `ImageOps.exif_transpose`，把元数据方向真正应用到
像素，再转换为 RGB。

这一步不会创造检测信号。它只确保程序读取到的方向和人眼正常打开图片时看到的
方向一致。

对应代码：

```text
methods/fine_scale_fibre_stein/preprocessing.py
  open_rgb(...)
```

### Lanczos 缩放与中心裁剪

当前冻结 pilot 使用下面的统一视图：

1. 把短边用 Lanczos 重采样到 256
2. 保持长宽比缩放长边
3. 从缩放后的图像中心裁出 (256\times256)
4. 将 8-bit RGB 转换到 ([0,1])

对应代码：

```text
methods/fine_scale_fibre_stein/preprocessing.py
  evaluation_tensor(...)
```

这个步骤的作用是满足当前 SReC 推理和固定空间协议，而不是声称 resize 不会留下
痕迹。当前实验对 real 和 fake 执行相同的当前算子，但源数据在进入本项目之前可能
经历不同处理，因此本 pilot 不能证明 resize-invariant forensics。

这是当前方法需要明确保留的限制，而不是应该隐藏的细节。

## 🧠 模块二：SReC 真实条件概率模型

### SReC 在做什么

SReC 原本是一个无损图像压缩模型：用低分辨率图像和已经解码的像素，预测尚未
解码像素的条件分布。最小化 NLL 等价于缩短真实数据的预期编码长度，因此它天然
学习真实图像中的局部条件规律。[^1]

本项目不把 SReC 的总码长直接作为 fake 分数，而是把它提供的完整条件 PMF 当成
真实条件模型。

对位置 (i)，SReC 提供：

$$
p_i(y)
=
P(Y_i=y\mid C_i),
\qquad
y\in\{0,\ldots,255\}.
$$

这里 (C_i) 包含：

- 128 分辨率低频条件
- 当前 256 层中已经解码的 phase
- 已经解码的颜色通道
- 模型内部的局部上下文

### 为什么只取 128→256 最细尺度

项目早期检查过多个尺度。最细的 128→256 条件层最接近最终像素形成过程，并且在
拓广实验中比混合多个尺度更稳定。保留一个尺度还能避免不同尺度间重复计数。

这里的“最细尺度”不是对原图做一个额外高通滤波，而是 SReC 生成金字塔中最后
一次从 128 到 256 的概率预测。

### 三个顺序阶段

SReC 通过 (2\times2) phase 分解逐步恢复 256 图像。第四个 phase 由块和约束
决定，前三个 phase 需要概率预测，因此产生三个顺序条件阶段：

$$
s\in\{0,1,2\}.
$$

每个阶段又分别预测 RGB 三个通道：

$$
c\in\{R,G,B\}.
$$

所以共有：

$$
3\text{ stages}
\times
3\text{ channels}
=
9\text{ conditional groups}.
$$

后续所有白化和统计聚合都保留这九组结构，不把不同阶段和不同通道直接混成一组。

## 🔒 模块三：可行 fibre 与完整条件 PMF

### 为什么不是所有 0–255 都可行

在 SReC 的 phase 重建中，当前目标像素受低分辨率块和已经恢复像素约束。给定当前
条件后，目标像素只能落在一个闭区间：

$$
\mathcal F_i
=
\{L_i,L_i+1,\ldots,U_i\}.
$$

区间外状态在当前重建条件下物理上不可能。如果继续保留它们的名义概率，会让
Barker 链跳到不可达状态，也会破坏精确 stationarity。

### 截断与重新归一化

代码将区间外概率设为 0，并对区间内概率重新归一化：

$$
\widetilde p_i(y)
=
\frac{
p_i(y)\mathbf 1[y\in\mathcal F_i]
}{
\sum_{u\in\mathcal F_i}p_i(u)
}.
$$

因此：

$$
\sum_{y=0}^{255}\widetilde p_i(y)=1.
$$

本文后续的 (p_i) 都指这个可行 fibre 内重新归一化后的 PMF。

对应代码：

```text
methods/fine_scale_fibre_stein/stein.py
  channel_log_probabilities(...)
  truncate_log_probability(...)
```

## 🧩 模块四：条件 witness frame

### witness 是什么

witness 可以理解为在 0–255 状态空间上提出的一组问题：

> 如果真实像素真的服从当前 PMF，那么对这些状态函数应用 Barker 算子后，平均值
> 是否应该为 0？

单个固定函数只能看到一种偏离。我们使用一个由真实图像训练的 16 维 witness
frame：

$$
f_i(y)
\in
\mathbb R^{16}.
$$

它的系数依赖当前完整 PMF、stage 和 channel，但绝不读取当前真实观测 (y_i)。
这个约束非常重要：如果 witness 在看见答案后再选择函数，它可以对真实图和 fake
都制造任意大的伪异常。

### 14 维解析状态基

每个状态 (y) 先转换到可行区间相对坐标：

$$
r_i(y)
=
2\frac{y-L_i}{U_i-L_i}-1.
$$

然后构造 14 个解析基函数：

- (r,r^2,r^3)
- \(\sqrt{p(y)}\)
- 相对 log probability
- PMF midpoint-CDF 坐标
- 四个频率的正弦和余弦，共 8 维

每个基函数都在当前 PMF 下减去条件均值并除以条件标准差。因而基函数是
PMF-aware 的，而不是在所有上下文中复用同一组原始多项式。

对应代码：

```text
methods/minimax_neural_barker_frame/frame.py
  analytic_state_basis(...)
```

### PMF 编码器

完整 PMF 被组织成三个输入通道：

$$
\sqrt p,
\qquad
\operatorname{relative\_log}(p),
\qquad
\mathbf 1[p>0].
$$

它们经过：

1. 一维自适应池化到 16 个区间
2. 线性层与 GELU
3. 48 维上下文表示
4. stage embedding
5. channel embedding
6. 小型 MLP 生成 witness 系数

网络最终输出：

$$
16\times14
$$

个系数，用于把 14 维解析状态基组合成 16 个 witness。

### 为什么它仍然是 real-only

这个网络的目标不是学习 real/fake 分类，而是仅在真实 PMF 上寻找一组：

- 条件中心稳定
- 对真实条件切向变化有覆盖能力
- 跨 COCO、DIV2K、Flickr2K、ImageNet 尽量不退化

的 witness frame。

训练和 audit 都不读取 fake。fake 只在 artifact、白化矩阵和阈值冻结之后用于
评价。

## 🔄 模块五：Barker 生成元与精确零均值 response

### 最近邻 Barker 跳转率

对两个相邻可行状态 (y) 和 (y+1)，向右跳转率定义为：

$$
q_i(y,y+1)
=
\frac{p_i(y+1)}{p_i(y)+p_i(y+1)}.
$$

向左跳转率定义为：

$$
q_i(y,y-1)
=
\frac{p_i(y-1)}{p_i(y)+p_i(y-1)}.
$$

如果任一端位于可行 fibre 外，跳转率为 0。这个定义满足详细平衡，因此 (p_i)
是该离散链的平稳分布。[^2]

### 生成元作用

对状态函数 (f_i)，Barker 生成元为：

$$
(\mathcal L_{p_i}f_i)(y)
=
q_i(y,y-1)
\left[f_i(y-1)-f_i(y)\right]
+
q_i(y,y+1)
\left[f_i(y+1)-f_i(y)\right].
$$

记：

$$
g_i(y)
=
(\mathcal L_{p_i}f_i)(y).
$$

因为 (p_i) 是平稳分布，所以：

$$
\sum_y p_i(y)g_i(y)=0.
$$

也就是：

$$
\mathbb E_{Y\sim p_i}[g_i(Y)]=0.
$$

这是方法最重要的数学锚点。它不是从数据中近似学出来的标签规律，而是由当前 PMF
与 Barker 动力学直接保证的恒等式。

### 两个 semigroup horizon

单步 Barker response 只描述非常局部的相邻状态运动。代码还迭代一个稳定的
离散 semigroup 更新，并保留：

$$
h\in\{1,4\}.
$$

16 维 witness 在两个 horizon 下产生：

$$
16\times2=32
$$

维 response。

短 horizon 更敏感于局部状态斜率，长 horizon 能看到稍宽范围内的条件几何。两个
horizon 是同一个 Barker 动力学的不同时间尺度，不是两个独立 detector。

## ⚖️ 模块六：九组真实协方差白化

### 为什么必须白化

32 个 response 坐标的自然尺度不同，并且彼此相关。如果直接求平方和，高方差坐标
会因为数值大而主导最终分数，而不是因为它更有检测价值。

对 group (c)，使用真实 PMF 估计条件 response 协方差：

$$
\Sigma_c
=
\mathbb E_{\mathrm{real}}
\left[
\mathbb E_{Y\sim p_i}
\left[
g_i(Y)g_i(Y)^\top
\right]
\right].
$$

四个真实来源先分别估计，再等权平均，防止样本数更多的来源支配协方差。

加入相对 ridge 后计算逆平方根：

$$
W_c
=
\left(
\Sigma_c+\lambda_c I
\right)^{-1/2}.
$$

标准化 response 为：

$$
z_i(y)
=
W_cg_i(y).
$$

白化矩阵只使用真实图和完整 PMF，不读取测试图标签。

## 🧱 模块七：guarded checkerboard 位置协议

### 宏块与 guard

每个 (128\times128) 条件 PMF 图被划分成：

$$
8\times8
$$

个 (16\times16) 宏块。

每个宏块四周去掉宽度为 2 的 guard，只保留中心：

$$
12\times12
$$

区域。

guard 的目的不是改变频率，而是减少紧邻宏块边界的位置依赖，使聚合单位之间更
稳定。它是在真实图 gate 之前固定的空间几何。

### 两个 checkerboard fold

64 个宏块按行列编号奇偶分成两个棋盘 fold，每个 fold 32 个宏块。于是每个 group、
每个 fold 有：

$$
32\times12\times12
=
4608
$$

个被评分位置。

九个 group、两个 fold 总共处理：

$$
9\times2\times4608
=
82944
$$

个条件观测。

一阶分别在两个 fold 内计算 U-statistic 后取平均。二阶使用两个 fold 的并集，但仍
排除所有 guard 位置。

## 1️⃣ 模块八：一阶 Barker 均值违约

### 位置级观测

在真实观察值 (y_i) 处读取白化 response：

$$
z_i
=
z_i(y_i)
=
W_cg_i(y_i)
\in
\mathbb R^{32}.
$$

如果真实观察确实来自 (p_i)，那么：

$$
\mathbb E[z_i\mid p_i]=0.
$$

### 为什么不能直接使用平方均值

朴素平方均值为：

$$
\left\|
\frac1n\sum_i z_i
\right\|_2^2.
$$

即使所有 (z_i) 都独立零均值，有限样本下它仍然包含每个位置自身能量：

$$
\sum_i\|z_i\|_2^2.
$$

这个对角项会把“单个位置方差大”误当成“跨位置存在一致偏移”。

### 去对角 U-statistic

一阶分数使用：

$$
T_1
=
\frac{1}{n(n-1)}
\sum_{i\ne j}z_i^\top z_j.
$$

利用代数恒等式可写为：

$$
T_1
=
\frac{
\left\|\sum_i z_i\right\|_2^2
-
\sum_i\|z_i\|_2^2
}{n(n-1)}.
$$

U-statistic 的对角去偏思想来自经典无偏统计量构造。[^3]

在总体上：

$$
\mathbb E[T_1]
=
\left\|
\mathbb E[z_i]
\right\|_2^2
\ge0.
$$

所以总体备择是上尾。有限样本估计可以为负，这是正常的，不应该截断到 0。

### 图像级聚合

每个 group、每个 fold 得到一个一阶 U-statistic。实现先对九个 group 求和，再对
两个 fold 取平均：

$$
T_{1,\mathrm{image}}
=
\frac12
\sum_{f=0}^{1}
\sum_{c=1}^{9}
T_{1,c,f}.
$$

### 一阶分数在检测什么

它检测的是：

> 生成图中的条件像素是否沿某些 witness 坐标产生跨大量位置一致的 Barker 偏移？

它对 BigGAN、GLIDE、ADM 和 Midjourney 等 GenImage 生成器表现较好。

### 一阶分数的局限

如果不同上下文产生相反方向：

$$
\mathbb E[z_i\mid C_i=c_1]>0,
$$

$$
\mathbb E[z_i\mid C_i=c_2]<0,
$$

全局平均可能接近 0。更重要的是，生成图可能保持一阶均值，却改变 response 的
条件波动强度。这正是二阶分支要解决的问题。

## 2️⃣ 模块九：二阶条件 dispersion 违约

### 从向量 response 到状态能量

对任意候选状态 (y)，定义白化 Barker 能量：

$$
a_i(y)
=
\|z_i(y)\|_2^2
=
\|W_cg_i(y)\|_2^2.
$$

仅仅使用观察到的 (a_i(y_i)) 仍然不公平，因为不同 PMF 的正常能量尺度不同：

- 尖锐 PMF 与平坦 PMF 的 Barker response 方差不同
- 窄 fibre 与宽 fibre 的可运动状态数不同
- 不同 stage 和 channel 的能量范围不同

因此不能用一个全局常数减去所有位置。

### 逐 PMF 精确条件中心化

对于当前 PMF，枚举 0–255 所有可行状态，精确计算期望能量：

$$
\mu_{a,i}
=
\mathbb E_{Y\sim p_i}[a_i(Y)]
=
\sum_y p_i(y)a_i(y).
$$

定义二阶条件 residual：

$$
d_i(y)
=
a_i(y)-\mu_{a,i}.
$$

于是自动有：

$$
\mathbb E_{Y\sim p_i}[d_i(Y)]
=
\sum_y p_i(y)
\left[a_i(y)-\mu_{a,i}\right]
=
0.
$$

这不是使用真实训练集估计的近似均值，而是对每一个条件 PMF 都成立的代数恒等式。

### 观察值与全局 U-statistic

在实际状态 (y_i) 处读取：

$$
d_i
=
d_i(y_i).
$$

对每个 group，把两个 checkerboard fold 的所有 guarded 位置合并，计算标量
U-statistic：

$$
T_{2,c}
=
\frac{
\left(\sum_i d_i\right)^2
-
\sum_i d_i^2
}{n(n-1)}.
$$

最终九组等权平均：

$$
T_{2,\mathrm{image}}
=
\frac19
\sum_{c=1}^{9}T_{2,c}.
$$

### 二阶分数在检测什么

二阶分数不问 32 维 response 朝哪个方向偏，而是问：

> 实际发生的 Barker innovation 强度，是否与当前真实条件 PMF 预期的强度一致？

因此它可以检测：

- 条件上过度波动
- 条件上过度规则
- 一阶方向相互抵消但波动规模异常
- 生成机制改变 response 分布宽度而不改变均值

总体分数仍然是平方矩，因此备择同样是上尾。

### 为什么不使用局部块二阶分数

我们曾经先在每个宏块内计算二阶 U-statistic，再对宏块平均。结果是：

- GenImage AUROC 0.7709
- Chameleon AUROC 0.6644

而打乱空间位置后：

- GenImage AUROC 0.7993
- Chameleon AUROC 0.8680

全局二阶为：

- GenImage AUROC 0.7942
- Chameleon AUROC 0.8684

空间打乱和全局结果几乎一致，说明真正有效的是条件 dispersion 总体偏移，而不是
局部空间排列。局部块会放大内容与纹理异质性，因此被明确淘汰。

## 🧪 模块十：real-only 训练、冻结与阈值

### 真实来源

当前 aligned witness frame 使用四个真实来源：

- COCO train
- DIV2K train HR
- Flickr2K HR
- ImageNet

network-fit 共 2048 张，即每个来源 512 张。SReC 基座自身来自真实图像压缩预训练。

### 严格角色分离

不同真实角色不能共享路径：

- network-fit：训练 witness frame
- covariance-fit：拟合九组 response 白化矩阵
- calibration：冻结图像级阈值
- heldout：检查真实误报率

在 real-only gate 通过之前：

$$
\texttt{fake\_rows\_read\_before\_freeze}=0.
$$

### 最坏来源 conformal 阈值

对每个真实来源 (s)，将 calibration 分数排序：

$$
T_{s,(1)}\le\cdots\le T_{s,(m_s)}.
$$

给定真实风险水平 (alpha)，取：

$$
k_s
=
\left\lceil
(m_s+1)(1-\alpha)
\right\rceil.
$$

每源阈值为：

$$
\tau_s
=
T_{s,(k_s)}.
$$

最终阈值取最保守来源：

$$
\tau
=
\max_s\tau_s.
$$

判断规则使用严格大于：

$$
\text{reject real null}
\iff
T(x)>\tau.
$$

### 两个阶必须分别校准

一阶和二阶数值尺度不同，不能共用一个阈值。

一阶 pilot：

- calibration：96 张，24/真实来源
- heldout：64 张，16/真实来源
- (alpha=0.1)
- 阈值：`1.3865924711792077`

二阶 pilot：

- calibration：48 张，12/真实来源
- heldout：32 张，8/真实来源
- (alpha=0.1)
- 阈值：`170.66181712731645`

二阶阈值明显更保守，主要由 Flickr2K 的真实尾部决定。它说明二阶排序信号很强，
但跨真实来源的固定阈值仍未完全解决。

## 📈 实验协议与结果

### 测试数据

GenImage-Tiny pilot：

- shared real：50 张
- fake：350 张
- 七个生成器各 50 张
- 生成器：ADM、BigGAN、GLIDE、Midjourney、SD-v1.5、VQDM、Wukong

Chameleon pilot：

- real：50 张
- fake：50 张

两个目标集都在研究过程中反复使用，因此属于探索集，不是 untouched confirmation。

### 一阶结果

GenImage：

- AUROC：0.8913
- AP：0.9816
- real-only 阈值下 FPR：2.0%
- real-only 阈值下 TPR：27.14%
- balanced accuracy：62.57%

每生成器 AUROC：

- ADM：0.9140
- BigGAN：1.0000
- GLIDE：0.9904
- Midjourney：0.9148
- SD-v1.5：0.7596
- VQDM：0.8980
- Wukong：0.7416

Chameleon：

- AUROC：0.6868
- AP：0.7185
- real-only 阈值下 FPR：0%
- real-only 阈值下 TPR：0%

### 二阶结果

GenImage：

- AUROC：0.7942
- AP：0.9622
- real-only 阈值下 FPR：4.0%
- real-only 阈值下 TPR：23.43%
- balanced accuracy：59.71%

每生成器 AUROC：

- ADM：0.7208
- BigGAN：0.9992
- GLIDE：0.9584
- Midjourney：0.8672
- SD-v1.5：0.6372
- VQDM：0.7724
- Wukong：0.6044

Chameleon：

- AUROC：0.8684
- AP：0.8546
- real-only 阈值下 FPR：0%
- real-only 阈值下 TPR：2%

Chameleon 上二阶比一阶提高：

$$
0.8684-0.6868
=
0.1816.
$$

同路径 bootstrap 的 95% 区间约为：

$$
[0.0992,0.2680].
$$

### 应该如何解释结果

不能简单说“二阶比一阶好”。正确结论是：

$$
\boxed{
\text{不同未知生成器激活的条件违约统计阶数不同}
}
$$

GenImage 中多数生成器具有明显的一阶均值违约，所以一阶更强。Chameleon 中一阶
更接近真实图，但二阶条件 dispersion 仍明显异常，所以二阶更强。

## 🚫 为什么暂时不融合

### 位置级联合白化

我们把一阶 32 维 response 与一个二阶能量 residual 拼成 33 维联合向量，在真实图
上拟合完整协方差并统一白化。

结果：

- GenImage：0.8775
- Chameleon：0.7064

问题是不同备择往往只激活少数统计阶。统一平方范数会把强稀疏阶与许多无效坐标
一起平均，产生维度稀释。

### 两阶 min-p / max evidence

我们还把两个阶转换成真实 ECDF evidence 后取最大值。

修正为理论一致的上尾版本后：

- GenImage：0.8400
- Chameleon：0.8544

它能接近 Chameleon 二阶分支，却明显损伤 GenImage 一阶分支。原因是无效阶会给
真实图和 hard fake 引入额外极端值，产生自适应检验代价。

### 当前决定

因此当前 release：

- 返回一阶分数
- 返回二阶分数
- 不返回默认融合分数
- 不声称存在一个已解决的通用阶选择器

这是为了保持叙事和实现一致，而不是把负结果隐藏起来。

## 💻 代码如何对应每个数学模块

### 新整理目录

```text
methods/conditional_barker_moments/
  extraction.py
  moments.py
  operator.py
  configs/pilot50.json
  results/pilot50.json
  tests/test_moments.py
```

`extraction.py`：

- 提取三个 phase、三个通道的完整 PMF
- 应用可行 fibre 截断后的结果
- 构造 (16\times16)、guard 2 的 checkerboard 位置

`moments.py`：

- `debiased_vector_mean_square`：一阶 U-statistic
- `conditional_energy_residual_states`：逐 PMF 二阶条件中心化
- `debiased_scalar_mean_square`：二阶 U-statistic

`operator.py`：

- 在一次 SReC PMF 提取中计算两个分数
- 保持两个分数独立返回
- 记录 stationarity、centering、normalization 误差

### 共享底座

```text
methods/minimax_neural_barker_frame/frame.py
```

负责：

- 14 维解析状态基
- PMF encoder
- 16 维 witness frame
- Barker semigroup horizon 1 和 4
- 32 维 response

```text
methods/minimax_neural_barker_frame/artifact.py
```

负责：

- 验证 artifact 格式
- 验证嵌入的 real-only gate
- 验证 protocol digest
- 拒绝任何 `fit_fake_count != 0` 的 artifact

```text
methods/fine_scale_fibre_stein/
```

负责：

- SReC 加载
- 128→256 条件块
- 完整 256 状态 PMF
- 可行 fibre 截断

## ✅ 数值正确性检查

每次实现都需要检查以下不变量。

PMF 归一化：

$$
\max_i
\left|
\sum_y p_i(y)-1
\right|
\approx10^{-15}.
$$

Barker stationarity：

$$
\max_i
\left\|
\sum_y p_i(y)g_i(y)
\right\|_\infty
\approx10^{-16}.
$$

二阶条件中心化：

$$
\max_i
\left|
\sum_y p_i(y)d_i(y)
\right|
\lesssim10^{-4}.
$$

最后一个误差稍大是因为 response 和 whitening 的实际推理使用 FP32，但仍远小于
实际图像级分数尺度。

运行测试：

```powershell
conda run -n EIT python -m pytest `
  methods\conditional_barker_moments\tests -q
```

## ⚠️ 当前局限与不能过度声称的内容

### 不是任意未知生成器的万能保证

real-only OOD 检测不可能在完全不约束备择的情况下保证识别所有未知分布。本方法的
备择假设是：生成机制会违反由真实 SReC 条件模型与 Barker witness 定义的一阶或
二阶矩约束。

如果某个生成器同时复现这些条件矩，它可能无法被本方法检测。

### 当前输入包含 Lanczos resize

共同 resize 能保证当前算子输入一致，但 resize 自身也会改变像素关系。当前结果
不能证明信号完全来自生成过程，更不能证明对任意处理链稳定。

后续需要 native、matched-resize、matched-codec 的独立确认协议。

### 格式和数据来源尚未完全匹配

当前 GenImage pilot 中 real 和 fake 的 JPEG/PNG 组成不完全一致。项目没有使用文件
扩展名作为特征，但像素域统计仍可能受到历史编码链影响。

### Chameleon 已经用于开发

Chameleon 帮助我们发现二阶信号，因而不能再作为最终 untouched test。最终论文
需要新的冻结确认集。

### 阈值仍然比 AUROC 弱

两个阶都有有用排序，但 real-only 最坏来源阈值较保守。尤其二阶在 Chameleon 上
AUROC 为 0.8684，固定阈值 TPR 仍只有 2%。

因此当前更适合声称：

> 发现了可迁移的条件矩排序信号。

不适合声称：

> 已经获得稳定部署的统一阈值检测器。

## 🎤 如何在答辩中讲这个项目

### 90 秒版本

可以按照下面的逻辑讲：

> 我研究的是仅使用真实图像训练的 AI 图像检测。最开始我们发现，直接使用重建误差
> 或 NLL 会预设 fake 一定更难预测，但实际生成图也可能更平滑、更容易预测。因此我
> 用真实图像压缩模型 SReC 学习局部条件 PMF，再通过保持该 PMF 平稳的 Barker 算子
> 构造严格零条件均值的 innovation。第一阶检验 innovation 的平均方向，在 GenImage
> 上达到 0.891 AUROC。进一步分析困难的 Chameleon 后，我发现它的一阶均值接近真实
> 图，但 innovation 的条件能量仍明显异常。因此又构造了逐 PMF 精确中心化的二阶
> dispersion residual，在 Chameleon 上达到 0.868 AUROC，比一阶提高 0.182。这个结果
> 表明未知生成器对真实条件规律的违反具有统计阶数异质性。目前我们没有为了刷分强行
> 融合，而是分别报告两个具有严格数学含义的条件矩。

### 老师可能追问：为什么不是 NLL

回答重点：

- NLL 只对应固定的惊讶方向
- fake 可能更难，也可能更容易预测
- Barker 条件矩在模型成立时有精确零均值
- 一阶和二阶分别检测均值与 dispersion，不预设生成器具体类型

### 老师可能追问：为什么二阶不是普通方差

回答重点：

- 不同 PMF 的正常 response 能量不同
- 我们不是减一个全局真实均值
- 我们对每个位置的完整 PMF 枚举全部可行状态
- 条件期望能量是逐 PMF 精确计算的
- 因而二阶 residual 在每个条件下都严格中心化

### 老师可能追问：为什么不融合

回答重点：

- 位置级联合白化会稀释只出现在单个统计阶的信号
- min-p/max 会引入适应性与多重比较代价
- 实验确实显示朴素融合损伤了最强单阶结果
- 所以当前选择保留科学结论，不用工程权重掩盖问题

## 🔗 References

[^1]: Cao, S., Wu, C.-Y., and Krähenbühl, P. (2020). "Lossless Image Compression through Super-Resolution." *International Conference on Learning Representations*. https://arxiv.org/abs/2004.02872

[^2]: Barker, A. A. (1965). "Monte Carlo Calculations of the Radial Distribution Functions for a Proton-Electron Plasma." *Australian Journal of Physics*. https://doi.org/10.1071/PH650119

[^3]: Hoeffding, W. (1948). "A Class of Statistics with Asymptotically Normal Distribution." *The Annals of Mathematical Statistics*. https://doi.org/10.1214/aoms/1177730196

[^4]: Nguyen, T. D., Azizpour, A., and Stamm, M. C. (2025). "Forensic Self-Descriptions Are All You Need for Zero-Shot Detection, Open-Set Source Attribution, and Clustering of AI-generated Images." *CVPR 2025*. https://arxiv.org/abs/2503.21003
