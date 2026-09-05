# P8 Formation Tangent：替代 6D Fourier 的形成方向

## 1. 更新的目的

旧版 P8 在 midpoint-PIT 坐标上使用前三个 Fourier 频率的正余弦函数，得到 6D tangent family。它在数学上合法，但三个频率的截断与 AI 图像形成过程缺少直接对应关系。

当前版本保留 SReC、14D state basis、神经 witness、离散 Stein 算子、九组白化、空间守卫和去偏 U-statistic，仅替换训练阶段声明的局部备择方向。

## 2. SReC 的三步条件分配

对一个固定粗尺度平均值的 2×2 块，SReC 依次预测左上、右上和左下像素，右下像素由块内总和确定：

$$
y_4=4x_{\mathrm{coarse}}-y_1-y_2-y_3.
$$

第 $t$ 个条件 PMF 描述：在粗尺度总量和已经解码的前缀固定后，当前像素如何在精确可行区间中分配剩余强度。

## 3. 每一步的两个 formation directions

令 $u(y)$ 为当前状态在可行区间中的归一化坐标。首先构造：

$$
\phi_1(y)=u(y),
$$

$$
\phi_2(y)=u(y)^2.
$$

对二者进行条件 $p$-中心化和加权 Gram--Schmidt，得到：

$$
\mathbb E_p[h(Y)]=0,
$$

$$
\mathbb E_p[h(Y)h(Y)^\top]=I.
$$

第一方向表示条件像素分配位置变化，第二方向表示在排除线性位置变化后的条件细节能量变化。三步 SReC 分配因此给出：

$$
3\text{ stages}\times\{\text{mean},\text{energy}\}.
$$

这里的“六类方向”不是在单个 PMF 上强行构造 6D 函数。每个条件 PMF 的 tangent 维度是 2；三种顺序阶段合起来具有六种形成语义。

若可行支持只有一个或两个状态，则局部切空间维数相应退化为零或一。评分实现按实际秩保留有效方向，不会对退化支持做非法归一化。

## 4. 局部备择与训练目标

formation tangent 定义支持保持不变的条件指数倾斜：

$$
q_{\varepsilon,a}(y\mid c)
=
\frac{
p(y\mid c)\exp[\varepsilon a^\top h(y,c)]
}{
Z_{\varepsilon,a}(c)
}.
$$

它不会修改输入图像，也不会制造 JPEG、resize 或噪声伪影。它只规定在没有 fake 训练样本时，检测器应重点保护的局部分布偏离。

14D state basis 与神经网络仍负责构造 16 个检测函数 $f$。formation tangent 不参与 $f$ 的直接构造，只进入功效目标。令 Stein response 为：

$$
g_\theta=\mathcal L_p f_\theta,
$$

并定义：

$$
C_\theta=\mathbb E_p[g_\theta g_\theta^\top],
$$

$$
M_\theta=\mathbb E_p[h g_\theta^\top].
$$

局部标准化功效矩阵为：

$$
A_\theta
=
M_\theta(C_\theta+\lambda I)^{-1}M_\theta^\top.
$$

训练在 COCO、DIV2K、Flickr2K 和 ImageNet 四个真实来源之间采用共享的 stage/channel 白化几何，并提高最困难真实来源上的最弱 formation direction 功效。训练、白化和冻结均不读取 fake。

## 5. 测试阶段没有变化

冻结后，一张图像仍按原 P8 流程评分：

$$
\text{conditional PMFs}
\rightarrow
\text{neural witnesses}
\rightarrow
\text{Stein responses}
\rightarrow
\text{real-only whitening}
\rightarrow
\text{guarded folds}
\rightarrow
\text{debiased score}.
$$

formation tangent 只用于训练 witness，不在测试时修改图像、拟合方向或读取其他测试样本。

## 6. 全量实验

真实拟合数据共 2,048 张：COCO、DIV2K、Flickr2K 和 ImageNet 各 512 张。另使用 512 张互不重叠的真实图像进行训练审计。

GenImage-Tiny 测试包含 500 张 real，以及 ADM、BigGAN、GLIDE、Midjourney、SD-v1.5、VQDM、Wukong 各 500 张 fake，共 4,000 张。

总体结果：

- AUROC：`0.872073`
- AP：`0.975455`
- 成功评分：`4000/4000`
- 最弱 formation power：`4.212731 → 5.741060`
- 最大 Stein stationarity error：`6.13e-17`
- 最大 PMF normalization error：`2.33e-15`

每个生成器的 AUROC：

- ADM：`0.882572`
- BigGAN：`0.997636`
- GLIDE：`0.967152`
- Midjourney：`0.879492`
- SD-v1.5：`0.739840`
- VQDM：`0.887984`
- Wukong：`0.749832`

在严格控制其他变量的 16-real、7×16-fake 小样本配对实验中，Fourier-6D P8 为 `0.916295`，Formation P8 为 `0.917969`，配对 bootstrap 差值区间跨过零。因此当前可以确认的是：formation tangent 显著改善了备择假设的解释性，并且没有显示明显性能损失；不能仅凭该小实验宣称 tangent 替换本身显著提高 AUROC。

机器可读结果见 `results/formation_tangent_full.json`。

## 7. 运行

在 `EIT` 环境中运行正式实验：

```powershell
Set-Location D:\Detection

powershell.exe -ExecutionPolicy Bypass -File `
  .\methods\p8_cross_fitted_barker\scripts\run_formation_tangent_full_real2048_fake500.ps1
```

脚本具有训练和逐图评分进度条。评分日志使用模型与 manifest 签名，并支持执行同一命令断点续跑。

轻量配对实验：

```powershell
powershell.exe -ExecutionPolicy Bypass -File `
  .\methods\p8_cross_fitted_barker\scripts\run_formation_tangent_pilot.ps1
```

## 8. 可视化

`visualizations_method_overview_clean/final_formation_tangent/` 保存更新后的方法总图。

`visualizations_method_overview_clean/formation_tangent_actual_component/` 保存完全由 Flickr2K 海港实例、真实 SReC PMF 和实际正交化 tangent 生成的无字总组件、三个 2×2 block 组件和六个函数组件。

## 9. 边界

该方法检验的是图像是否违反冻结的真实条件响应族，不是对 AI 来源的逻辑证明。mean/energy family 只覆盖条件分配的一、二阶形成变化，不覆盖所有高阶、跨阶段、跨通道或空间依赖偏离；自然相机或 ISP 的未建模变化也可能触发响应。
