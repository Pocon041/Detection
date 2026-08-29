# FS-FCS 论文头图说明

_对应 `method_overview.png` · CVPR/ICCV/TPAMI 横向 Solution Overview 草图 · 2026-08-29_

---

## 📋 图像定位

该图采用四阶段横向 pipeline，将 Fine-Scale Feasible-Fibre Characteristic Stein 的完整核心逻辑压缩为一张自包含头图：

1. `Fine-scale conditioning`：统一 256×256 RGB 输入，并从 128×128 粗条件恢复到 256×256 最细尺度
2. `Exact feasible fibre`：固定 2×2 块平均值，顺序预测 $$y_0,y_1,y_2$$，由守恒式确定 $$y_3$$
3. `Characteristic Stein flow`：在可行区间内构造 Barker 可逆生灭链，用状态核和 PMF 上下文核形成 real-only Nyström witness
4. `Image-level evidence`：将局部 Stein 向量聚合为去偏 U 统计，并由 fit/calibration/held-out real 完成阈值门控

## ✍️ 推荐论文 caption

> **Overview of Fine-Scale Feasible-Fibre Characteristic Stein (FS-FCS).** Given an input image, FS-FCS fixes its 128×128 coarse context and examines the 128→256 conditional innovations produced by the real-trained SReC probability model. The exact 2×2 sum constraint restricts every sequential pixel conditional to a feasible fibre, within which a reversible Barker birth–death chain yields model-centered Stein flows without specifying a fake direction. A state–PMF characteristic kernel and real-only Nyström landmarks convert these flows into local witnesses, whose cross-position coherence is accumulated by a debiased U-statistic. All landmarks and decision thresholds are fitted using real images only; fake images are used solely for frozen evaluation.

## ⚠️ 投稿前必须修正

- 当前文件是 1926×817 PNG，适合作为内容与版式定稿；正式 camera-ready 应在 Figma、draw.io、PowerPoint 或 TikZ 中重建为 PDF/SVG 矢量图
- Panel (c) 的 PMF-context kernel 小公式应在矢量版中写为 $$k_p(\mathbf p_i,\mathbf q_m)$$；当前生成图显示为简写 $$k_p(p,q_m)$$
- 论文正文和 caption 需要定义 `PMF`、`Nyström` 与 `U-statistic`
- 最终插入双栏通栏后，所有文字应保持至少 8 pt
- 应检查灰度打印效果；颜色只区分模块，技术含义同时由标题、形状和箭头编码

## 🔍 设计审计

- Figure type：Solution Overview，pipeline paradigm
- Canvas：横向约 2.36:1，适合双栏通栏
- 信息层级：输入/条件化 → 可行域 → Stein 机制 → 图像级分数
- 颜色：蓝、青绿、橙、紫四模块，背景与辅助元素保持中性
- 关键机制：2×2 守恒、截断 PMF、detailed balance、联合核、real-only Nyström、去偏 U 统计和真实门控均已显示
- 未加入：监督分类头、fake 拟合、性能数字、无关网络模块或装饰性 3D 元素

---

_源 PNG：`method_overview.png`_
