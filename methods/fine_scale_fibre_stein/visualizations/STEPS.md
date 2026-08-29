# Fine-Scale Feasible-Fibre 可视化步骤索引

_所有 PNG 都是单图无字输出；文字只保存在本索引中。_

## fake

- `fake/00_original_rgb.png`：原始文件转换为 RGB
- `fake/01_exif_rgb.png`：EXIF 方向修正后的 RGB
- `fake/02_lanczos_resized.png`：短边 Lanczos 缩放
- `fake/03_canonical_256.png`：256×256 中心裁剪
- `fake/04_pyramid_256.png`：SReC 256 输入层
- `fake/05_condition_128.png`：最细尺度的 128×128 条件层，最近邻放大显示
- `fake/06_phase0_top_left.png`：2×2 phase 0 观察值
- `fake/07_phase1_top_right.png`：2×2 phase 1 观察值
- `fake/08_phase2_bottom_left.png`：2×2 phase 2 观察值
- `fake/09_phase3_bottom_right.png`：由块总和守恒确定的第四 phase
- `fake/10_stage0_feasible_lower.png`：阶段 0 RGB 可行下界
- `fake/11_stage0_feasible_upper.png`：阶段 0 RGB 可行上界
- `fake/12_stage0_width.png`：阶段 0 RGB 平均可行宽度
- `fake/13_stage0_invalid_mass.png`：阶段 0 RGB 平均 fibre 外概率质量
- `fake/14_stage0_surprisal.png`：阶段 0 RGB 平均可行条件惊讶
- `fake/15_stage0_raw_witness_energy.png`：阶段 0 白化前 Stein witness 能量
- `fake/16_stage0_u_contribution.png`：阶段 0 白化后局部 U 贡献
- `fake/17_stage1_feasible_lower.png`：阶段 1 RGB 可行下界
- `fake/18_stage1_feasible_upper.png`：阶段 1 RGB 可行上界
- `fake/19_stage1_width.png`：阶段 1 RGB 平均可行宽度
- `fake/20_stage1_invalid_mass.png`：阶段 1 RGB 平均 fibre 外概率质量
- `fake/21_stage1_surprisal.png`：阶段 1 RGB 平均可行条件惊讶
- `fake/22_stage1_raw_witness_energy.png`：阶段 1 白化前 Stein witness 能量
- `fake/23_stage1_u_contribution.png`：阶段 1 白化后局部 U 贡献
- `fake/24_stage2_feasible_lower.png`：阶段 2 RGB 可行下界
- `fake/25_stage2_feasible_upper.png`：阶段 2 RGB 可行上界
- `fake/26_stage2_width.png`：阶段 2 RGB 平均可行宽度
- `fake/27_stage2_invalid_mass.png`：阶段 2 RGB 平均 fibre 外概率质量
- `fake/28_stage2_surprisal.png`：阶段 2 RGB 平均可行条件惊讶
- `fake/29_stage2_raw_witness_energy.png`：阶段 2 白化前 Stein witness 能量
- `fake/30_stage2_u_contribution.png`：阶段 2 白化后局部 U 贡献
- `fake/31_aligned_u_contribution.png`：三个预测 phase 对齐到 256 网格后的局部 U 贡献
- `fake/32_stage0_u.png`：stage0_u
- `fake/33_stage1_u.png`：stage1_u
- `fake/34_stage2_u.png`：stage2_u
- `fake/35_fine_scale_score.png`：fine_scale_score
- `fake/36_fine_scale_threshold.png`：fine_scale_threshold
- `fake/37_threshold_margin.png`：threshold_margin
- `fake/38_decision.png`：Fine-Scale 真实阈值判断

## real

- `real/00_original_rgb.png`：原始文件转换为 RGB
- `real/01_exif_rgb.png`：EXIF 方向修正后的 RGB
- `real/02_lanczos_resized.png`：短边 Lanczos 缩放
- `real/03_canonical_256.png`：256×256 中心裁剪
- `real/04_pyramid_256.png`：SReC 256 输入层
- `real/05_condition_128.png`：最细尺度的 128×128 条件层，最近邻放大显示
- `real/06_phase0_top_left.png`：2×2 phase 0 观察值
- `real/07_phase1_top_right.png`：2×2 phase 1 观察值
- `real/08_phase2_bottom_left.png`：2×2 phase 2 观察值
- `real/09_phase3_bottom_right.png`：由块总和守恒确定的第四 phase
- `real/10_stage0_feasible_lower.png`：阶段 0 RGB 可行下界
- `real/11_stage0_feasible_upper.png`：阶段 0 RGB 可行上界
- `real/12_stage0_width.png`：阶段 0 RGB 平均可行宽度
- `real/13_stage0_invalid_mass.png`：阶段 0 RGB 平均 fibre 外概率质量
- `real/14_stage0_surprisal.png`：阶段 0 RGB 平均可行条件惊讶
- `real/15_stage0_raw_witness_energy.png`：阶段 0 白化前 Stein witness 能量
- `real/16_stage0_u_contribution.png`：阶段 0 白化后局部 U 贡献
- `real/17_stage1_feasible_lower.png`：阶段 1 RGB 可行下界
- `real/18_stage1_feasible_upper.png`：阶段 1 RGB 可行上界
- `real/19_stage1_width.png`：阶段 1 RGB 平均可行宽度
- `real/20_stage1_invalid_mass.png`：阶段 1 RGB 平均 fibre 外概率质量
- `real/21_stage1_surprisal.png`：阶段 1 RGB 平均可行条件惊讶
- `real/22_stage1_raw_witness_energy.png`：阶段 1 白化前 Stein witness 能量
- `real/23_stage1_u_contribution.png`：阶段 1 白化后局部 U 贡献
- `real/24_stage2_feasible_lower.png`：阶段 2 RGB 可行下界
- `real/25_stage2_feasible_upper.png`：阶段 2 RGB 可行上界
- `real/26_stage2_width.png`：阶段 2 RGB 平均可行宽度
- `real/27_stage2_invalid_mass.png`：阶段 2 RGB 平均 fibre 外概率质量
- `real/28_stage2_surprisal.png`：阶段 2 RGB 平均可行条件惊讶
- `real/29_stage2_raw_witness_energy.png`：阶段 2 白化前 Stein witness 能量
- `real/30_stage2_u_contribution.png`：阶段 2 白化后局部 U 贡献
- `real/31_aligned_u_contribution.png`：三个预测 phase 对齐到 256 网格后的局部 U 贡献
- `real/32_stage0_u.png`：stage0_u
- `real/33_stage1_u.png`：stage1_u
- `real/34_stage2_u.png`：stage2_u
- `real/35_fine_scale_score.png`：fine_scale_score
- `real/36_fine_scale_threshold.png`：fine_scale_threshold
- `real/37_threshold_margin.png`：threshold_margin
- `real/38_decision.png`：Fine-Scale 真实阈值判断
