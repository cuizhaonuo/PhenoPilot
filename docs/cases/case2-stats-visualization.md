# 案例 2：表型数据统计与可视化

本案例对应 `repeated-measures-analysis` 与 `trait-visualization` Skills，
对应集成测试 `tests/integration/test_stats_visualization_e2e.py`。

## 输入

- 合并后的性状表（`ecotype` 分组、`projected_leaf_area` 响应变量）
- 或重复测量结构（`subject` + `time` + 组间因子）

## 步骤与工具顺序

1. 检查变量类型、样本量、分组与重复测量结构
2. 提出分析方案（方法、公式、多重比较校正），**等待用户确认**
3. `run_statistical_analysis` — Welch t 检验 / ANOVA + Tukey / 相关 / OLS /
   ANOVA_RM / 混合线性模型（按设计自动分派）
4. `create_plot` — 箱线图、直方图、回归图等，输出绘图参数 artifact
5. `validate_run_artifacts` — 审计

## 运行

```bash
uv run phenopilot run \
  "比较 merged.parquet 中两个生态型的投影叶面积，画出组间箱线图"
```

## 结果解读边界

- 输出包含效应量（Cohen's d / eta² / r）、95% CI、p 值校正与假设检查
- 统计关联不得表述为因果结论（工具 warnings 中强制声明）
- 图表解读由 `plot-interpreter-agent` 基于**数据与绘图参数**进行，
  不得从像素估值
- 数值与 SciPy/statsmodels 直接计算一致（golden tests 保证）
