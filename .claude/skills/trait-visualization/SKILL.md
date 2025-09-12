---
name: trait-visualization
description: 从性状与统计结果生成可复现图表：分布、组间比较、相关、回归和时间序列，含绘图参数与解释边界
version: 1.0.0
---

# 性状可视化（trait-visualization）

## 触发条件

需要将性状表或统计结果绘制为图表供报告或解释时使用。

## 输入

- 数据表路径与变量清单（含单位）
- 图型（分布/组间比较/相关/回归/时间序列）
- 分组变量、误差条定义（SD/SE/CI）、配色与尺寸要求

## 前置检查

1. 数据源与变量存在性、类型、单位检查。
2. 误差条语义确认；无统计依据时不得添加误差条。

## 工具顺序

```
inspect_dataset → [确认图型与误差定义] → create_plot → 图表 QC
  → （可选）plot-interpreter-agent 定性解读
```

## 审批点

- 覆盖已存在的同名图表产物

## 产物

`figures/*.png|svg`、`figures/<name>.plot_params.json`（数据源、变量、单位、
分组、误差条定义、matplotlib/seaborn 版本、随机种子）。

## 验证

- 固定输入的绘图参数与数据完全确定（可复现）
- 标签、单位、图例完整
- 解释不超出统计证据；plot-interpreter 不得从像素估值
