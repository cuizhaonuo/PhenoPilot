---
name: phenotype-extraction
description: 从图像数据端到端提取表型性状：数据检查、模型选择与兼容性门禁、推理审批、推理执行、QC、性状计算、元数据合并与产物审计
version: 1.0.0
---

# 表型提取（phenotype-extraction）

## 触发条件

用户提供图像目录（或图像+表格混合数据），希望得到数量性状（叶片数量、叶面积、
直径、颜色指数或模型回归值）时使用本 Skill。

## 输入

- 图像目录路径（只读）
- 目标性状清单与期望单位（如 cm^2）
- 物种/器官/拍摄条件描述
- 尺度信息（px→物理单位的换算及来源），缺失时先向用户澄清
- 可选：元数据表与 join key

## 前置检查（不可跳过）

1. `inspect_dataset` 盘点样本、格式、缺失与重复。
2. `list_vision_models` 查询适用模型；`validate_model_compatibility` 验证兼容性。
3. `incompatible` → 停止测量，转入 `vision-model-training` 引导；
   `conditional` → 展示风险与小样本验证方案，等待用户批准。

## 工具顺序

```
inspect_dataset → list_vision_models → validate_model_compatibility
  → [审批: 批量推理] → run_vision_inference → compute_phenotypic_traits
  → [审批: 尺度换算] → 单位换算 → merge_metadata → validate_run_artifacts
```

## 审批点

- 批量视觉推理前（模型、样本数、输出目录、预计资源）
- 物理单位换算前（尺度数值、单位、来源）

## 产物

`predictions/`（Parquet/JSONL 预测）、`tables/`（traits 表）、`reports/`（QC 报告）、
manifest 与最终摘要；失败样本必须逐条列出。

## 验证

- 中断后可从最近安全点恢复，不重复已完成的非幂等步骤
- `validate_run_artifacts` 通过后才允许 success
