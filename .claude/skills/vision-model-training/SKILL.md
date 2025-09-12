---
name: vision-model-training
description: 无兼容模型时训练新视觉模型：数据审计、方案与审批、后台训练、评估、模型卡与审批注册
version: 1.0.0
---

# 视觉模型训练（vision-model-training）

## 触发条件

兼容性门禁判定无可用模型，且用户明确选择训练新模型时使用。

## 输入

- 标注数据集路径（图像+标注，只读）
- 任务类型判定：实例分割 / 分类 / 回归
- 期望的划分策略（按样本或实验组，防止泄漏）

## 前置检查

1. `prepare_training_manifest` 校验标注格式、类别/性状分布、坏文件与泄漏风险。
2. 划分必须按样本/实验组进行；重复 seed 必须产生相同划分。

## 工具顺序

```
prepare_training_manifest → [审批: 训练资源与时长] → 后台训练
  → evaluate_vision_model → 模型卡 → [审批: 注册] → register_vision_model
  → run-reproducibility-audit
```

## 审批点

- 训练启动前：数据划分、资源、预计时间/费用、停止方式
- 模型注册前：指标、适用域、版本、目标注册位置

## 产物

`models/<task>/`（配置、seed、依赖版本、训练曲线、混淆矩阵或残差诊断、
最佳 checkpoint 路径与哈希）、模型卡。

## 验证

- 训练通过后台任务执行，可查询进度与取消；取消后保留可审计状态
- 评估使用未参与训练的数据；未达登记阈值不得注册
