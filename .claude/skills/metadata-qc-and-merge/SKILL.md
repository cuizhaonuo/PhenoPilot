---
name: metadata-qc-and-merge
description: 对性状表与实验元数据执行显式键合并与 QC：基数检查、重复键、丢失率、类型和单位校验
version: 1.0.0
---

# 元数据 QC 与合并（metadata-qc-and-merge）

## 触发条件

性状表需要与实验设计/元数据表按样本关联，或用户要求清洗结构化数据时使用。

## 输入

- 性状表（runs/<run_id>/tables/ 下）
- 元数据表路径（只读）
- 显式 join key（必须由用户或上游 Skill 给出，不得猜测）
- 期望基数（一对一、多对一）

## 前置检查

1. `inspect_dataset` 检查两表的字段类型、缺失值和重复键。
2. 确认键基数；一对多/多对多合并必须先获得用户确认，默认拒绝。

## 工具顺序

```
inspect_dataset → [确认基数] → merge_metadata → QC 报告 → 产物登记
```

## 审批点

- 意外基数（一对多/多对多）的合并
- 覆盖已存在的合并产物

## 产物

`tables/merged_traits.csv`（或 Parquet）、`reports/metadata_qc.json`：
未匹配样本清单、重复键清单、行数变化解释、字段类型与单位映射。

## 验证

- 输入文件保持只读；合并行数变化必须可解释
- 未匹配样本不得静默丢弃
