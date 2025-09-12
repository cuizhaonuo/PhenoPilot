---
name: run-reproducibility-audit
description: 每次端到端运行收尾时核验 manifest、产物哈希、版本、单位、审批、失败项与结论引用的完整性
version: 1.0.0
---

# 运行复现审计（run-reproducibility-audit）

## 触发条件

每个端到端 run 收尾时强制调用；审计不通过不得标记 success。

## 输入

- 当前 run_id（或用户指定的历史 run_id）

## 前置检查

无（审计本身是第一道检查）。

## 工具顺序

```
validate_run_artifacts → 缺失/篡改/悬空引用定位
  → 结论证据核对（每个数值可溯源到工具产物）→ 审计报告
```

## 审批点

- 无（审计只读；但审计失败会阻断 success 并把 run 标记为 partial/failed）

## 产物

`reports/audit.json`：缺失产物、哈希不匹配、Schema 不一致、单位缺失、
未解释的失败项与结论引用完整性结论。

## 验证

- manifest、events、final response、输入哈希、模型/Skill 版本之间的引用完整
- 缺失、篡改、悬空引用均可定位
- 完整 run 的审计通过并生成报告
