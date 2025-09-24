# 运维指南

## 安装

```bash
# 开发与 CPU 推理
uv sync --extra vision --extra dev
# GPU 训练（按硬件锁定 torch/CUDA 组合）
uv sync --extra vision --extra train --extra dev
```

默认安装不含训练依赖；`uv.lock` 锁定全部直接依赖。

## 配置

- 项目设置：`.claude/settings.json`（权限 allow/ask/deny、sandbox、env）
- 运行时配置：`PHENOPILOT_*` 环境变量（`PHENOPILOT_MODEL`、
  `PHENOPILOT_MAX_TURNS`、`PHENOPILOT_MAX_BUDGET_USD`、
  `PHENOPILOT_TIMEOUT_SECONDS`、`PHENOPILOT_RUNS_ROOT` 等）
- 密钥只放在进程环境（`ANTHROPIC_API_KEY`），绝不写入配置文件或日志
- `bypassPermissions` 默认关闭，仅在隔离 CI 中通过
  `PHENOPILOT_ALLOW_BYPASS_PERMISSIONS=1` + `PHENOPILOT_BYPASS_ISOLATED_CI=1`
  显式开启

## 审批

以下操作必须人工批准（PRD 16.2）：

| 操作 | 审批信息 |
| --- | --- |
| 批量视觉推理 | 模型适用性、样本数、输出目录、预计资源 |
| conditional 模型 | 风险、小样本验证、替代方案 |
| 物理单位换算 | 比例尺数值、单位和来源 |
| 统计模型执行 | 公式、分组、重复测量结构、校正方法 |
| 长时训练 | 数据划分、资源、预计时间/费用、停止方式 |
| 模型登记 | 指标、适用域、版本、目标注册位置 |
| 外部网络/MCP | 服务、发送的数据、目的和保留策略 |
| 删除/覆盖产物 | 精确路径、可恢复性、影响 |

非交互（`dontAsk`）模式下，需要审批的操作会安全停止为
`needs_approval`，绝不自动放行。

## 故障恢复

- **会话恢复**：`uv run phenopilot resume <run_id>`；映射持久化在
  `runs/session_map.json`，跨用户/权限上下文恢复会被拒绝
- **会话分叉**：`uv run phenopilot resume <run_id> --fork`（父 run 不变）
- **中断**：Ctrl-C 中断后 run 标记 `cancelled`，已落盘产物可读；
  resume 从最近安全点继续，已完成的非幂等步骤（如批量推理）不重复
- **预算耗尽**：终态 `partial` + 稳定错误码（`PP-BGT-*`）+ 恢复指引
- **单样本失败**：批次以 `partial` 继续，失败清单保留在
  `failed_items` 与 events.jsonl
- **磁盘写失败**：manifest 采用临时文件+原子 rename，旧版本保持可读
- **文件回退**：交互会话启用 file checkpointing，
  `InteractiveRunner.rewind_files(user_message_id)` 回退 Write/Edit 变更；
  回退不会删除 run 产物或修改原始数据

## 结果解释

- 一切定量结论必须能定位到工具产物（表、图、统计输出、预测文件）
- `partial`/`failed`/`needs_approval` 终态如实呈现失败项
- 统计关联 ≠ 因果；文献引用需区分"文献报告/当前数据/Agent 推断"
- 审计（`validate_run_artifacts`）未通过的 run 不得标记 success

## 质量门禁

```bash
uv run pytest          # 全部测试（安全测试为发布阻断项）
uv run ruff check .    # lint
uv run mypy src        # strict 类型检查
```
