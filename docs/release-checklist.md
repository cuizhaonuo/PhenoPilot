# P0 发布清单

每次发布前逐项核对。任何 `risk:release-blocking` 项失败即阻断发布。

## 1. 质量门禁

- [ ] `uv sync --extra vision --extra dev` 干净安装成功
- [ ] `uv run pytest` 全部通过（含 `tests/security/` 发布阻断套件）
- [ ] `uv run ruff check .` 通过
- [ ] `uv run mypy src`（strict）通过

## 2. P0 指标（PRD 3.2 / issues PP-114）

- [ ] P0 端到端场景完成率 ≥ 90%（eval 报告 `task_completion_rate`）
- [ ] Final response schema 有效性 100%
- [ ] 产物完整率 100%（manifest + 结果 + 摘要 + 失败清单）
- [ ] 路由评测 ≥ 90%，高风险误调用 0
- [ ] 权限命中率 100%（审批门禁步骤从未自动执行）

## 3. SDK 与依赖

- [ ] `claude-agent-sdk` 版本锁定，升级单独 PR 且重跑 harness/领域 golden tests
- [ ] `uv.lock` 已提交；训练依赖仅在 `train` extra
- [ ] mcp 兼容性：SDK 进程内 MCP（`mcp<2` 钉扎）工作正常

## 4. 安全

- [ ] 路径穿越 / symlink 逃逸 / 跨 run 写入测试通过
- [ ] Bash deny list、网络默认拒绝、未知 MCP 拒绝测试通过
- [ ] 密钥脱敏：配置、日志、事件、错误路径均无泄漏
- [ ] 原始数据读取需知情同意，未同意时被拒
- [ ] bypassPermissions 默认关闭且不可通过配置开启

## 5. 可追溯性

- [ ] 每次运行生成 manifest / events / final response，schema 校验通过
- [ ] `run_id` 不可复用；session↔run 映射可恢复
- [ ] 模型注册表追加式更新，模型卡与权重哈希齐全（权重不入库）

## 6. 文档

- [ ] README、docs/operations.md、docs/cases/* 与实际行为一致
- [ ] 环境变量示例齐全
- [ ] 已知限制（模型适用域、参考实现的局限）已声明

## 7. 评估证据

- [ ] `tests/evals` 报告 JSON 已归档（固定 seed 可复现）
- [ ] 两个 P0 案例（docs/cases/）在新环境按文档跑通
