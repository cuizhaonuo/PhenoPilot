# 案例 1：图像表型提取（拟南芥莲座叶）

本案例使用合成的拟南芥莲座图像（绿色椭圆叶片、土色背景）走完
`phenotype-extraction` Skill 的完整流程，对应集成测试
`tests/integration/test_phenotype_extraction_e2e.py`。

## 输入

- 图像目录：若干 64×64 RGB PNG（每株 3 片叶）+ 1 个损坏文件
- 目标性状：`leaf_count`、`average_leaf_area`、`projected_leaf_area`、
  `plant_diameter`、`plant_perimeter`、`compactness`、`solidity`
- 尺度：0.5 mm/px（来源：画面内标尺），已获用户批准
- 元数据表：`meta.csv`（`image,ecotype`）

## 步骤与工具顺序

1. `inspect_dataset` — 盘点样本、格式、缺失与损坏文件
2. `list_vision_models` — 查询已验证的分割模型
3. `validate_model_compatibility` — 判定 compatible/conditional/incompatible
4. **审批** — conditional 模型需要用户批准后才能批量推理
5. `run_vision_inference` — 批量推理，失败样本进入 `failed_items`
6. `compute_phenotypic_traits` — 计算性状（按批准尺度换算物理单位）
7. `merge_metadata` — 以 `image` 为 join key 合并元数据，报告未匹配项
8. `validate_run_artifacts` — 审计产物完整性，通过后才能标记 success

## 运行

```bash
uv run phenopilot run \
  "对 data/ 中的拟南芥图像做表型提取，性状用叶片数量和投影叶面积，尺度 0.5mm/px"
```

## 产物

```
runs/<run_id>/
  manifest.json               # 事实来源
  final_response.json         # 结构化终态
  events.jsonl                # 审计事件
  predictions/predictions.parquet
  predictions/masks/*.png
  tables/traits.parquet | traits.csv | traits_units.json
  tables/merged.parquet | merged.csv
  reports/inspection.json | metadata_qc.json | audit.json
```

## 结果解读边界

- 损坏样本出现在 `failed_items`，状态为 `partial`，不会伪装成功
- 未批准尺度时只有像素单位（`px^2`），并在 warnings 中明确标注
- 所有数值可追溯到 `predictions/` 中的预测产物与哈希
