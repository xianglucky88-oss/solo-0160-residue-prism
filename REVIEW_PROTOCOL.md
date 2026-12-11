# Residue Prism 校准修订复核协议（review/v1）

本文件定义在 `residueprism` 库之上新增的“一次设备校准结束后的修订复核”子系统。
它由三部分组成：

- **值班端复核** `residueprism.review_service.review_duty`（命令行
  `python3.11 -B -m residueprism.review_cli duty`）：仅凭获准留存的同版发布资料与
  各观测站修订分片，判定发布点的曲率类别，并在条件满足时交付参数一阶响应。
- **留出站预测** `residueprism.review_service.run_heldout_station`（命令行
  `... station`）：原始样本只在站内使用；只接收同版发布模型、值班端复核结果与本站
  留出批，独立交付逐样本原始预测与可用的一阶预测响应，保留样本身份与填充掩码。
- **一键作业** `residueprism.review_service.run_job`（命令行 `... run`）与
  **版本档案** `residueprism.review_protocol.ReleaseArchive` /
  `residueprism.review_service.ReviewService`。

自验证：`python3.11 -B -m residueprism review`（42 项内置断言）；
独立 oracle 与 691 项检查：`python3.11 -B /workspace/tools/verify_review.py`；
标准 unittest：`python3.11 -B -m unittest discover -s tests`。

仅使用 Python 3.11 标准库。所有数值为 Python `float`（IEEE-754 双精度）。

---

## 1. 数学契约

### 1.1 发布目标与锁定项

发布资料给出发布时刻的残差图 `graph`、选中残差行 `rows`（顺序即矩阵行顺序）、
自由参数输入名 `variables`（顺序即矩阵列顺序）、完整输入点 `point`
（按图中 `op=='input'` 节点的声明顺序）以及每个残差行的严格正权重 `weights`。

发布时的实际加权目标与库的拟合目标完全一致：

\[
\Phi(\theta)=\frac12\sum_{s=1}^{R} w_s\, r_s(\theta,p_{\rm lock})^2 ,
\]

其中 `θ` 是 `variables` 选中的自由坐标（发布参数），其余图输入是发布时刻的锁定
坐标（冻结量，含读数与锁定项）。`point` 中自由坐标的值即发布参数
`published_parameters`。

### 1.2 四分类

在发布点 `(θ0, p0)` 用二阶前向喷射（`review_math.propagate_jets`）精确计算

\[
g=\nabla_\theta\Phi=\sum_s w_s r_s J_s,\qquad
H=\nabla_\theta^2\Phi=\sum_s w_s\bigl(J_s^\top J_s+r_s R_s\bigr),
\]

`J_s = ∂r_s/∂θ`，`R_s = ∂²r_s/∂θ²`。注意分类使用**完整 Hessian**（包含二次
残差的 `r_s R_s` 项），不是 Gauss–Newton 的 `J^T W J`；这正是
`r=θ²−4, θ=0` 这类发布点被正确判为负曲率的原因。

判定顺序（阈值可在请求中用 `gradient_tol=1e-8`、`curvature_rel_tol=1e-10`
覆盖；被测情形均“判线清楚”，结论对阈值不敏感）：

1. `‖g‖₂ > gradient_tol` → `non_stationary`（非驻点）；
2. 否则最小特征值 `λ_min(H) < −curvature_rel_tol·max(1,‖H‖∞)`
   → `negative_curvature`（存在负曲率的驻点）；
3. 否则 `λ_min(H) ≤ curvature_rel_tol·max(1,‖H‖∞)`
   → `degenerate`（无负曲率但退化的驻点，H 半正定且有零方向）；
4. 否则 → `positive_definite`（自由参数方向曲率正定的驻点）。

报告同时回传 `gradient`、`gradient_norm`、`eigenvalues`（升序）、
`min_eigenvalue`、`rank`、`curvature_scale`，便于复核。零自由参数维时，
空曲率形式按惯例视为正定。

### 1.3 参数一阶响应

每条修订分片把若干读数坐标从发布值改为新值（或直接给 `delta`）。跨分片按
`(sample_id, input)` 与图输入坐标归并为唯一的修订方向向量 `δ`（长度为图输入数；
同一坐标的相同修订幂等合并，不一致报 `revision_conflict`；重划片/重排不改变 `δ`）。
定义

\[
p(\lambda)=p_0+\lambda\,\delta,\qquad
\theta(\lambda)=\arg\min_{\theta}\Phi(\theta;\lambda),\quad \theta(0)=\theta_0 .
\]

当且仅当判定为 `positive_definite` 且修订资料齐备（无混版、无缺片、无冲突、
无无法解析的坐标）时交付

\[
\theta'(0)=-H^{-1}g_\lambda,\qquad
g_\lambda=\left.\frac{\partial g}{\partial\lambda}\right|_{0}
=\sum_s w_s\bigl(J_s q_s+r_s K_s\bigr),
\]

其中 `q_s = ∂r_s/∂λ|₀ = Σ_j δ_j ∂r_s/∂p_j`，
`K_s = ∂/∂θ(q_s) = ∂²r_s/(∂θ∂λ)` 由二阶喷射沿修订方向直接传播。
该定义正是“所有修订同时乘以同一系数时，从发布点连续延伸的局部拟合在零修订处的
参数变化率”。正定保证局部解分支唯一，Cholesky（含一次迭代精化）求解。

- 空修订（或正交于可辨识方向的修订）给出**合法零响应**：
  `parameter_response_status="available"` 且向量为零、`zero_response=true`，
  与 `missing_materials` / `version_mismatch` / `not_delivered`（非正定）
  的 `parameter_response=null` 明确可辨。
- 非正定驻点或非驻点一律不交付响应，状态为 `not_delivered`。

### 1.4 留出站原始预测与预测响应

留出站持有同版发布的**单样本预测图** `prediction_model`（或发布资料中的
`predict_graph`）：输入为共享参数坐标与该样本的原始特征坐标。对每个有效样本
`h`，用库的 `linearize` 在 `(θ0, z_h)` 处求值：

\[
\hat y_h = f_h(\theta_0,z_h),\qquad
\frac{d\hat y_h}{d\lambda}
= J^{\rm pred}_{h,\theta}\,\theta'(0).
\]

预测响应只经由发布参数的一阶响应传播（留出样本原始输入在站内固定）。若值班端
响应不可用（待定时/非正定/缺资料/混版），原始预测照常交付，每个有效样本的
`response=null` 且 `response_status` 回传原因码；这与“算出来的零响应”不同。

---

## 2. JSON 请求/响应契约（protocol = `residueprism.review/v1`）

### 2.1 一键作业请求（`run`）

```json
{
  "protocol": "residueprism.review/v1",
  "job_id": "job-001",
  "version": "rel-v1",
  "gradient_tol": 1e-8,
  "curvature_rel_tol": 1e-10,
  "expected_stations": ["station-a", "station-b"],
  "expected_shard_ids": ["shard-1"],
  "release": {
    "job_id": "job-001",
    "version": "rel-v1",
    "graph": {
      "nodes": [
        {"name": "gain", "op": "input"},
        {"name": "bias", "op": "input"},
        {"name": "x/c-0", "op": "input"},
        {"name": "y/c-0", "op": "input"},
        {"name": "gx/c-0", "op": "mul", "args": ["gain", "x/c-0"]},
        {"name": "gb/c-0", "op": "add", "args": ["gx/c-0", "bias"]},
        {"name": "ny/c-0", "op": "affine", "args": ["y/c-0"], "scale": -1.0},
        {"name": "r/c-0", "op": "add", "args": ["gb/c-0", "ny/c-0"]}
      ],
      "outputs": ["r/c-0"]
    },
    "rows": ["r/c-0"],
    "variables": ["gain", "bias"],
    "point": [2.0, 1.0, 0.0, 1.0],
    "weights": [1.0],
    "loss": 0.0,
    "stop_status": "stationary",
    "predict_graph": null
  },
  "revision_shards": [
    {
      "shard_id": "shard-north",
      "station_id": "station-a",
      "job_id": "job-001",
      "version": "rel-v1",
      "records": [
        {"sample_id": "c-0",
         "changes": [{"input": "y/c-0", "value": 1.5}]}
      ]
    }
  ],
  "heldout_batches": [
    {
      "batch_id": "hold-main",
      "station_id": "station-held",
      "job_id": "job-001",
      "version": "rel-v1",
      "samples": [
        {"sample_id": "h-0", "inputs": {"x": 0.5}},
        {"sample_id": null, "inputs": {}, "padded": true}
      ],
      "mask": [true, false],
      "pad_value": 0.0
    }
  ],
  "prediction_model": {
    "job_id": "job-001", "version": "rel-v1",
    "graph": {"nodes": [
      {"name": "gain", "op": "input"}, {"name": "bias", "op": "input"},
      {"name": "x", "op": "input"},
      {"name": "gx", "op": "mul", "args": ["gain", "x"]},
      {"name": "pred", "op": "add", "args": ["gx", "bias"]}
    ], "outputs": ["pred"]},
    "point": [2.0, 1.0, 0.0],
    "variables": ["gain", "bias"],
    "prediction_outputs": ["pred"]
  }
}
```

要点：

- 修订 `change` 二选一：`{"input": <图输入名>, "value": <修订后新值>}`
  （δ = value − release.point 对应坐标）或 `{"input": ..., "delta": <增量>}`。
  也接受扁平记录 `{"sample_id": ..., "input": ..., "value": ...}`。
- `mask` 可选；缺省时按每个样本的 `padded`/`valid`/`sample_id` 推断。
  `mask[i]=false` 的位置原样回显为填充项（`prediction/response=null`），
  无论其是否带 `sample_id`。输出 `items` 与输入 `samples` 同序、等长，
  并回显 `mask` 与 `sample_ids`。
- `prediction_model` 可放在作业顶层（所有留出批共用同版发布模型），也可放在
  每个 batch 的 `published`/`model` 字段；缺省时尝试使用 release 内的
  `predict_graph`。
- `expected_stations` / `expected_shard_ids` 声明“齐备”的来源；未声明时，
  实际收到的分片即视为齐备（空分片 → 合法零响应）。

### 2.2 值班端报告（`duty`）

```json
{
  "protocol": "residueprism.review/v1",
  "kind": "duty_review",
  "ok": true,
  "job_id": "job-001",
  "version": "rel-v1",
  "fingerprint": "sha256:...",
  "review_status": "ok",
  "verdict": "positive_definite",
  "verdict_label_cn": "自由参数方向曲率正定的驻点",
  "stationary": true,
  "parameter_names": ["gain", "bias"],
  "gradient": [0.0, 0.0],
  "gradient_norm": 0.0,
  "eigenvalues": [33.0, 7.0],
  "min_eigenvalue": 7.0,
  "curvature_scale": 33.0,
  "rank": 2,
  "parameter_count": 2,
  "published_parameters": {"gain": 2.0, "bias": 1.0},
  "parameter_response_status": "available",
  "parameter_response": [-0.10887096774193547, 0.2379032258064516],
  "zero_response": false,
  "response_coefficient": "lambda",
  "revision_summary": {"shard_count": 2, "record_count": 3, "sample_ids": ["c-1","c-3","c-4"],
                       "changed_inputs": ["y/c-1","y/c-3","y/c-4"], "delta_norm": ...},
  "missing": [], "version_issues": [], "conflicts": [], "unresolved": [], "warnings": [],
  "recorded_loss": 0.0,
  "recorded_stop_status": "stationary",
  "error_code": null, "error": null
}
```

状态码：

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `verdict` | `non_stationary` / `negative_curvature` / `degenerate` / `positive_definite` | 四分类（另附中文标签） |
| `review_status` | `ok` / `missing_materials` / `version_mismatch` / `revision_conflict` / `unresolved_revision` | 复核资料整体状态；分类不受分片问题影响，始终给出 |
| `parameter_response_status` | `available` / `not_delivered` / `missing_materials` / `version_mismatch` / `revision_material_error` | 响应交付状态；只有 `available` 时 `parameter_response` 非空 |
| `zero_response` | bool | `available` 且响应数值上为零（区别于缺资料/混版） |

### 2.3 留出站报告（`station`）

请求为 `{"published": <PublishedModel>, "review": <duty 报告 dict>, "batch": <HeldoutBatch>}`。

```json
{
  "protocol": "residueprism.review/v1",
  "kind": "station_prediction",
  "job_id": "job-001", "version": "rel-v1",
  "station_id": "station-held", "batch_id": "hold-main",
  "review_version": "rel-v1", "compatibility": "ok",
  "prediction_outputs": ["pred"],
  "mask": [true, false],
  "sample_ids": ["h-0", null],
  "items": [
    {"index": 0, "sample_id": "h-0", "valid": true, "padded": false,
     "prediction": 2.0, "predictions": [2.0],
     "response": 0.0, "responses": [0.0], "response_status": "available"},
    {"index": 1, "sample_id": null, "valid": false, "padded": true,
     "prediction": null, "predictions": null,
     "response": null, "responses": null, "response_status": "padding"}
  ],
  "prediction_status": "ok",
  "prediction_response_status": "available",
  "valid_count": 1, "padded_count": 1,
  "version_issues": [], "warnings": [], "error_code": null, "error": null, "ok": true
}
```

多预测输出时 `prediction` 为 `null`，数值在 `predictions`/`responses` 数组中，
顺序与 `prediction_outputs` 一致。若复核响应待定时，`prediction_status` 仍为
`ok`，而 `prediction_response_status` 为 `not_delivered` / `missing_materials` /
`version_mismatch` / `pending_parameter_response`，有效样本的 `response` 为 `null`。

### 2.4 一键作业报告（`run`）

`run_job` 返回 `{"protocol", "kind":"job_report", "ok":true, "job_id", "version",
"duty": <2.2>, "stations": [<2.3>, ...]}`。`run_job_safe` 与 CLI `run` 对
畸形请求返回 `ok:false`、`error_code`（`invalid_request` 等）的信封；
资料类问题不使进程失败，而由报告内状态码区分。

---

## 3. Python API

```python
from residueprism import review_duty, run_heldout_station, run_job, ReviewService
from residueprism.review import (
    ReleaseBundle, RevisionShard, HeldoutBatch, PublishedModel, ReleaseArchive,
    NON_STATIONARY, NEGATIVE_CURVATURE, DEGENERATE, POSITIVE_DEFINITE,
)

duty = review_duty(release_dict_or_Bundle, shard_list,
                   expected_stations=[...], gradient_tol=1e-8)
duty.verdict                 # 四分类 token
duty.parameter_response     # tuple[float,...] 或 None

station = run_heldout_station(published_model, duty, batch_dict)
station.items                # 逐样本 dict（身份/掩码/预测/响应）

report = run_job(request_dict)          # JSON 可序列化
service = ReviewService(store_dir=None) # 或目录持久化
service.publish_release(release, order_id=...)
service.review(job_id, version, shards)
service.process_order(order_dict)       # 失败订单只记日志，不动旧版本
```

领域异常（严格编程路径）：`ReviewError` 及其子类
`ReleaseMaterialError`、`MissingMaterialsError`、`VersionMixError`、
`RevisionConflictError`、`UnresolvedRevisionError`、`StationMaterialError`、
`VersionConflictError`。

便捷别名模块：`residueprism.duty`、`residueprism.station`、`residueprism.revision`
与门面 `residueprism.review` 导出同一套对象。

## 4. 命令行

```sh
python3.11 -B -m residueprism review                      # 内置自验证演示（JSON）
python3.11 -B -m residueprism.review_cli demo --out d.json
python3.11 -B -m residueprism.review_cli run job.json report.json
python3.11 -B -m residueprism.review_cli duty duty.json duty-report.json
python3.11 -B -m residueprism.review_cli station station.json station-report.json
python3.11 -B /workspace/run_review.py run job.json report.json   # 等价根入口
```

输入路径 `-` 表示标准输入；不给输出路径时报告打印到 stdout。

## 5. 不变量与验证

- **划片/划批/填充/顺序无关**：修订按样本身份与图坐标归并到规范 `δ`；矩阵行列
  顺序只由发布的 `rows`/`variables` 决定；站端按提交顺序回显并以 `sample_id`
  对齐。`tools/verify_review.py` 对 12 组随机仿射作业与 8 组随机二次正定作业
  各生成两种重划片/重划批/填充/乱序变体，跨变体响应与按身份 join 的预测/响应
  差异 ≤ 1e-12，对独立显式 oracle 的绝对误差 ≤ 1e-9（实测最坏约 1e-13）。
- **可辨状态**：缺资料、混版、冲突、无法解析坐标、合法零响应各有独立
  `review_status`/`parameter_response_status` 码与报告字段。
- **版本留存**：`(job_id, version)` 内容指纹不可变；同版本不同内容发布抛
  `VersionConflictError`；`process_order` 捕获失败订单并写 `orders.jsonl`，
  旧版本仍可复核；`ReleaseArchive(store_dir=...)` 以原子替换持久化发布 JSON，
  新实例可重载。
- **隐私边界**：站端函数签名只接收发布模型、值班复核结果与本站批；不接收分片或
  值班档案。
- 原有 10 个库工作流（`compile_model` … `derivative_check`）全部保持通过。
