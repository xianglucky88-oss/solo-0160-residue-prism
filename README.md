# Residue Prism

Residue Prism 是一个稀疏自动微分与非线性最小二乘库，适用于许多观测共享少数参数的校准问题。调用方声明标量残差图，再选择要线性化的残差和可动变量。库使用共享的前向方向恢复 CSR 雅可比，提供结构秩证书，并可在原图上迭代拟合。

## 运行

运行环境为 Python 3.11.2，仅使用标准库。在项目根目录执行：

```sh
python3.11 -m compileall -q residueprism
python3.11 -B -m residueprism all
```

也可使用仓库内的 Dockerfile：

```sh
docker build -t residue-prism .
docker run --rm --network none residue-prism
```

将 `all` 换成 `compression`、`identifiability` 或 `calibration` 等名称可单独运行工作流。各命令在 `.project-runtime.json` 中登记。

## 从残差到拟合

目标是令 `x² + bias - 7 = 0`，保持 `bias` 固定：

```python
from residueprism import Node, ResidualGraph, certify_structure, compile_graph, fit, linearize

graph = ResidualGraph((
    Node('x', 'input'),
    Node('bias', 'input'),
    Node('squared', 'square', ('x',)),
    Node('signal', 'add', ('squared', 'bias')),
    Node('error', 'affine', ('signal',), offset=-7.0),
), ('error',))
plan = compile_graph(graph, variables=('x',))
start = (1.0, 3.0)
print(linearize(plan, start).jacobian.values)  # (2.0,)
print(certify_structure(plan).rank)             # 1
print(fit(plan, start).point)                  # 约为 (2.0, 3.0)
```

输入点按图中 `input` 的声明顺序提供。`rows` 和 `variables` 各自决定矩阵的行、列顺序。同一计划可用于多个点。完整的坐标、预算和数值契约见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

## 校准修订复核（值班端与留出站）

在稀疏微分与加权拟合之上，`residueprism.review` 实现了“发布后修订影响复核”协议（完整契约见 [REVIEW_PROTOCOL.md](REVIEW_PROTOCOL.md)）：

- 值班端以同版留存发布资料和各观测站修订分片，按发布时的实际加权目标与锁定坐标，把发布点判为 `non_stationary`、`negative_curvature`、`degenerate` 或 `positive_definite`（使用含残差二阶项的完整 Hessian，覆盖仿射/二次多项式残差）。
- 仅当判定为正定驻点且修订资料齐备时，交付所有修订同乘系数 λ 时局部拟合在零修订处的参数一阶响应 `θ'(0) = -H⁻¹g_λ`（二阶前向喷射精确计算混合导数）。
- 留出站只凭同版发布模型、值班复核结果和本站留出批，独立交付逐样本原始预测与链式一阶预测响应，保留 `sample_id` 与填充掩码；参数响应待定时仍交付原始预测。
- 缺资料、混版、修订冲突与合法零响应分别有稳定状态码；版本档案不可变，后续订单失败不影响旧版复核。

```sh
python3.11 -B -m residueprism review            # 42 项内置断言的端到端演示
python3.11 -B -m residueprism.review_cli run job.json report.json
python3.11 -B /workspace/tools/verify_review.py   # 691 项独立 oracle/不变量检查
```
