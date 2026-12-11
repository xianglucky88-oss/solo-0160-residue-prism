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

拟合的决策量在报送双精度的精确值上求值，工作精度覆盖整次作业的量级跨度，因此两站以不同量纲报送同一物理读数（各通道可相差 2 的 900 次方以上）时会走同一条轨迹。已提交目标与各步损失在可表示时保留原单位，否则状态字段为 `overflow`，轨迹与参数仍可确定。
