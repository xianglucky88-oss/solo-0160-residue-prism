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

将 `all` 换成 `compression`、`identifiability`、`calibration` 或 `monitoring` 等名称可单独运行工作流。各命令在 `.project-runtime.json` 中登记。

## 在线按需监测

`Monitor` 在已登记的样本、测段和参数范围内按需查询，旁路读数迟到时只阻塞依赖它的测段，已可算的测段立即发布。每个测段按批单元口径核对独立额度，返回 `available`、`missing_readings` 或 `over_quota` 状态，以及残差和带逻辑坐标的稀疏导数（结构零槽保留）。更正通过原子版本发布，共用读数的测段同版本切换；告警订阅持有独立消费进度，按发布顺序续读并凭交付身份去重。

```python
from residueprism import Monitor, compile_graph
from residueprism.example_models import telemetry

plan = compile_graph(telemetry(), variables=('gain', 'bias'))
monitor = Monitor(plan, {'A': ('level_a',), 'B': ('level_b',)},
                  parameter_inputs=('gain', 'bias'))
monitor.register_sample('s1')
monitor.set_parameters((3.0, 5.0))
monitor.submit_reading('s1', 'shared', 2.0)
monitor.submit_reading('s1', 'a0', 1.0)
for report in monitor.query('s1'):       # b0 迟到：A 可用，B 缺读数
    print(report.segment, report.status, report.missing_readings)
```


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
