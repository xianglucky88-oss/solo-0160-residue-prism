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

## 观测版本校准发布（relay）

`residueprism.relay` 在稀疏线性化库之上实现多采集站的加权线性化校准发布协议：别名归一公共参数、站偏置按站共享、锁定项保持原值；重复报送只计一次，缺片与同号同版冲突不发布；每个不可变发布版携带可逐条核对的旧残差训练报告、最优损失与公共参数组合的唯一更新值；留出批按指定发布版给出旧参数预测与一次更新的一阶预测，仅当所有合法最优更新预测一致时返回数值，否则标记 `non_unique`（无唯一值）或 `incomplete`（资料未齐）；撤销/更正一站产生新版本且旧版仍可查询。

```sh
python3 -B -m residueprism release_calibration   # 101 项不变量 + 1e-9 集中 WLS 对照
python3 -B verify_relay.py                        # 验收演练 + 19 个 unittest
python3 -B -m residueprism.relay.cli demo         # 端到端 JSON 演示
python3 -B -m unittest discover -s tests -v
```

完整的数据契约、API 与文件 CLI 见 [RELAY_GUIDE.md](RELAY_GUIDE.md)。
