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

## 按优先级认证试步

校准方向固定后，运行方会给出按优先级排列的候选步幅，并逐候选回报整批终点损失与全程安全。沿方向每个残差是步幅的至多四次多项式；以下片段直接判定候选是否合格，并演示确认只能应用一次：

```python
from fractions import Fraction
from residueprism import CandidateStep, GuardChannel, Observation, Polynomial, StepGuard

guard = StepGuard(
    (Observation('fit', 'fit', Polynomial((Fraction(2), Fraction(-1, 2)))),
     Observation('guard', 'safe', Polynomial((0, 0, Fraction(1, 4))))),
    (GuardChannel('safe', Fraction(1, 16)),),
    (CandidateStep('full', Fraction(1), 0), CandidateStep('half', Fraction(1, 2), 1)),
)
decision = guard.decide({v.identity: v for v in guard.verdicts()})
print(decision.identity)  # 'half'：full 的区间内部越界
```

`StepGuard.partial`/`merge` 用于按观测分片并合并证据，`StepSession` 负责换端接续与恰好一次确认。运行 `python3 -B -m residueprism step_acceptance` 可查看端到端结果。
