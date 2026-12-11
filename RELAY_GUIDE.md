# Relay Calibration Release — 加权线性化校准发布协议

本目录在既有 `residueprism` 稀疏微分/最小二乘库之上新增了
`residueprism.relay` 子包，实现任务要求的“按完整观测版本交付一次加权线性化
校准”的协调端协议。仅使用 Python 3.11 标准库。

## 一键自检

```sh
cd /workspace
python3 -m compileall -q residueprism tests
python3 -B -m residueprism release_calibration   # 101 项不变量 + 1e-9 对照
python3 -B -m residueprism.relay.cli selftest     # 同一验收演练的 CLI 入口
python3 -B -m unittest discover -s tests -v       # 17 个协议测试
python3 -B verify_relay.py                        # 依次运行验收演练与全部单测
python3 -B -m residueprism.relay.cli demo         # 内置端到端场景的完整 JSON
```

验收演练把同一逻辑批以 5 种分片/到达方式重放、把留出批切分/重排、按两种顺序
撤销两个站、混合撤销与更正、落盘重载，并把每个可确定数值与一条独立的
“正规方程 + Gauss-Jordan RREF”集中加权最小二乘路径对照：

- `checks_run = 101`，`random_cases = 60`；
- `determinable_values_compared = 611`；
- `max_abs_error ≈ 1.2e-13`（要求 ≤ 1e-9）。

## 领域语义与数学契约

每个观测行在旧参数点 `z_old` 处给出残差 `r_i = h(z_old) - y_i`（与库内
`error = signal - offset` 同号约定）、严格正权 `w_i` 和逐条系数
`a_{ij} = ∂h_i/∂z_j|_{z_old}`。一次更新解

```
min_delta  1/2 Σ_i w_i (r_i + a_iᵀ δ)²,   δ_locked = 0
```

坐标身份：

- 公共参数有规范 id（如 `P0`）；提交里的别名（如 `gain0`、`g0`）经
  `ParameterRegistry.add_alias` 解析到同一规范量；
- 每个采集站有自己的偏置坐标 `bias:<station_id>`；同一站的多个分片/观测共用
  该列；系数键 `bias` 自动解析为“本观测所属站”的偏置；
- `RoundSpec.locked` 中的坐标保持旧值，不进入 δ。

最优更新集合：对加权设计 `B = W^{1/2}A` 做列主元 Householder QR 得到秩 ρ 与
零空间参数化。所有合法最优更新为 `δ = δ_rep + N t`。对任意查询/组合向量 `g`，
一阶更新值 `gᵀδ` 在全部最优更新下相同，当且仅当 `g` 位于 `B` 的行空间
（QR 因子给出零空间泄漏范数）。此时：

- 训练报告给出每条有效观测的旧残差（含原读数/旧预测审计链）、`loss_old` 与
  `loss_optimal`，以及每个被查询公共参数组合的旧值与**唯一更新值**；
- 留出查询返回 `prediction_old` 与 `prediction_updated = p_old + g_Fᵀδ`。

状态标记（JSON 中 `status`）：

| 标记 | 含义 |
|---|---|
| `ok` | 所有合法最优更新给出同一预测，返回数值 |
| `non_unique`（无唯一值） | 发布存在且已求解，但查询函数含零空间分量，不同最优更新给出不同预测；不返回数值 |
| `incomplete`（资料未齐） | 指定发布版从未成功发布（缺片/同号同版冲突）、引用未知发布版，或查询材料无法解析；逐项标记并附原因 |

## 发布门禁与版本

`Coordinator.publish_round(round_id)` 是纯装配函数的入口：

1. 按 `(round_id, shard_id)` 合并报送：载荷完全相同的重复报送只计一次
   （`gate.duplicate_submissions`）；同 shard 号内容不同 → `shard_conflict`；
2. 按 `(obs_id, version)` 合并观测：校准实质内容（站、权、旧残差、解析后
   系数）相同的重复观测只计一次；同号同版但内容不同 → `obs_conflict`；
3. 对照预登记的 `expected_shards` 做缺片检查；被撤销站名下的分片记为
   `withdrawn_shards`，从新发布版的必备集合中移除；
4. 任一冲突或缺片 → 不发布，返回 `PublishOutcome(ok=False, reasons=[...])`，
   不产生新版本；最近一次成功发布仍是 `latest` 且可按 id 查询；
5. 通过门禁 → 生成不可变 `Release`（id 形如 `R1#v1`、`R1#v2`…），快照
   坐标/别名/旧值/锁定/全部行与训练报告；相同逻辑材料重复发布幂等返回原版本。

生命周期：`revoke_station(round, station)` 与
`correct_station(round, station, shards)` 修改最终站点控制状态；再次
`publish_round` 产生新版本。装配只依赖最终状态映射，因此撤销/更正的到达
顺序（针对不同站的同一最终配置）不改变指纹、归属与状态。旧版本永久保留，
`answer_batch(batch_id, 'R1#v1')` 可在新发布之后继续回答原留出批。

状态可落盘到目录（`Coordinator(store_dir=...)` 或 CLI `--state`）：
`state.json` 保存登记/台账/控制/版本索引，`releases/R1__v1.json` 保存完整
发布与报告；新进程 `Coordinator(store_dir=dir)` 即可跨进程查询，供数站离线
不影响应答。

## Python API（主要入口）

```python
from residueprism.relay import (
    Coordinator, ParameterRegistry, RoundSpec, Shard, Observation,
    HoldoutBatch, QueryItem, ComboRequest, run_acceptance)
# 或：from residueprism.relay.acceptance import run_acceptance

reg = ParameterRegistry()
reg.declare('gain', 'common')
reg.add_alias('g', 'gain')
reg.declare_station_bias('A')

coord = Coordinator()                       # 或 Coordinator(store_dir='./state')
coord.register_round(RoundSpec(
    'R1', expected_shards=('sA',), shard_stations={'sA': 'A'},
    old_values={'gain': 1.0, 'bias:A': 0.1}, locked=(),
    combos=(ComboRequest('twice_gain', {'g': 2.0}),)))
coord.register_batch(HoldoutBatch('H1', 'R1', (
    QueryItem('q1', 'A', prediction_old=7.0,
              coefficients={'g': 1.0, 'bias': 1.0}),)))
coord.receive(Shard('R1', 'sA', 'A', (
    Observation('o1', 'R1', 'A', weight=1.0, residual=0.3,
                coefficients={'g': 1.0, 'bias': 1.0}),)))
out = coord.publish_round('R1')              # out.ok / out.release.report
answer = coord.answer_batch('H1', 'latest')   # BatchAnswer.to_dict()
coord.revoke_station('R1', 'A')
coord.publish_round('R1')                    # 新不可变版本；R1#v1 仍可查
```

所有记录类型都有 `from_dict` / `to_dict`，与下列 JSON 文件同构。

## CLI 与 JSON 场景

```sh
python3 -B -m residueprism.relay.cli register-registry --state state --file registry.json
python3 -B -m residueprism.relay.cli register-round    --state state --file round.json
python3 -B -m residueprism.relay.cli register-batch     --state state --file batch.json
python3 -B -m residueprism.relay.cli receive           --state state --file shard.json
python3 -B -m residueprism.relay.cli publish           --state state --round R1
python3 -B -m residueprism.relay.cli query             --state state --batch H1 --release R1#v1
python3 -B -m residueprism.relay.cli revoke             --state state --round R1 --station A
python3 -B -m residueprism.relay.cli correct           --state state --file correction.json
python3 -B -m residueprism.relay.cli versions           --state state --round R1
python3 -B -m residueprism.relay.cli status             --state state
```

- `registry.json`：`{"coordinates":[{"id":"gain","kind":"common"},
  {"id":"bias:A","kind":"bias","station":"A"}], "aliases":{"g":"gain"}}`
- `round.json`：`RoundSpec`（`expected_shards`、`shard_stations`、
  `old_values`、`locked`、`combos`）。
- `batch.json`：`HoldoutBatch`（`items` 为 `QueryItem`）。
- `shard.json`：`Shard`；`receive` 也接受 `{"shards":[...]}` 或分片列表。
- `correction.json`：`{"round_id":"R1","station":"A","shards":[Shard...]}`。

发布被门禁拒绝时 CLI 仍输出 `{"ok": false, "reasons": [...]}` 并以退出码 3
结束；查询得到 `incomplete/non_unique` 是正常协议结果，退出码为 0；
未登记批次等调用错误输出错误 JSON 并以退出码 2 结束。

## 与既有库的关系

`residueprism.relay` 不依赖图/AD 执行器：它消费各站在旧参数点算好的残差与
逐条系数（线性化校准层），数值核心是独立的秩揭示 QR；`residueprism` 原有的
图编译、稀疏雅可比、结构证书与非线性拟合工作流全部保持不变，
`python3 -B -m residueprism all` 现包含第 11 个工作流
`release_calibration`。
