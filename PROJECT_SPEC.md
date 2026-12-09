# Residue Prism 规格

## 图与坐标

- `Node` 支持 `input`、`constant`、`add`、`mul`、`tanh`、`sin`、`square` 和 `affine`。`constant` 使用 `offset`，`affine` 计算 `scale * operand + offset`。
- `ResidualGraph` 接收命名节点和有序输出列表。`compile_graph` 校验全图名称、引用和环，然后只把选中输出的依赖闭包编入执行计划。图声明顺序可与拓扑顺序不同。
- `Plan.layout.inputs` 记录全图输入声明顺序。运行时按该顺序提供全部坐标。所选行和变量的顺序独立决定 CSR 的行和列。空行或空列选择保留对应的矩阵尺寸。

## 线性化与结构

- 编译阶段为各行推导保守参数依赖。同一行内相交的列必须分配不同颜色，同色列共用切向种子。按每行的结构位置恢复 CSR，行内列索引递增。图结构保守地保留乘法和代数抵消产生的位置，因此某个点可以出现显式零值。
- `residuals` 执行选中的输出闭包。`linearize` 同时返回绑定的布局、残差和 CSR。`matvec` 与 `rmatvec` 分别消费列方向和行余切。`check_derivatives` 用坐标中心差分核对完整行列网格，包括未存储位置。
- `certify_structure` 在行列二分图上返回最大匹配、等势的最小顶点覆盖以及存在未匹配列时的欠定集合和相邻行。证书由静态结构决定。点上的导数取消和数值条件需要单独从 Jacobian 判断。
- `linearize_batch` 先校验整批输入和逻辑预算，再逐点执行。成功时按原顺序返回全部产物，包括重复样本。数值失败带从零开始的样本位置。

## 加权拟合

目标为 `0.5 * sum(weight[i] * residual[i] ** 2)`。权重可省略，提供时须覆盖选中残差且严格为正。迭代使用阻尼正规算子和共轭梯度求方向，再以 Armijo 条件回溯。只有接受时更新可动参数，冻结坐标维持原值。结果记录最后一个已提交点的目标、梯度范数及所有已接受步，状态为 `stationary`、`iteration_limit`、`no_descent_direction` 或 `no_accepted_step`。

## 预算和错误

`Limits` 限制声明节点、所选列、结构槽、着色冲突工作量、匹配检查的边访问、方向计划工作量和批量输出单元。批次每样本计费为输入坐标、残差与结构项总数，最低一单元。计数是逻辑单位。有限差分另有稠密比较单元上限，拟合另有迭代与试步上限。

`ModelError` 表示无效声明、坐标或控制参数。`BudgetError` 表示超出逻辑限额。`NumericalError` 表示溢出或无效数值；拟合中的无效试步允许缩步重试。默认运行使用 Python 浮点标量。
