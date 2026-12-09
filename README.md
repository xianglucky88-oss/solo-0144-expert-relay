# Expert Relay

Expert Relay 是稀疏混合专家（MoE）单层前向执行库。它接收已有的门控分数、输入向量和专家参数，依次执行确定性路由、按专家限额分配、按 rank 派发、前馈计算和结果归并。每次前向结果包含逐 token 决策、专家利用率和链路激活负载。

## 在 Linux 上运行

使用 Python 3.11.2。项目仅依赖标准库，从源码根目录运行。

```bash
python3 --version
python3 -m compileall -q expertrelay examples
python3 -B -m examples.verify
python3 -B -m examples.verify capacity traffic receipts
```

## 库入口

```python
from examples.scenario import sample, topology
from expertrelay import Policy, capacity_sweep, forward

model = topology()
batch = sample()
policy = Policy(top_k=2, capacity_permille=250)
result = forward(model, batch, policy)
print([(token.token, token.state.value, token.hidden) for token in result.tokens])
print([(point.admitted, point.remote_activation_bytes)
       for point in capacity_sweep(model, batch, policy, (0, 250, 1000))])
```

需要控制 rank 返回顺序时，可用 `Session(model, batch, policy)` 读取 `packets`。对每份报文调用 `execute(model, packet)`，用 `session.accept(reply)` 收集回执，最后用 `session.finish()` 按原顺序读取 token 结果。`expertrelay.dispatch.wire` 提供请求和回执的字节编解码。

rank 在此项目中表示逻辑执行分区。演示用本地 JSON 往返模拟分区之间的请求和回执，专家计算使用 CPU，实测范围见 [项目规格](PROJECT_SPEC.md)。

## 梯度反传（backward relay）

前向交付后，训练器可对同一冻结批次提交逐词元的上游梯度 `dL/dy_token`，库按当时的席位与归并权重（视为固定常数）解析反传，返回：

- 每个词元的输入梯度 `dL/dx_token`；完全回退（无获席专家）的词元原样透传上游梯度，且不贡献任何专家参数梯度；
- 本批每个获准专家两层（`expand`、`project`）的权重与偏置梯度；同一专家在批内多次被选中时返回批内总和。

ReLU 在零点的导数按约定取零（仅严格正的预激活通过梯度）。解析梯度与原模型版本下的独立求导逐分量一致（容差 `1e-9`，自测在 `1e-12` 量级），并通过中心有限差分核对（偏差约 `1e-10`）。

```python
from expertrelay import Policy, backward
from examples.scenario import sample, topology

model = topology()
batch = sample()
policy = Policy(2)
upstream = tuple((1.0, 0.5) for _ in batch.tokens)  # 与批次同序、同残差宽度

result = backward(model, batch, policy, upstream)
for row in result.tokens:                 # TokenInputGradient
    print(row.token, row.input_gradient)  # 该词元的输入梯度
for grad in result.experts:               # ExpertGradients，仅含本批获准专家
    print(grad.expert, grad.selections)
    print(grad.expand_weights, grad.expand_bias)
    print(grad.project_weights, grad.project_bias)
```

上游梯度也支持按词元名映射或 `(name, vector)` 行序列；`backward(model, plan, upstream)` 可直接反传已冻结的 `Plan`（例如来自 `ForwardResult.plan`），并校验拓扑指纹与计划绑定的原模型版本一致。

多批交错场景使用 `BackwardSession` 逐词元收集 `GradientReceipt`（乱序、并发、重复、外来回执的校验语义与前向 `ReceiptBook` 相同），或用 `GradientCoordinator` 按批次键同时管理旧版与新版批次——即使复用词元标识和专家节点名，回执也按批次路由并校验计划/拓扑指纹，未齐批次保持 `waiting`，已齐批次可单独 `finish()` 交付。`expertrelay.backward.wire` 提供梯度回执与整批上游报文的 JSON 编解码。

```bash
python3 -B -m examples.verify gradients      # 反传工作流检查（含协议隔离）
python3 -B -m examples.gradient_check          # 独立求导 + 有限差分精度核对
```

反传是纯增量能力：原有 `forward`、`Session`、回执协议与席位/流量/扫查诊断保持不变，全部 10 项既有工作流继续通过。

