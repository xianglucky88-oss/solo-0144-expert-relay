# Expert Relay

Expert Relay 是稀疏混合专家（MoE）单层前向执行库。它接收已有的门控分数、输入向量和专家参数，依次执行确定性路由、按专家限额分配、按 rank 派发、前馈计算和结果归并。每次前向结果包含逐 token 决策、专家利用率和链路激活负载。

## 在 Linux 上运行

使用 Python 3.11.2。项目仅依赖标准库，从源码根目录运行。

```bash
python3 --version
python3 -m compileall -q expertrelay examples
python3 -B -m examples.verify
python3 -B -m examples.verify capacity traffic receipts
python3 -B -m examples.training_check
```

## 随机门控的期望损失训练

确定性 `forward` 只物化一次派发，训练器看不到一个词元改变门控概率后，整批席位竞争会怎样连锁变化。`expertrelay.training` 改为在“每个词元按门控概率独立抽一名合格专家”的模型下求**整批期望损失**，并给出逐词元的门控分数梯度：

- 每个专家的席位占用是一条截断伯努利马尔可夫链，按当轮固定的席位优先顺序（默认沿用确定性派发的“置信度、词元名、位置”键）做精确动态规划，无需采样即可得到每个词元的被录取概率 `a[i, e]`。
- 期望损失对词元求和：`p[i,e] · (a[i,e] · 录取价 + (1 − a[i,e]) · 落选价)`。落选按输入向量线性计价，录取价由调用方对专家输出做线性计价；无合格专家的词元恒按输入向量计价。
- 反向沿占用链一次扫描，同时累计两条通道：词元自身在各结果间的质量转移，以及它提高抽中概率后对**更低优先级词元**的挤出效应。优先顺序本身视为冻结，不参与求导。最后经 softmax 雅可比链回原始门控分数，被硬掩码的专家列梯度恒为零。
- `shard_expectation` 让多个工作端只交换标量价格、概率和落选成本，按全局词元顺序重建同一条占用链；集中处理与任意分片得到逐位一致的结果。

```python
from expertrelay.training import expected_loss, linear_prices, priority_order
from expertrelay.training.gating import gate_table

experts, probabilities = gate_table(batch, model)
orders = priority_order(batch, probabilities, experts)
pricing = linear_prices(experts, accepted_coefficients, drop_coefficients,
                        tuple(token.hidden for token in batch.tokens))
result = expected_loss(model, batch, pricing, capacities=capacities, orders=orders)
result.loss                 # 整批期望损失
result.accept_probabilities # 逐 (词元, 专家) 录取概率
result.score_gradients      # 逐词元门控分数梯度
```

`python3 -B -m examples.training_check` 用小规模暴力枚举核对期望损失与录取概率，用中心有限差分核对解析梯度，并断言集中与分片结果逐位相等。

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
