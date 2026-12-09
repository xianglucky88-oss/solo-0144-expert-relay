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

## 分片部署

当单个节点装不下完整两层权重时，用 `Deployment` 清单声明每个节点持有的坐标分片：第一层 `expand` 按输入坐标切，第二层 `project` 按输出坐标切，并绑定模型版本。`sharded_forward` 在同一批输入、路由条件和模型版本下返回与完整权重部署逐位一致的批次输出；路由排名、专家席位、混合权重和残差回退语义保持不变。

```python
from examples.scenario import sample, sharded_deployment, topology
from expertrelay import Policy, sharded_forward, full_deployment, forward

model = topology()
batch = sample()
policy = Policy(top_k=2)

# 参考清单：每个启用专家在归属 rank 上保留整层单分片
assert sharded_forward(model, batch, policy, full_deployment(model)).tokens \
    == forward(model, batch, policy).tokens

# 跨节点的坐标分片清单（缺口、重叠或版本混用会在推理前被拒绝）
result = sharded_forward(model, batch, policy, sharded_deployment())
print([(token.token, token.state.value, token.hidden) for token in result.tokens])
# 各阶段、方向和节点对之间实际传输的推理数值载荷字节数
print([(link.stage, link.direction, link.origin, link.destination,
        link.jobs, link.payload_bytes) for link in result.traffic])
```

需要控制两阶段分片回执的到达次序时，用 `ShardSession(model, batch, policy, deployment)`：先读 `expand_packets`，对每份请求调用 `shard_execute(session.nodes, request)` 并 `session.accept(...)`，阶段一收齐后再读 `project_packets` 重复一次，最后 `session.finish()`。乱序、旧批次、版本不符、部分或重复的回执都会被拒绝，所需分片齐备后才交付。`expertrelay.shard.wire` 提供分片请求与回执的字节编解码。

```bash
python3 -B -m examples.verify shard_output shard_manifest shard_receipts shard_traffic shard_worker
```
