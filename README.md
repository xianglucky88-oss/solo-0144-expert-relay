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

也可以用 Docker 在 Linux amd64 或 arm64 上构建和运行。

```bash
docker build -t expert-relay .
docker run --rm --network none expert-relay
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
