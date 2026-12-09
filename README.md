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

## 连续字节流与交换归档

`unpack_request` / `unpack_reply` 仍按历史入口一次解码一份完整报文。新的
`WireStream` 在同一线路格式上读取连续字节流：调用方按到达顺序逐块 `feed`，
分块方式不影响读出的报文、条目归属或报文问题在原始字节流中的绝对位置。
报文尚未收齐时可用 `inspect()` 查看已读到的任务或回执条目；当单份报文超过
`memory_limit` 时，字节会溢出到调用方提供的本地 `spool_dir`，无需整份进入内存。

```python
from expertrelay import WireStream

reader = WireStream(memory_limit=1 << 20, spool_dir="/var/spool/expert-relay")
for chunk in transport.read_chunks():
    for message in reader.feed(chunk):       # 任意分块，结果与一次性读取一致
        message.message                       # 延迟解码的 Packet 或 Reply
        message.start, message.end            # 原始字节流中的稳定区间
reader.finish()                                # 确认流结束在报文边界上
```

`ExchangeLedger` 按请求指纹把请求与回执归档为交换。任一侧先到都进入待确认状态，
只有完整且相符的一对才转为正式记录；同一交换的重送是幂等的，只保留一条正式记录，
冲突重送会被拒绝且保留原始痕迹。未确认交换仍可追溯，已确认记录在重新打开归档目录后
仍可查询。归档内容（报文原文与 JSON 索引）以原子替换落盘。

```python
from expertrelay import ExchangeLedger, ExchangeState

ledger = ExchangeLedger("/var/lib/expert-relay/archive")
for message in reader.drain():
    ledger.record(message.message,
                  message.read_bytes() if message.spooled else None,
                  offset=message.start)
ledger.confirmed                                 # 已归档的有效交换
ledger.states(ExchangeState.AWAITING_REPLY)      # 仍可追溯的未确认交换
```

rank 在此项目中表示逻辑执行分区。演示用本地 JSON 往返模拟分区之间的请求和回执，专家计算使用 CPU，实测范围见 [项目规格](PROJECT_SPEC.md)。
