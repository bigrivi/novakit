# 运行句柄设计（提案）

> 提案——待维护者批准后才实施。
> 本提案不编写任何实现代码。

## 目标

让每个请求拥有自己的句柄，使取消、护栏与轮次状态不再寄生在共享的
`Agent` 上：

```python
run = agent.start("Hello")          # -> Run，立即启动
async for event, payload in run:    # 帧，顺序与形状与今天一致
    ...
run.cancel()                        # 只取消这一次请求
result = await run.result()         # -> RunResult（复用 D1 的形状）
```

## 从 `Agent` 移入 `Run` 的东西

- 取消令牌：每次 `start()` 新建一个 `asyncio.Event`，取代该请求全链路
  的共享 `_abort_event`（提供商流、`_stop_if_aborted`、审批等待、
  工具调用器）。
- 护栏：每个 `Run` 一个 `ToolGuardrails`——有 `guardrails_factory`
  时由工厂构建，否则按请求复制（深拷贝配置实例或新建默认）。
  请求之间不再共享 `reset()`。
- 轮次状态：每个 `Run` 一个全新的 `TurnState`（`workspace`、
  `overflow_recovered`），传入按请求构造的 `AgentSession` 视图与
  提示词提供器，不再使用 `self.state`。

`Agent` 保留可共享的配置：`config`、`llm`、`tool_registry`、
`events`、会话存储、`compactor`、审批管理器、`begin_turn`、各端口。
`_initialize_runtime` 不动：它仍一次性装配共享图；`start()` 只从中
派生按请求的对象。

## `Run` 接口

```python
class Run:
    def __init__(...): ...          # 内部构造；请用 agent.start(...)
    def __aiter__(...) -> ...: ...  # 按今天的顺序产出 AgentEventFrame
    def cancel(self) -> None: ...   # 只置位这一次运行的事件
    async def result(self) -> RunResult: ...
```

- `async for` 产出的帧与今天 `chat_stream` 完全一致
  （`SESSION`、`START`、`TURN_START`、工具 / 文本帧、`TURN_END`、
  终态 `DONE` / `ERROR`）。
- `.cancel()` 是按请求的 `interrupt()`；绝不影响其他运行。
- `await run.result()` 把帧收集为现有的 `RunResult`
  （`text`、`session_id`、`stop_reason`、`usage`、`tool_calls`、
  `cost`、`error`），不复制 `Agent.run` 的累积逻辑。

`chat_stream` / `run` / `conversation` 保留为薄封装：
`chat_stream(input, ...)` 即内联迭代 `agent.start(input, ...)`，
事件顺序与载荷契约不变。

## `interrupt()` 兼容路径

过渡期内 `interrupt()` 继续有效，映射到活跃运行集合：

- 无活跃运行时：空操作（不记录任何东西；下一次 `start()` 从未取消
  状态开始——与今天“`clear()` 吞掉”的语义相同，只是显式化）。
- 恰有一个活跃运行时：等价于 `run.cancel()`。
- 有多个活跃运行时（仅当智能体跨任务共享后才可能）：取消属于该
  智能体的全部活跃运行。需要选择性取消的宿主须自己持有 `Run`
  句柄。

唯一待定的细节是映射取“仅最近”还是“全部”；本提案默认全部，
因为悄悄的局部取消比宽泛取消更糟。

## 迁移路径

1. 在 `chat_stream` 之旁新增 `Run` + `agent.start(...)`；
   不改动任何现有签名。
2. 把 `chat_stream` / `run` 改为基于 `start()` 的封装；帧顺序保持
   字节一致（由现有运行时测试覆盖）。
3. 把需要选择性取消的 Nova 调用点迁移为持有 `Run` 句柄；
   单飞场景继续用 `interrupt()`。
4. 到那时才考虑移除共享 `_abort_event` / 共享 `TurnState`——
   那是 major 版本的决定，不在本提案内。

## 风险

- 事件顺序：轮次循环不动，但 `SESSION` / `START` 每轮必须恰好发射
  一次——封装层与 `Run` 不能重复发射。
- 忙状态：今天同一智能体的第二次 `chat_stream` 会悄悄互扰；有了
  `Run` 之后，智能体必须二选一：支持真正的并发运行（需要按运行
  的会话游标——`InMemorySession` 的任务局部当前会话不够用），或
  大声拒绝第二个活跃运行。本提案在会话游标按运行隔离之前选择大声
  拒绝。
- `Conversation`：仍是（智能体，会话 id）二元组；其上的 `stream()` /
  `run()` 每轮创建一个 `Run`。同一 `Conversation` 的并发轮次同样
  被拒绝。

> 提案——待维护者批准后才实施。
