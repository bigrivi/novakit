# Agent 生命周期与并发

一个智能体实例一次只服务一个请求。不支持在同一实例上并发调用
`chat_stream`：每次请求的重置只在调用开始时清理状态，重叠的两个
调用会共享底下可变的运行时。

## 实例级状态

- `_abort_event`（`asyncio.Event`，在 `_initialize_runtime` 中创建一次）：
  运行中请求的取消信号。`interrupt()` 置位；`_start_completion_stream`
  把它交给提供商流，`ToolInvoker` 在工具调用之间观察它。
- `TurnState`（`self.state`）：当前轮次的提示词输入
  （`workspace`、`base_system_prompt`）与 `overflow_recovered`
  闩锁。以引用方式与 `AgentSession` 和提示词提供器共享。
- 护栏（`self._guardrails`，另加 `guardrails_factory`）：当前请求的
  循环观测记录。

## 每次请求开始时发生什么

`_stream_request` 在做任何工作之前执行三处重置
（`novakit/agent/core.py`）：

```python
self._abort_event.clear()
self._reset_guardrails()
self.state.overflow_recovered = False
```

语义：

- `clear()` 清除此前的取消信号。特别地，在没有请求运行时调用
  `interrupt()`，会被下一次请求的 `clear()` 吞掉——不会取消那次
  请求。只有在运行*期间*发出的 `interrupt()` 才会停掉它
  （`_run_turn` 经 `_stop_if_aborted` 检查，提供商流 / 审批等待
  也会观察该信号）。
- `_reset_guardrails()` 重建（工厂模式）或清空（默认）观测记录，
  循环检测绝不跨请求泄漏。
- `overflow_recovered = False` 重新武装“每次请求一次压缩重试”。
- `TurnState.workspace` 在 `_prepare_request` 期间由
  `apply_active_workspace` 按请求覆盖；不清零，只替换。

## 推荐用法

一请求一智能体（推荐）：

```python
agent = Agent(config, llm, options=options)
async for event, payload in agent.chat_stream("Hello"):
    ...
```

或串行复用——每次调用完全 await 结束再开始下一次：

```python
agent = Agent(config, llm, options=options)
await agent.run("first")
await agent.run("second")  # 上一次的状态已在开始时重置
```

不要对同一个智能体 `asyncio.gather` 两个 `chat_stream` / `run`
调用。需要并行时，为每个并发请求各构造一个 `Agent`（它们可以
共享同一个 `ToolRegistry`、提供商与会话存储对象；每个 `Agent`
仍拥有独立的取消信号、护栏与轮次状态）。

取消运行中的请求：在 `chat_stream` 迭代期间，从另一任务调用
`agent.interrupt()`。循环在下一个轮次边界、工具边界或审批等待
处观察到信号，以 `DONE(reason="stopped")` 终止。

## 与 `run()` / `Conversation` 的关系

`Agent.run(...)` 把一次 `chat_stream` 请求的帧收集为 `RunResult`；
`conversation()` 把智能体绑定到会话 id 以便多轮对话。两者都是
同一生命周期的单飞便捷封装——都不能让并发使用变安全。
