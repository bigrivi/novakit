# 后台任务

`novakit.tasks.BackgroundTaskManager`（`novakit/tasks/manager.py`）提供
执行器注册、前台/后台分离的并发池、按会话配额、超时、取消、进度、监听器、保留
和有界输出。它没有进程全局单例，也没有内置注册表——宿主提供实现
`TaskExecutor` 协议的执行器（`novakit/tasks/models.py`：`kind` 加 `execute(...)`）。

## 提交并等待

```python
from novakit.tasks import BackgroundTaskManager

manager = BackgroundTaskManager(max_concurrent=2)
# A host executor implements kind and execute(...).
record = manager.submit(
    "host_kind",
    {"argument": "value"},
    session_id=session.id,
    label="Host work",
    timeout_seconds=30,
    background=True,
)
completed = await manager.wait(record.task_id, session.id, timeout=5)
```

关键行为：

- `submit` 执行按会话配额（超限时抛出 `TaskLimitError`），并
  路由到前台或后台池。
- `wait(task_id, session_id, timeout=...)` 通过 `resolve_foreground_wait`
  处理前台等待；后台任务改为通过监听器汇报进度，而不阻塞轮次。
- `cancel(task_id, session_id)` 取消单个任务；`cancel_for_session(...)`
  取消该会话拥有的全部任务。

## 进程辅助函数

`novakit.tasks.process.run_process` 在显式的工作目录下执行显式的 argv，
把合并输出流式写入调用方提供的 `TaskExecutionContext`，
并返回 `TaskExecutionResult`：

```python
from novakit.tasks import run_process


class CollectingContext:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write_output(self, text: str) -> None:
        self.chunks.append(text)

    def update_progress(self, progress, message=None) -> None:
        pass

    def set_metadata(self, key, value) -> None:
        pass


ctx = CollectingContext()
result = await run_process(["echo", "hello"], cwd="/tmp", context=ctx)
print(result.success, result.exit_code, "".join(ctx.chunks).strip())
```

`kill_process_tree` 是取消时使用的跨平台终止原语。没有默认 shell——
调用方传入确切的 argv。

## 保留与输出上限

管理器应用 `DEFAULT_MAX_RETAINED_TASKS`、`DEFAULT_RETENTION_SECONDS`
和 `DEFAULT_MAX_OUTPUT_CHARS`，使长期运行的宿主保持有界。终态
列于 `TERMINAL_STATUSES`；每个 `TaskRecord` 携带 `TaskStatus`、
进度和截断后的输出。

## 面向模型的任务工具

`novakit.tasks.make_task_tools(manager)` 在宿主已注册执行器的管理器
之上构建可选接入的 `task_submit` / `task_get` / `task_wait` /
`task_cancel` 工具。没有任何自动注册——宿主把返回的函数注册到
自己的 `ToolRegistry` 上：

```python
from novakit.tasks import make_task_tools

for func in make_task_tools(manager):
    registry.register(func)
```

`session_id` 永不出现在工具 schema 中：它只从注入的 `turn_context`
获取，因此在有效轮次之外调用会以 "No session context available"
失败。记录序列化为裁剪后的 JSON（`task_id`、`kind`、`status`、
`result`、`error`、`progress`、`label`）。这些工具只提交、查询和
取消宿主已注册的 kind——不提供 shell 或代码执行能力。

## API 参考

::: novakit.tasks.BackgroundTaskManager
::: novakit.tasks.TaskExecutor
::: novakit.tasks.TaskRecord
::: novakit.tasks.make_task_tools
::: novakit.tasks.run_process
