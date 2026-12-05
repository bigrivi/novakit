# 任务参考

可移植的进程内任务生命周期、配额与有界输出。从
`novakit.tasks` 导入。

## 管理器

::: novakit.tasks.BackgroundTaskManager
::: novakit.tasks.TaskLimitError
::: novakit.tasks.resolve_foreground_wait
::: novakit.tasks.make_task_tools

`BackgroundTaskManager(max_concurrent=..., ...)` 注册执行器，
并将工作路由到独立的前台/后台线程池，附带按会话配额。
超出配额时 `submit` 抛出 `TaskLimitError`；
`resolve_foreground_wait` 计算有效的前台等待时间。
`make_task_tools(manager)` 在宿主已注册好执行器的管理器上构建可选接入的
`task_submit` / `task_get` / `task_wait` / `task_cancel` 工具——
见[后台任务](../guides/background-tasks.md)。

## 执行器契约与记录

::: novakit.tasks.TaskExecutor
::: novakit.tasks.TaskExecutionContext
::: novakit.tasks.TaskExecutionResult
::: novakit.tasks.TaskRecord
::: novakit.tasks.TaskStatus

宿主实现 `TaskExecutor`（`kind` 加 `execute(...)`）；管理器以
`TaskExecutionContext` 驱动它，并记录 `TaskExecutionResult`。
`TaskRecord` 携带状态（`TaskStatus`）、进度和有界输出；
`TERMINAL_STATUSES` 列出已完成状态。

## 进程辅助函数

::: novakit.tasks.run_process
::: novakit.tasks.EnvPolicy
::: novakit.tasks.terminate_process_tree
::: novakit.tasks.kill_process_tree

`run_process(command, *, cwd, context, environment=None, env_policy=None,
grace_seconds=2.0)` 在 `cwd` 下执行显式的 argv，把合并输出流式写入
`TaskExecutionContext`，并返回 `TaskExecutionResult`
（`success`、`result`、`exit_code`、`error`）。没有 `env_policy` 时，
子进程环境从默认 `EnvPolicy().build()` 起步（最小 `PATH` 基线，
而非完整父进程环境）；有 `env_policy` 时从 `EnvPolicy.build()` 起步，
两种情况下 `environment` 条目都叠加覆盖。命令需要更多父进程环境时，
用 `EnvPolicy(inherit=True)`（或 `allow` 白名单）恢复。取消时先经 `terminate_process_tree` 发送 SIGTERM 并给
`grace_seconds` 自行退出，仍存活的进程再由 `kill_process_tree` 强杀。
