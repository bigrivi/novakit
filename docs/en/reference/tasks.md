# Tasks reference

Portable in-process task lifecycle, quotas, and bounded output. Import from
`novakit.tasks`.

## Manager

::: novakit.tasks.BackgroundTaskManager
::: novakit.tasks.TaskLimitError
::: novakit.tasks.resolve_foreground_wait
::: novakit.tasks.make_task_tools

`BackgroundTaskManager(max_concurrent=..., ...)` registers executors and
routes work to separate foreground/background pools with per-session quotas.
`submit` raises `TaskLimitError` when a quota is exceeded;
`resolve_foreground_wait` computes the effective foreground wait.
`make_task_tools(manager)` builds opt-in `task_submit` / `task_get` /
`task_wait` / `task_cancel` tools over a manager whose executors the host
already registered — see [Background tasks](../guides/background-tasks.md).

## Executor contract and records

::: novakit.tasks.TaskExecutor
::: novakit.tasks.TaskExecutionContext
::: novakit.tasks.TaskExecutionResult
::: novakit.tasks.TaskRecord
::: novakit.tasks.TaskStatus

Hosts implement `TaskExecutor` (`kind` plus `execute(...)`); the manager
drives it with a `TaskExecutionContext` and records a `TaskExecutionResult`.
`TaskRecord` carries status (`TaskStatus`), progress, and bounded output;
`TERMINAL_STATUSES` lists the finished states.

## Process helper

::: novakit.tasks.run_process
::: novakit.tasks.EnvPolicy
::: novakit.tasks.terminate_process_tree
::: novakit.tasks.kill_process_tree

`run_process(command, *, cwd, context, environment=None, env_policy=None,
grace_seconds=2.0)` executes an explicit argv in `cwd`, streams merged
output into the `TaskExecutionContext`, and returns a `TaskExecutionResult`
(`success`, `result`, `exit_code`, `error`). Without `env_policy` the child
environment starts from the default `EnvPolicy().build()` (a minimal `PATH`
baseline, not the full parent environment); with `env_policy` it starts from
`EnvPolicy.build()` and `environment` entries override on top either way.
`EnvPolicy(inherit=True)` (or an `allow` whitelist) restores more of the
parent environment when the command needs it. On cancellation the tree
first gets SIGTERM via `terminate_process_tree` plus `grace_seconds` to exit
on its own, then still-alive processes are force-killed with
`kill_process_tree`.
