# 兼容面

本页是 0.2 迁移计划，本轮不删除任何东西：以下每一项都与今天的行为
完全一致。每个条目给出符号位置、保留原因（Nova 依赖 / 0.x 冻结），
以及 0.2 计划（移除 / 迁移 / 保留观察）。

实时 API 签名另见[智能体参考](agent.md)。

## `AgentConfig`——宿主兼容超集

位置：`novakit/agent/config.py`。

`AgentConfig` 按冻结顺序保留 11 个字段
（`model`、`provider`、`max_iterations`、`max_tokens`、`temperature`、
`tools`、`memory_review_interval`、`reasoning_effort`、`shell_review`、
`permission_mode`、`shell_read_only`）。轮次循环只读取其中 4 个
`CoreConfig` 字段（`model`、`provider`、`max_iterations`、
`reasoning_effort`），其余为核心忽略的宿主兼容字段
（`CoreAgentConfig` 是不带宿主字段的最小替代）。

保留原因：Nova 的子类与构造调用无需修改即可继续工作。

0.2 计划：保留观察。不在此处新增宿主字段；删除或重排字段属于
major 变更。

## `chat_stream` 请求参数（`workspace_dir` 等）

位置：`novakit/agent/core.py`——`Agent.chat_stream(...)`、
`ChatOptions`、`AgentSession.resolve_session(...)`。

每次请求的参数（`attachments`、`workspace_dir`、`project_id`、
`message_variant`、`display_text`、`regenerate`）保留在方法签名上；
`workspace_dir` 只记录到会话 / 状态中，从不用于创建目录。

保留原因：Nova 按调用传入这些参数；参数顺序属于 `chat_stream`
契约的一部分。

0.2 计划：保留。`workspace_dir` 语义（仅元数据、无 I/O）冻结。

## `BackgroundHooks`——三个宿主钩子方法

位置：`novakit/agent/session.py`（`BackgroundHooks` 协议），
空实现位于 `novakit/agent/services.py`（`NoopBackground`）。

- `maybe_schedule_title_generation(session, first_message)`
- `maybe_schedule_memory_review(turn_count)`
- `schedule_request_learning(tool_call_count, messages_before)`（异步）

保留原因：Nova 通过这三个钩子注入标题 / 回顾 / 学习调度；
独立默认实现刻意不调度任何工作。

0.2 计划：保留。方法名与调用点（`resolve_session`、
`_run_request`）冻结。

## `ApprovalManager.pre_request` 参数

位置：`novakit/tools/approval.py`
（`ApprovalManager` 协议、`InMemoryApprovalManager`）。

`pre_request(command, description="", session_id="", rule="",
family="", digest="", tool_name="", target="", dangerous=False)`
保留完整的 Nova 时期参数表，会话内已记住授权的查找
（`rule` / `family` / `digest` / `session_id`）与调用方的关键字
参数因此继续有效。`Behavior` 以关键字方式调用
（`command`、`description`、`session_id`、`rule`、`family`、
`tool_name`；`novakit/tools/behavior.py`）。

保留原因：Nova 的审批管理器按结构实现该协议；改名或删参会
破坏宿主。

0.2 计划：保留观察。新宿主只需传入 `command` 及实际使用的
授权键。

## `AgentSessionContext.storage`

位置：`novakit/agent/session.py`（`AgentSessionContext.storage:
SessionRouteStorage | None = None`）。

`record_session_route()` 背后的可选路由回写存储；默认 `None`
表示“不持久化模型路由”。

保留原因：Nova 在此注入会话存储；尾部默认值保证按位置构造
的代码继续工作。

0.2 计划：保留。

## `AgentSession._turn_cost`

位置：`novakit/agent/session.py`。

独立运行时恒返回 `None`（未配置价格目录）；逐消息 `cost`
按 `None` 持久化，逐请求的费用估算由
`Agent.run(..., price_lookup=...)` 承担。

保留原因：Nova 用目录定价覆盖该钩子。

0.2 计划：迁移。0.2 方向是统一的显式定价路径
（`price_lookup`）；宿主覆盖迁移完成前 `_turn_cost` 保留。

## `ToolGuardrails` 默认 `read_tools`

位置：`novakit/agent/tool_guardrails.py`。

默认集合（`read`、`grep`、`glob`、`web_search`、`web_fetch`、
`list_skills`、`search_memory`、`list_memories`、`get_state`）
保留历史宿主工具名，在 0.x 冻结；宿主应显式传入
`read_tools`（例如从 `Tool.read_only` 派生）。

保留原因：修改默认值会悄悄改变现有宿主的循环 WARN 行为。

0.2 计划：保留观察。仅在 major 版本中附迁移说明重审默认值。

## `InMemorySession.update_message_content`——“like Nova”注释

位置：`novakit/session/memory.py`。

方法本身存在（`update_message_content(message_id, content) -> bool`），
并把新内容镜像写入 `message.data`，与历史宿主行为一致。
docstring 中的 "like Nova" 点名了宿主。

保留原因（方法）：上下文压缩裁剪（`DefaultCompactor`）依赖它。

0.2 计划：迁移措辞，不迁移方法。docstring 改为宿主中立表述
（“镜像写入 `data` 以保持显示一致”）；行为冻结。

## `tasks/manager.py`——`shell` / `code_run` docstring 引用

位置：`novakit/tasks/manager.py`（`resolve_foreground_wait`
docstring：“Shared by the shell and code_run tools……”）。

`shell` 与 `code_run` 是宿主工具；novakit 不自带此类工具
（`novakit/tasks/tools.py` 明确不提供 shell 或代码执行）。
该引用描述的是真实调用方，不是 novakit 自带能力。

保留原因（暂）：提取阶段如实记录了共享该辅助函数的调用方。

0.2 计划：迁移措辞。改为“供宿主前台命令工具共享……”一类
不点名 Nova 工具的表述；行为冻结。

## `PromptEnvironment` 与技能列表格式化

位置：`novakit/prompt/composition.py`。

- `PromptEnvironment(date, home, workspace, platform, shell)` 及
  `.render()`——可复用的环境节，无产品 persona。
- `format_available_skills(skills, *, list_tool="list_skills",
  load_tool="load_skill")`——工具名仅关键字覆盖，没有这些工具的
  宿主传 `None`，而不是宣传不存在的工具。
- `format_subagent_roster`、`join_sections`、
  `render_project_instructions`——同文件，同理保留。

保留原因：Nova 提示词构建器委托的正是这些机制；
默认值保证开箱提示文案成立。

0.2 计划：保留。`list_tool` / `load_tool` 仅关键字形态冻结。
