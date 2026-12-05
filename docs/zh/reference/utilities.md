# 工具函数参考

无用户目录或数据库默认值的独立辅助函数。根目录或目标目录
始终由宿主提供。

## 技能

`novakit.skills` 在调用方提供的根目录下解析并扫描 `SKILL.md`
文件，提供大小写不敏感的目录。

::: novakit.skills.SkillCatalog
::: novakit.skills.SkillDocument
::: novakit.skills.SkillSummary
::: novakit.skills.SkillInstallResult
::: novakit.skills.SkillScanReport
::: novakit.skills.SkillScanIssue
::: novakit.skills.SkillParseError
::: novakit.skills.load_skill_document
::: novakit.skills.scan_skills_dir
::: novakit.skills.scan_skills_report
::: novakit.skills.make_skill_tools

`make_skill_tools(catalog)` 在已填充的目录上构建可选接入的
`list_skills` / `load_skill` 工具（自行注册返回的函数，不会自动注册）。
`list_skills` 为每个技能输出一行；空目录返回 "No skills currently
installed"。`load_skill(name)` 大小写不敏感，返回以 `# <name>` 开头
的技能正文，未知技能则失败并列出可用名称。同时注册两者可使默认的
`format_available_skills` 提示文案成立；在那里传入 `list_tool=None` /
`load_tool=None` 可关闭该提示。

示例——扫描目录并按名称查找技能：

```python
from pathlib import Path

from novakit.skills import SkillCatalog, scan_skills_dir

summaries = scan_skills_dir(Path("/host/skills"))
catalog = SkillCatalog(summaries)
skill = catalog.get("my-skill")  # case-insensitive
```

`load_skill_document(skill_md_path, skills_dir)` 解析单个 `SKILL.md`
文件（校验其位于根目录内）；`scan_skills_dir` 收集可安装的摘要，
`scan_skills_report(skills_dir)` 则返回 `SkillScanReport`，
每个被跳过的目录对应一条 `SkillScanIssue`；
`SkillParseError` 报告格式错误的 frontmatter。

## 检查点

`novakit.checkpoints` 在显式根路径或根目录提供器下捕获并恢复文件
前像。它从不自行选择家目录。

::: novakit.checkpoints.CheckpointStore
::: novakit.checkpoints.TurnRecorder
::: novakit.checkpoints.CheckpointSummary
::: novakit.checkpoints.RestoreReport

示例——记录一轮，然后回滚到该轮：

```python
from pathlib import Path

from novakit.checkpoints import CheckpointStore

store = CheckpointStore(Path("/host/checkpoints"))
recorder = store.begin_turn(session_id, message_id, "user turn", workspace)
# ... run tools, recording pre-images through the recorder ...
report = store.restore(session_id, message_id, workspace)
```

将 `store.begin_turn` 接入 `AgentPorts(begin_turn=...)` 即可每轮自动
捕获检查点。`CheckpointSummary` 描述一个回滚点；
`RestoreReport` 列出已恢复、已删除和已跳过的文件。

`store.wrap_write_tool(func)` 把普通写文件函数变成带检查点的工具：
包装器在调用前对目标文件打快照，调用后自动记录，分发方式与 agent
工具运行器一致。目标取 `path` / `filePath` / `file_path` 关键字，
否则取第一个位置字符串参数（没有路径参数的函数直接原样运行）；
被包装函数抛异常时，会先记录已发生的盘面变化再透出异常。记录仍需
轮次 recorder，因此保留 `AgentPorts(begin_turn=store.begin_turn)`，
并在轮次结束时调用 `clear_current_recorder()`。
