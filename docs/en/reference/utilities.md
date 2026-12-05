# Utilities reference

Standalone helpers with no user-directory or database defaults. The host
always supplies the root or directory.

## Skills

`novakit.skills` parses and scans `SKILL.md` files under a caller-supplied
root and provides a case-insensitive catalog.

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

`make_skill_tools(catalog)` builds opt-in `list_skills` / `load_skill`
tools over a populated catalog (register the returned functions yourself;
nothing auto-registers). `list_skills` renders one line per skill; an empty
catalog reports "No skills currently installed". `load_skill(name)` is
case-insensitive and returns the skill body prefixed with `# <name>`, or a
failure naming the unknown skill plus the available names. Registering both
makes the default `format_available_skills` prompt text true; pass
`list_tool=None` / `load_tool=None` there to turn that hint off.

Example — scan a directory and look a skill up by name:

```python
from pathlib import Path

from novakit.skills import SkillCatalog, scan_skills_dir

summaries = scan_skills_dir(Path("/host/skills"))
catalog = SkillCatalog(summaries)
skill = catalog.get("my-skill")  # case-insensitive
```

`load_skill_document(skill_md_path, skills_dir)` parses one `SKILL.md` file
(validating it stays inside the root); `scan_skills_dir` collects installable
summaries, while `scan_skills_report(skills_dir)` returns a `SkillScanReport`
with one `SkillScanIssue` per skipped directory; `SkillParseError` reports
malformed frontmatter.

## Checkpoints

`novakit.checkpoints` captures and restores file pre-images under an explicit
root path or root provider. It never chooses a home directory.

::: novakit.checkpoints.CheckpointStore
::: novakit.checkpoints.TurnRecorder
::: novakit.checkpoints.CheckpointSummary
::: novakit.checkpoints.RestoreReport

Example — record one turn, then rewind to it:

```python
from pathlib import Path

from novakit.checkpoints import CheckpointStore

store = CheckpointStore(Path("/host/checkpoints"))
recorder = store.begin_turn(session_id, message_id, "user turn", workspace)
# ... run tools, recording pre-images through the recorder ...
report = store.restore(session_id, message_id, workspace)
```

Wire `store.begin_turn` into `AgentPorts(begin_turn=...)` to capture
checkpoints automatically each turn. `CheckpointSummary` describes one rewind
point; `RestoreReport` lists restored, deleted, and skipped files.

`store.wrap_write_tool(func)` turns a plain file-writing function into a
checkpointing tool: the wrapper snapshots the target file before the call
and records it after, following the same async dispatch as the agent tool
runner. The target is the `path` / `filePath` / `file_path` keyword, else
the first positional string argument (functions without one run
unrecorded); when the wrapped function raises, the on-disk change is still
recorded before the exception propagates. Recording still needs a turn
recorder, so keep `AgentPorts(begin_turn=store.begin_turn)` and prefer
`clear_current_recorder()` when the turn ends.
