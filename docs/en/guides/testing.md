# Testing your agent with ScriptedProvider

`novakit.testing.ScriptedProvider` is a deterministic test double for the
`LLMProvider` port (`novakit/llm/provider.py`). Instead of deriving replies
from the request, it replays a fixed script -- one `Turn` per model call -- so
a test pins the exact event sequence without network access or prompt wording.

```python
from novakit.testing import ScriptedProvider, Turn

llm = ScriptedProvider(
    [
        Turn.tool_call("read", {"filePath": "a.txt"}),
        Turn.text("done"),
    ]
)
```

## Scripting turns

Each factory builds one model call's worth of events:

- `Turn.text("hi")` -- yields `TextDelta`, then `Done(content="hi")`.
- `Turn.tool_call("read", {"filePath": "a.txt"})` -- yields one `ToolCall`
  (id auto-generated as `call_scripted_NNNN`, arguments JSON-encoded), then
  `Done(content="", tool_calls=[...])`.
- `Turn.tool_calls(("a", {...}), ("b", {...}))` -- several calls in one turn,
  ending with a single `Done` carrying all of them. Pass `None` for empty
  arguments.
- `Turn.error("boom")` -- yields a single `Error(message="boom")`.
- `Turn.reasoning_then_text("let me think", "answer")` -- yields
  `ReasoningDelta`, then `TextDelta`, then `Done`.

## Asserting requests

Every model call is recorded on `llm.requests` as a `ScriptedRequest`
with `messages`, `tools`, and `model`, in call order:

```python
assert len(llm.requests) == 2
assert llm.requests[0].tools is not None  # the model saw the tool schemas
```

## Running out of script

When the agent makes more model calls than the script holds, the provider
raises `RuntimeError` naming the call number and the script size
(e.g. `model call #3 but the script holds only 2 turn(s)`). Size the script
for every expected turn, including the follow-up turn after tool results.

An already-set `abort_event` ends the stream with `Done(aborted=True)`
without consuming a script turn, matching real-provider abort behavior.

## ScriptedProvider vs Faker

- `FakerLLMProvider` (`novakit/llm/faker.py`) derives deterministic replies
  from the request content. Use it when the test only needs *some* plausible
  reply -- demos, smoke tests, session plumbing.
- `ScriptedProvider` ignores the request and replays exact events. Use it
  when the test must pin tool-call arguments, error paths, or multi-turn
  flows. It never changes; `FakerLLMProvider` is untouched by this module.

`count_tokens` uses the shared offline `estimate_tokens_by_type` heuristic
(no network), and `chat()` collects the provider's own `chat_stream`, so
streaming and non-streaming paths share one event-building implementation.

## pytest sketch

```python
import pytest

from novakit import Agent, AgentConfig, AgentOptions
from novakit.events import AgentEvent
from novakit.testing import ScriptedProvider, Turn


@pytest.mark.asyncio
async def test_tool_round_trip():
    llm = ScriptedProvider(
        [
            Turn.tool_call("read", {"filePath": "a.txt"}),
            Turn.text("done"),
        ]
    )
    agent = Agent(
        AgentConfig(model="test", max_iterations=3),
        llm,
        options=AgentOptions(tools=registry),
    )
    frames = [frame async for frame in agent.chat_stream("please read a.txt")]
    assert frames[-1][0] is AgentEvent.DONE
    assert frames[-1][1]["content"] == "done"
    assert len(llm.requests) == 2
```

## API reference

::: novakit.testing.Turn
::: novakit.testing.ScriptedRequest
::: novakit.testing.ScriptedProvider
