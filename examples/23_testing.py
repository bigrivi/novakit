"""23 Testing with ScriptedProvider: deterministic model turns, offline.

What you'll learn:
- Script model replies with Turn.text / Turn.tool_call / Turn.error /
  Turn.reasoning_then_text instead of depending on prompt wording
- Run a real Agent with one tool so the first model turn calls it and
  the second turn answers from the tool result
- Inspect ScriptedProvider.requests to see what the model was asked each turn

Run:
    python examples/23_testing.py
"""

from __future__ import annotations

import asyncio

from novakit import Agent, AgentConfig, AgentOptions
from novakit.events import AgentEvent
from novakit.llm import ToolResult
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


@tool(
    name="read",
    description="Read a UTF-8 text file.",
    parameters={
        "type": "object",
        "properties": {"filePath": {"type": "string"}},
        "required": ["filePath"],
    },
)
async def read(filePath: str = "") -> ToolResult:
    """Return canned content so the example stays offline."""
    return ToolResult(content=f"contents of {filePath}")


async def main() -> None:
    # Prepare data: the script fixes the model's behavior turn by turn --
    # first it calls the read tool, then it answers from the tool result.
    llm = ScriptedProvider(
        [
            Turn.tool_call("read", {"filePath": "a.txt"}),
            Turn.text("done"),
        ]
    )
    registry = ToolRegistry()
    registry.register(read)
    agent = Agent(
        AgentConfig(model="test", max_iterations=3),
        llm,
        options=AgentOptions(tools=registry),
    )

    # Call SDK: the agent runs a real tool round-trip; the frames show the
    # tool call pairing with its result before the final answer.
    async for event, payload in agent.chat_stream("please read a.txt"):
        if event is AgentEvent.TOOL_CALL:
            print(f"tool call: {payload.name} {payload.arguments}")
        elif event is AgentEvent.TOOL_RESULT:
            print(f"tool result: {payload['result'].content}")
        elif event is AgentEvent.DONE:
            print(f"final answer: {payload['content']}")

    # Inspect the script: one recorded request per model call, in order.
    print(f"model calls: {len(llm.requests)}")
    for index, request in enumerate(llm.requests):
        offered = [t.get("function", t).get("name") for t in request.tools or []]
        print(f"request {index}: model={request.model} tools={offered}")

    # Point out the contract: using up the script raises a clear error
    # naming the call number and the script size.
    print("script turns consumed: 2 of 2 (a third call would raise)")


if __name__ == "__main__":
    asyncio.run(main())
