"""21 One-shot runs: Agent.run() and Conversation, offline.

What you'll learn:
- Collect one answer with run() instead of consuming chat_stream frames
- Read text, session_id, stop_reason, usage, tool_calls, and cost
- Reuse result.session_id for a follow-up turn in the same session
- Keep the session in a Conversation across run() and stream()

Run:
    python examples/21_run_api.py
"""

from __future__ import annotations

import asyncio

from novakit import Agent, AgentConfig, AgentOptions
from novakit.events import AgentEvent
from novakit.llm import ToolResult
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


@tool(name="get_time", description="Return the current time as a fixed string.")
async def get_time() -> ToolResult:
    """Return canned content so the example stays offline."""
    return ToolResult(content="12:00")


async def main() -> None:
    # Prepare data: the script fixes the model's behavior turn by turn --
    # first it calls the get_time tool, then it answers, then it answers
    # the follow-up, then two Conversation turns.
    llm = ScriptedProvider(
        [
            Turn.tool_call("get_time", {}),
            Turn.text("The time is 12:00."),
            Turn.text("It is noon UTC."),
            Turn.text("Noted, still 12:00."),
            Turn.text("Anything else?"),
        ]
    )
    registry = ToolRegistry()
    registry.register(get_time)
    agent = Agent(
        AgentConfig(model="test", max_iterations=4),
        llm,
        options=AgentOptions(tools=registry),
    )

    # Call SDK: one question, one collected result -- no frame loop needed.
    # The first model turn calls the tool, the second answers from it.
    result = await agent.run("What time is it?")
    print(f"answer: {result.text}")
    print(f"stop reason: {result.stop_reason}")
    print(f"session: {result.session_id}")
    print(f"usage: {result.usage}")
    print(f"cost without a price table: {result.cost}")
    for call in result.tool_calls:
        print(f"tool call: {call.name}({call.arguments}) -> {call.content}")

    # Call SDK: pass the session back for a follow-up in the same chat.
    follow_up = await agent.run(
        "Is that morning or afternoon?", session_id=result.session_id
    )
    print(f"follow-up: {follow_up.text}")
    print(f"same session: {follow_up.session_id == result.session_id}")

    # Call SDK: a Conversation remembers the session so turns stay short.
    # run() collects the answer; stream() re-yields frames untouched.
    chat = agent.conversation()
    first = await chat.run("Remember this time for me.")
    print(f"conversation turn 1: {first.text} (session {chat.session_id})")
    async for event, payload in chat.stream("Anything else?"):
        if event is AgentEvent.TEXT_DELTA:
            print(payload, end="", flush=True)
        elif event is AgentEvent.DONE:
            print(f"\n[DONE reason={payload.get('reason')}]")
    print(f"conversation session: {chat.session_id == first.session_id}")


if __name__ == "__main__":
    asyncio.run(main())
