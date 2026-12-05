"""22 Tool authoring: inferred schemas, validation, timeouts, approvals.

What you'll learn:
- Write a tool as a plain function: the ``@tool`` decorator infers the
  model-facing JSON Schema from type annotations and the ``Args:`` section
- What the executor does with bad calls: missing required arguments fail
  with a message, unknown arguments are ignored, slow tools time out
- Gate a tool behind approvals with one flag: ``requires_approval=True``

Run:
    python examples/22_tool_authoring.py
"""

from __future__ import annotations

import asyncio
import json

from novakit import Agent, AgentConfig, AgentOptions
from novakit.agent import AgentPorts
from novakit.events import AgentEvent
from novakit.session import InMemorySession
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import InMemoryApprovalManager, ToolRegistry, tool


@tool(description="Greet someone by name.")
def greet(name: str, punct: str = "!") -> str:
    """Greet someone by name.

    Args:
        name: Who to greet.
        punct: Punctuation to end the greeting with.
    """
    return f"hello {name}{punct}"


async def slow(seconds: float = 5.0) -> str:
    """Sleep, then answer (used to demo timeouts)."""
    await asyncio.sleep(seconds)
    return "slowly done"


@tool(description="Deploy the demo app.", requires_approval=True)
def deploy(env: str = "prod") -> str:
    """Deploy the demo app.

    Args:
        env: Target environment.
    """
    return f"deployed to {env}"


def show_schema(registry: ToolRegistry) -> None:
    """Print the inferred schema the model sees for ``greet``."""
    for entry in registry.get_schema():
        function = entry["function"]
        if function["name"] == "greet":
            print(f"inferred schema: {json.dumps(function['parameters'])}")


async def run_scripted(
    registry: ToolRegistry,
    turns: list,
    label: str,
    manager: InMemoryApprovalManager | None = None,
) -> None:
    """Run one Faker-free agent turn and print its tool result."""
    agent = Agent(
        AgentConfig(model="demo", provider="demo", max_iterations=5),
        ScriptedProvider(turns),
        options=AgentOptions(
            session=InMemorySession(),
            tools=registry,
            ports=AgentPorts(approval=manager) if manager else None,
        ),
    )
    async for event, payload in agent.chat_stream(label):
        if event is AgentEvent.APPROVAL_REQUIRED:
            approved = agent.resolve_approval(payload["id"], True)
            print(f"  approval {payload['id']}: approved={approved}")
        elif event is AgentEvent.TOOL_RESULT:
            result = payload["result"]
            print(f"  tool result: success={result.success} content={result.content!r}")


async def main() -> None:
    """Demo the authoring helpers in order: schema, checks, gate."""
    print("== 22 tool authoring ==")

    # 1) Configure: register the tools; greet's schema is inferred,
    # slow gets a timeout, deploy asks for approval before running.
    registry = ToolRegistry()
    registry.register(greet)
    registry.register_direct(
        name="slow",
        description="Sleep, then answer.",
        func=slow,
        params_schema={
            "type": "object",
            "properties": {"seconds": {"type": "number"}},
            "required": [],
        },
        timeout=0.05,
    )
    registry.register(deploy)
    print("registered tools (inferred schema needs no parameters=):")
    show_schema(registry)

    # 2) Run: the model forgets the required argument, so the call fails
    # before the function ever runs.
    print("- missing required argument (function never runs):")
    await run_scripted(
        registry,
        [Turn.tool_call("greet", {}), Turn.text("noted")],
        "greet someone",
    )

    # 3) Run: an extra argument the function does not declare is ignored
    # instead of raising TypeError.
    print("- unknown argument (ignored, the call still succeeds):")
    await run_scripted(
        registry,
        [Turn.tool_call("greet", {"name": "Ada", "bogus": 1}), Turn.text("done")],
        "greet Ada",
    )

    # 4) Run: the tool sleeps longer than its timeout, so the executor
    # fails the call while keeping the terminal result pairing intact.
    print("- timeout (slow tool, 0.05s budget):")
    await run_scripted(
        registry,
        [Turn.tool_call("slow", {}), Turn.text("done")],
        "take it slow",
    )

    # 5) Run: deploy asks for approval first; approving lets it run.
    print("- requires_approval (approve once, the tool runs):")
    await run_scripted(
        registry,
        [Turn.tool_call("deploy", {"env": "staging"}), Turn.text("done")],
        "deploy it",
        manager=InMemoryApprovalManager(),
    )
    print("22 tool authoring: done")


if __name__ == "__main__":
    asyncio.run(main())
