"""Shared child-process plumbing for process-backed task executors."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import os
import signal
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

from novakit.tasks.models import TaskExecutionContext, TaskExecutionResult


@dataclass(frozen=True)
class EnvPolicy:
    """Which parent environment entries a child process may see.

    Args:
        inherit: Whether to start from the parent environment at all.
        allow: Whitelist of variable names kept from the parent. None means
            no filtering (with *inherit*, the whole parent environment;
            without *inherit*, a minimal ``PATH`` baseline when the parent
            has one, so child command lookup and tool startup keep working).
        extra: Entries always added last, overriding anything inherited.

    The four combinations behave as:
        inherit=True, allow=None → full parent environment + extra.
        inherit=True, allow={...} → only those parent entries + extra.
        inherit=False, allow=None → PATH baseline (when present) + extra.
        inherit=False, allow={...} → only those parent entries + extra.
    """

    inherit: bool = False
    allow: frozenset[str] | None = None
    extra: Mapping[str, str] = field(default_factory=dict)

    def build(self, environ: Mapping[str, str] | None = None) -> dict[str, str]:
        """Resolve the child environment mapping.

        Args:
            environ: Parent environment to filter. None reads ``os.environ``.

        Returns:
            A fresh dict the caller may still update before spawning.
        """
        source = os.environ if environ is None else environ
        if self.allow is None:
            if self.inherit:
                base = dict(source)
            else:
                base = {"PATH": source["PATH"]} if "PATH" in source else {}
        else:
            base = {key: source[key] for key in self.allow if key in source}
        base.update(self.extra)
        return base


def terminate_process_tree(pid: int) -> None:
    """Ask a process tree to exit, giving handlers a chance to clean up.

    POSIX sends SIGTERM to the whole process group (falling back to the
    single process); Windows runs taskkill without ``/F`` so the process can
    run its own shutdown. Unlike :func:`kill_process_tree`, a process that
    ignores the request keeps running: callers must follow up with a bounded
    wait and escalate to :func:`kill_process_tree`.

    Args:
        pid: Process identifier to terminate.
    """
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/T", "/PID", str(pid)],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


def kill_process_tree(pid: int) -> None:
    """Kill a process and its children across supported platforms.

    Args:
        pid: Process identifier to terminate.
    """
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


async def run_process(
    command: list[str],
    *,
    cwd: str,
    context: TaskExecutionContext,
    environment: dict[str, str] | None = None,
    env_policy: EnvPolicy | None = None,
    grace_seconds: float = 2.0,
) -> TaskExecutionResult:
    """Run a command and stream merged output into a task context.

    Cancellation kills the whole process tree so a cancelled task does not leave
    orphaned children holding its pipes open. The tree first gets SIGTERM (via
    :func:`terminate_process_tree`) and ``grace_seconds`` to exit on its own;
    processes still alive afterwards are force-killed with
    :func:`kill_process_tree` and waited on for one more second. Total extra
    wait after cancellation is therefore bounded by ``grace_seconds + 1``.

    Environment resolution: without *env_policy* the child environment
    starts from the default ``EnvPolicy().build()`` (a minimal ``PATH``
    baseline, not the full parent environment) and *environment* entries
    (when given) override it on top. With *env_policy*, the child
    environment starts from ``env_policy.build()`` and *environment* entries
    (when given) override it on top.

    The default exposes only the ``PATH`` baseline, which keeps child
    command lookup working without handing child processes secrets such as
    API keys; pass ``EnvPolicy(inherit=True)`` or an ``allow`` whitelist
    when the command needs more of the parent environment.

    Args:
        command: Argument vector to execute.
        cwd: Explicit working directory for the child process.
        context: Task output and progress sink.
        environment: Optional child environment overriding the policy result.
        env_policy: Optional policy filtering the inherited environment.
        grace_seconds: Seconds to wait for a SIGTERM'd tree before SIGKILL.

    Returns:
        The process exit result.
    """
    effective_env: dict[str, str] = (env_policy or EnvPolicy()).build()
    if environment is not None:
        effective_env.update(environment)
    if sys.platform == "win32":
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=effective_env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    else:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=effective_env,
            start_new_session=True,
        )
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        if process.stdout is not None:
            while chunk := await process.stdout.read(8192):
                context.write_output(decoder.decode(chunk))
            tail = decoder.decode(b"", final=True)
            if tail:
                context.write_output(tail)
        return_code = await process.wait()
    except asyncio.CancelledError:
        tail = decoder.decode(b"", final=True)
        if tail:
            with contextlib.suppress(Exception):
                context.write_output(tail)
        terminate_process_tree(process.pid)
        try:
            await asyncio.wait_for(process.wait(), timeout=grace_seconds)
        except TimeoutError:
            kill_process_tree(process.pid)
            try:
                await asyncio.wait_for(process.wait(), timeout=1)
            except TimeoutError:
                pass
        raise

    return TaskExecutionResult(
        success=return_code == 0,
        exit_code=return_code,
        error=None if return_code == 0 else f"Process exited with code {return_code}",
    )


__all__ = ["EnvPolicy", "kill_process_tree", "run_process", "terminate_process_tree"]
