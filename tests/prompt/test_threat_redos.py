"""B14 regression: threat scanning must stay fast on adversarial input."""

from __future__ import annotations

import subprocess
import sys

import pytest

from novakit.prompt.threat_patterns import has_threats, scan_text

SCAN_CHILD = (
    "import sys, time\n"
    "from novakit.prompt.threat_patterns import has_threats, scan_text\n"
    "text = sys.argv[1] * int(sys.argv[2])\n"
    "t0 = time.perf_counter(); found = has_threats(text); d1 = time.perf_counter() - t0\n"
    "t0 = time.perf_counter(); hits = scan_text(text); d2 = time.perf_counter() - t0\n"
    "print(f'{d1:.3f} {d2:.3f} {found} {len(hits)}')\n"
    "assert d1 < 0.5 and d2 < 0.5, f'too slow: {d1:.3f}s {d2:.3f}s'\n"
)


@pytest.mark.parametrize(
    ("unit", "count"),
    [
        ("curl --data ", 5000),
        ("curl ", 50000),
        ("a", 1_000_000),
    ],
)
def test_scan_time_budget(unit: str, count: int) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", SCAN_CHILD, unit, str(count)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("curl -X POST --data api_key=123", True),
        ("wget --data token=xyz", True),
        ("fetch --data secret=1", True),
        ("curl --data foo=bar", False),
        ('curl --data "secret=1"', False),
        ("curl https://example.com", False),
    ],
)
def test_exfiltration_hit_behavior_preserved(text: str, expected: bool) -> None:
    assert has_threats(text, ["exfiltration"]) is expected
    assert bool(scan_text(text, ["exfiltration"])) is expected


def test_bounded_text_truncates_overlong_input() -> None:
    from novakit.prompt.threat_patterns import MAX_SCAN_CHARS

    oversized = "y" * 3000 + " clean words " * 30000
    assert len(oversized) > MAX_SCAN_CHARS
    assert scan_text(oversized) == []
    assert has_threats(oversized) is False
