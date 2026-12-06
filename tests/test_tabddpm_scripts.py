"""Every TabDDPM benchmark script must use the protocol's training budget."""

import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import protocol  # noqa: E402

SCRIPTS = sorted((BENCHMARKS / "examples" / "tabddpm").glob("run_tabddpm_*.py"))


def test_all_five_datasets_have_a_script():
    assert len(SCRIPTS) == 5


def test_protocol_budget_is_above_the_old_2000_steps():
    assert protocol.TABDDPM_STEPS > 2000


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_script_uses_the_protocol_budget(script):
    text = script.read_text()
    assert "steps=TABDDPM_STEPS" in text
    assert "steps=2000" not in text
