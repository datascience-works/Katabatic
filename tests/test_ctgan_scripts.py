"""Every CTGAN benchmark script must apply the protocol's generator-step floor."""

import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import protocol  # noqa: E402

SCRIPTS = sorted((BENCHMARKS / "examples" / "ctgan").glob("run_ctgan_*.py"))


def test_all_five_datasets_have_a_script():
    assert len(SCRIPTS) == 5


def test_protocol_floor_is_above_the_smallest_dataset_budget():
    # car at 100 epochs, batch 512 and 1,382 rows trains for only 200 steps
    assert protocol.MIN_GENERATOR_STEPS > 200


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_script_passes_and_records_the_floor(script):
    text = script.read_text()
    assert "min_total_steps=MIN_GENERATOR_STEPS" in text
    if "model_settings" in text:  # recorded in the run metadata when given
        assert '"min_total_steps": MIN_GENERATOR_STEPS' in text
