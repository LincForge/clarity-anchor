"""Tests for clarity_anchor.run_v2 helpers and summary rendering."""
from __future__ import annotations

import numpy as np

from clarity_anchor import run_v2


def test_contract_clean_json_helper_converts_numpy_and_strips_series():
    """[contract] _clean converts numpy types to plain Python primitives and strips nondeterministic/large keys."""
    raw = {
        "a": np.float64(1.5),
        "b": np.int64(7),
        "c": np.array([1.0, 2.0]),
        "series": {"huge": np.zeros(100)},
        "wall_s": 12.34,
        "nested": [{"x": np.float32(2.0), "wall_s": 0.5}],
    }
    out = run_v2._clean(raw)
    assert out == {"a": 1.5, "b": 7, "c": [1.0, 2.0], "nested": [{"x": 2.0}]}
    assert isinstance(out["a"], float) and isinstance(out["b"], int)


def test_contract_write_summary_v2_renders_markdown_to_custom_path(tmp_path):
    """[contract] write_summary_v2 writes valid markdown with all four v2 sections without crashing."""
    dest = tmp_path / "summary_v2.md"
    written = run_v2.write_summary_v2(out_path=dest)
    assert written == dest
    text = dest.read_text()
    assert "# Clarity-Anchor v2 Physics Upgrade Summary" in text
    assert "## 1. Bug #1 Fix" in text
    assert "## 2. Solar Activity Sweep" in text
    assert "## 3. Gauge Pumping Depression Sensitivity" in text
    assert "## 4. Bug #2 Fix" in text
