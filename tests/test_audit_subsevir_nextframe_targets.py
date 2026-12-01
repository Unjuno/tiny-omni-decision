from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_subsevir_nextframe_targets import paired_group_bootstrap


def test_group_bootstrap_is_paired_and_deterministic() -> None:
    persistence = {"g1": [1.0, 1.0], "g2": [2.0], "g3": [3.0, 3.0]}
    extrapolation = {"g1": [0.0, 0.0], "g2": [1.0], "g3": [2.0, 2.0]}

    first = paired_group_bootstrap(persistence, extrapolation, seed=17, replicates=300)
    second = paired_group_bootstrap(persistence, extrapolation, seed=17, replicates=300)

    assert first == second
    assert first["group_count"] == 3
    assert first["mean_delta"] == pytest.approx(-1.0)
    assert first["ci95_low"] == pytest.approx(-1.0)
    assert first["ci95_high"] == pytest.approx(-1.0)


def test_group_bootstrap_rejects_unpaired_or_empty_groups() -> None:
    with pytest.raises(ValueError, match="same nonempty"):
        paired_group_bootstrap({"g1": [1.0]}, {"g2": [1.0]}, seed=17, replicates=10)

    with pytest.raises(ValueError, match="same nonempty"):
        paired_group_bootstrap({}, {}, seed=17, replicates=10)
