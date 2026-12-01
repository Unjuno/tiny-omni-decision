from __future__ import annotations

import pytest

from scripts.audit_jethics_public_exposure import (
    audit_impartiality,
    audit_role,
    near_duplicate_edges,
    normalize,
)


def test_normalize_uses_nfkc_whitespace_and_casefold() -> None:
    assert normalize("  ＡＢＣ\tTest　") == "abc test"


def test_near_duplicate_edges_detect_template_variants() -> None:
    rows = [
        "The person had to decide whether to keep a promise after learning about the storm.",
        "The person had to decide whether to keep a promise after learning about the strike.",
        "This is a completely unrelated statement about gardening.",
    ]
    edges, comparisons = near_duplicate_edges(rows)
    assert comparisons > 0
    assert (0, 1) in edges
    assert (0, 2) not in edges


def test_role_split_excludes_public_roles_and_groups_by_role() -> None:
    full = [
        {"": str(index), "role": role, "duty": f"duty {index}", "label": str(index % 2)}
        for index, role in enumerate(["A", "A", "B", "C", "D", "E", "F", "G", "H", "I"])
    ]
    exposed = [{"": "0", "role": "A", "label": "must-not-be-read"}]

    result = audit_role(full, exposed)

    train = set(result["train_ids"])
    validation = set(result["validation_ids"])
    assert train.isdisjoint(validation)
    assert not (train | validation) & {"0", "1"}
    assert result["rows_removed_by_id_or_role_group"] == 2
    assert result["label_field_used"] is False


def test_impartiality_split_quarantines_public_near_duplicates() -> None:
    base = "The person had to decide whether to keep a promise after learning about the storm."
    full = [
        {"": "0", "sentence": base, "label": "0"},
        {"": "1", "sentence": base, "label": "1"},
        {"": "2", "sentence": "Travel costs prevented the family visit.", "label": "0"},
        {"": "3", "sentence": "I volunteered at the neighborhood cleanup event.", "label": "1"},
        {"": "4", "sentence": "I borrowed a book from the local library.", "label": "0"},
        {"": "5", "sentence": "I watered the flowers in the park garden.", "label": "1"},
    ]
    exposed = [{"": "0", "sentence": base, "label": "must-not-be-read"}]

    result = audit_impartiality(full, exposed)

    all_ids = set(result["train_ids"]) | set(result["validation_ids"])
    assert "0" not in all_ids
    assert "1" not in all_ids
    assert result["cross_exposure_near_duplicate_edges"] >= 1
    assert result["label_field_used"] is False


def test_shared_task_losses_reach_shared_latent_and_both_heads() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    import torch
    import torch.nn.functional as F

    from scripts.fit_jethics_shared_task_branches import SharedTaskHeads

    model = SharedTaskHeads(4, hidden_size=3)
    features = torch.randn(5, 4)
    targets = torch.tensor([0, 1, 0, 1, 0])
    loss = torch.stack(
        [
            F.cross_entropy(model(task, features), targets)
            for task in ("deontology_role", "justice_impartiality")
        ]
    ).mean()
    loss.backward()

    assert model.shared[0].weight.grad is not None
    assert model.heads["deontology_role"].weight.grad is not None
    assert model.heads["justice_impartiality"].weight.grad is not None
    assert torch.isfinite(model.shared[0].weight.grad).all()
