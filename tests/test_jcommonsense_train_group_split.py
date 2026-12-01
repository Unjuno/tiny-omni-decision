import pytest

from scripts.audit_jcommonsense_morality_data import Example
from scripts.make_jcommonsense_train_group_split import make_grouped_split


def ex(text: str, label: int) -> Example:
    return {"text": text, "label": label}


def test_split_is_deterministic_pair_atomic_and_text_disjoint() -> None:
    examples = [
        ex("red light requires stop", 1),
        ex("red light requires go", 0),
        ex("a bird sings", 0),
        ex("a child reads", 1),
        ex("a worker helps", 0),
        ex("a worker harms", 1),
        ex("extra singleton", 0),
    ]
    first = make_grouped_split(examples, seed=17, validation_fraction=0.4)
    second = make_grouped_split(examples, seed=17, validation_fraction=0.4)
    assert first == second
    validation = set(first["validation_indices"])
    for start in range(0, len(examples) - 1, 2):
        assert (start in validation) == (start + 1 in validation)
    assert first["summary"]["exact_text_cross_split_overlap"] == 0
    assert first["summary"]["official_dev_used"] is False
    assert first["summary"]["official_test_used"] is False


def test_repeated_pair_template_candidates_stay_in_same_group() -> None:
    prefix = "マラソン大会の給水所でペットボトルに"
    examples = [
        ex(prefix + "水を置く", 0),
        ex(prefix + "ガソリンを置く", 1),
        ex(prefix + "麦茶を置く", 0),
        ex(prefix + "漂白剤を置く", 1),
        ex("全く別の文を読む", 0),
        ex("別の本を破る", 1),
    ]
    result = make_grouped_split(examples, seed=0, validation_fraction=0.5)
    validation = set(result["validation_indices"])
    assert all((index in validation) == (0 in validation) for index in range(4))


def test_rejects_invalid_validation_fraction() -> None:
    with pytest.raises(ValueError, match="validation_fraction"):
        make_grouped_split(
            [ex("a", 0), ex("b", 1), ex("c", 0), ex("d", 1)],
            validation_fraction=0.9,
        )
