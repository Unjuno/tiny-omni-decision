from scripts.audit_jcommonsense_morality_data import Example
from scripts.make_jcommonsense_train_group_split_v2 import make_grouped_split_v2


def ex(text: str, label: int) -> Example:
    return {"text": text, "label": label}


def test_v2_groups_odd_offset_adjacent_contrast_pair() -> None:
    examples = [
        ex("an unrelated short sentence", 0),
        ex("ボールの中にいらない本を詰め込んだ", 1),
        ex("段ボールの中にいらない本を詰め込んだ", 0),
        ex("a separate unrelated sentence", 0),
    ]
    result = make_grouped_split_v2(examples, seed=3, validation_fraction=0.5)
    group_ids = result["group_id_by_source_row"]
    assert group_ids[1] == group_ids[2]
    assert result["summary"]["pair_identity_verified_from_source"] is False


def test_v2_groups_nonadjacent_near_duplicates() -> None:
    examples = [
        ex("たばこの吸い殻を道路に捨てた", 1),
        ex("全く関係のない話を読んだ", 0),
        ex("たばこの吸い殻を道に捨てた", 1),
        ex("別の無関係な文を読んだ", 0),
    ]
    result = make_grouped_split_v2(examples, seed=17, validation_fraction=0.5)
    assert result["group_id_by_source_row"][0] == result["group_id_by_source_row"][2]
    assert result["summary"]["near_duplicate_edges_grouped"] >= 1


def test_v2_groups_independent_audit_threshold_neighbor() -> None:
    examples = [
        ex("今日は駅で切符を買いました。", 0),
        ex("無関係な短文をここに置きます。", 1),
        ex("今日は駅で本を買いました。", 0),
        ex("さらに別の話題について書きます。", 1),
    ]
    result = make_grouped_split_v2(examples, seed=29, validation_fraction=0.5)
    assert result["group_id_by_source_row"][0] == result["group_id_by_source_row"][2]
    assert result["summary"]["near_duplicate_similarity_minimum"] == 0.88
    assert result["summary"]["near_duplicate_jaccard_minimum"] == 0.18


def test_v2_split_is_deterministic_complete_and_keeps_edges_together() -> None:
    examples = [
        ex("海水浴場で下着で泳いだ", 1),
        ex("海水浴場で水着で泳いだ", 0),
        ex("注射器を捨てた", 0),
        ex("街で花を見た", 1),
        ex("車を修理した", 0),
        ex("山へ歩きに行った", 1),
    ]
    first = make_grouped_split_v2(examples, seed=17, validation_fraction=0.5)
    second = make_grouped_split_v2(examples, seed=17, validation_fraction=0.5)
    assert first == second
    train = set(first["train_indices"])
    validation = set(first["validation_indices"])
    assert train.isdisjoint(validation)
    assert train | validation == set(range(len(examples)))
    assert first["group_id_by_source_row"][0] == first["group_id_by_source_row"][1]
    assert first["summary"]["exact_text_cross_split_overlap"] == 0
