from copy import deepcopy

import pytest


def module():
    from scripts import native_training_readiness
    return native_training_readiness


def test_state_key_preserves_content_and_normalizes_json_order():
    key = module().state_key
    assert key('{"x":1,"y":2}') == key('{"y":2, "x":1}')
    assert key('plain observation') == key('plain   observation')
    assert key('plain observation') != key('other observation')
    assert key('{"x":1}') != key('{"x":2}')


def test_attribute_signature_is_separate_from_media_identity():
    key = module().state_key
    image = {'color': 'red', 'shape': 'cube', 'texture': 'metal', 'count': 2}
    text = '{"shape":"cube","color":"red","texture":"metal","count":"2"}'
    assert key(image) == key(text)
    result = module().overlaps({'train': {key(image): {'image'}},
                                'validation': {key(text): {'image'}}})
    assert result['shared_attribute_or_state_signatures'] == 1
    assert result['does_not_by_itself_establish_media_leakage']


def test_overlap_reports_direction_without_dropping_states():
    result = module().overlaps({'train': {'a': {'text'}, 'b': {'image'}},
                                'validation': {'a': {'image'}, 'b': {'image'}, 'c': {'text'}}})
    assert result['shared_attribute_or_state_signatures'] == 2
    assert result['source_pairs'] == {'image -> image': 1, 'text -> image': 1}


def test_token_length_measurement_never_truncates_or_filters():
    calls = []

    def tokenizer(texts, **kwargs):
        calls.append(kwargs)
        return {'input_ids': [[0] * int(t) for t in texts]}

    result = module().token_lengths(tokenizer, ['38', '513', '824'])
    assert result == {'count': 3, 'max_tokens': 824, 'over_512': 2, 'over_8192': 0}
    assert all(c['truncation'] is False for c in calls)


def test_empty_length_inventory_rejected():
    with pytest.raises(ValueError):
        module().token_lengths(lambda _: None, [])


def test_verified_language_cache_and_replay_receipts_are_admitted():
    validate = module().validate_language_receipt
    receipt = dict(status='PASS_NATIVE_LANGUAGE_CACHE', phase='cache', optimizer_updates=0,
                   sealed_audit_loaded=False, quality_evaluated=False,
                   completed_states=4382, unique_states=4382,
                   completed_queries=22328, unique_queries=22328,
                   long_states=38, max_replay_abs=0.0)
    validate(receipt, 'PASS_NATIVE_LANGUAGE_CACHE', 'cache')
    validate({**receipt, 'status': 'PASS_NATIVE_LANGUAGE_REPLAY', 'phase': 'replay'},
             'PASS_NATIVE_LANGUAGE_REPLAY', 'replay')


@pytest.mark.parametrize('field,value', [
    ('long_states', 0), ('completed_queries', 1), ('max_replay_abs', 1e-6),
    ('sealed_audit_loaded', True), ('optimizer_updates', 1),
])
def test_language_receipt_fails_closed_when_coverage_or_integrity_changes(field, value):
    receipt = dict(status='PASS_NATIVE_LANGUAGE_CACHE', phase='cache', optimizer_updates=0,
                   sealed_audit_loaded=False, quality_evaluated=False,
                   completed_states=4382, unique_states=4382,
                   completed_queries=22328, unique_queries=22328,
                   long_states=38, max_replay_abs=0.0)
    receipt[field] = value
    with pytest.raises(ValueError):
        module().validate_language_receipt(receipt, 'PASS_NATIVE_LANGUAGE_CACHE', 'cache')


def test_complete_native_audio_feature_cache_and_replay_are_admitted():
    audit = module()
    corpus = dict(status='PASS_NATIVE_AUDIO_CORPUS', completed=7410,
                  cross_split_decoded_pcm_overlap=0)
    common = dict(completed_examples=7410, expected_examples=7410,
                  max_replay_abs=0.0, counts=deepcopy(audit.EXPECTED_AUDIO_COUNTS),
                  optimizer_updates=0, quality_evaluation=False,
                  sealed_audit_loaded=False, cloud_cost=0,
                  frozen_before={'speech': 'same', 'event': 'same'},
                  frozen_after={'speech': 'same', 'event': 'same'},
                  dtype='float32', attention='eager', batch_size=1,
                  versions={'torch': 'pinned'})
    cache = {**common, 'status': 'PASS_NATIVE_AUDIO_CACHE', 'phase': 'cache',
             'profile_matches': 2, 'example_order_sha256': 'order'}
    replay = {**common, 'status': 'PASS_NATIVE_AUDIO_REPLAY', 'phase': 'replay',
              'profile_matches': 0, 'example_order_sha256': 'order',
              'reference': {'sha256':
                  '02029f2935587f36b8a8deab1aa82e974b0e9d1582d074d2fede15f25ba87ae4'}}
    audit.validate_native_audio_receipts(corpus, cache, replay)


@pytest.mark.parametrize('change', ['split_overlap', 'missing_class_coverage',
                                    'replay_delta', 'different_order'])
def test_native_audio_receipts_reject_data_integrity_changes(change):
    audit = module()
    corpus = dict(status='PASS_NATIVE_AUDIO_CORPUS', completed=7410,
                  cross_split_decoded_pcm_overlap=0)
    common = dict(completed_examples=7410, expected_examples=7410,
                  max_replay_abs=0.0, counts=deepcopy(audit.EXPECTED_AUDIO_COUNTS),
                  optimizer_updates=0, quality_evaluation=False,
                  sealed_audit_loaded=False, cloud_cost=0,
                  frozen_before={'speech': 'same'}, frozen_after={'speech': 'same'},
                  dtype='float32', attention='eager', batch_size=1,
                  versions={'torch': 'pinned'})
    cache = {**common, 'status': 'PASS_NATIVE_AUDIO_CACHE', 'phase': 'cache',
             'profile_matches': 2, 'example_order_sha256': 'order'}
    replay = {**common, 'status': 'PASS_NATIVE_AUDIO_REPLAY', 'phase': 'replay',
              'profile_matches': 0, 'example_order_sha256': 'order',
              'reference': {'sha256':
                  '02029f2935587f36b8a8deab1aa82e974b0e9d1582d074d2fede15f25ba87ae4'}}
    if change == 'split_overlap':
        corpus['cross_split_decoded_pcm_overlap'] = 1
    elif change == 'missing_class_coverage':
        cache['counts']['train']['starss']['examples'] -= 1
    elif change == 'replay_delta':
        replay['max_replay_abs'] = 1e-7
    else:
        replay['example_order_sha256'] = 'different-order'
    with pytest.raises(ValueError):
        audit.validate_native_audio_receipts(corpus, cache, replay)


def _native_path_a_receipts():
    macro = {"accuracy": 0.3, "nll": 1.7}
    base_fit = dict(status="PASS_NATIVE_FIT_TRAIN", phase="train", step=2048,
                    validation_count=24346, encoder_updates=0, calibration_loaded=False,
                    sealed_audit_loaded=False, cloud_cost=0,
                    initialization="original native seed17 readout", trainable_parameters=800000,
                    total_parameters=196254874, config_sha256="shared-config",
                    selected_metrics={"macro": macro})
    corpus = dict(status="PASS_COMPLETE_NATIVE_COMMON_CORPUS", optimizer_updates=0,
                  quality_evaluation=False, calibration_loaded=False, sealed_audit_loaded=False,
                  pairs=24950, reused_pairs=22328, new_pairs=2622,
                  counts={"train": {"questions": 100580, "modality": {
                      "text": 18432, "image": 33696, "audio": 47940, "video": 512}},
                      "validation": {"questions": 24346, "modality": {
                          "text": 10732, "image": 2048, "audio": 11166, "video": 400}}})
    query_cache = dict(status="PASS_NATIVE_COMMON_QUERIES_CACHE", phase="cache",
                       completed=2622, expected=2622, optimizer_updates=0,
                       quality_evaluation=False, calibration_loaded=False,
                       sealed_audit_loaded=False, cloud_cost=0, config_sha256="queries-config")
    query_replay = dict(status="PASS_NATIVE_COMMON_QUERIES_REPLAY", phase="replay",
                        completed=2622, expected=2622, optimizer_updates=0,
                        quality_evaluation=False, calibration_loaded=False,
                        sealed_audit_loaded=False, cloud_cost=0, config_sha256="queries-config",
                        replay_max_abs=0.0, reference_sha256=(
                            module().EXPECTED_NATIVE_PATH_A_RECEIPTS["query_cache"]))
    attention = {**base_fit, "variant": "baseline", "best_step": 1792}
    lstm = {**base_fit, "variant": "lstm", "best_step": 1536}
    long_budget = dict(status="PASS_NATIVE_LONG_BUDGET_TRAIN", phase="train", step=32768,
                       best_step=8192, validation_count=24346, encoder_updates=0,
                       calibration_loaded=False, sealed_audit_loaded=False,
                       initialization="original native seed17 readout", total_parameters=196254874,
                       actual_accounting={"consumed": 262144, "unique_questions": 6656,
                                          "repeated_questions": 255488,
                                          "unique_media_assets": 3114},
                       selected_metrics={"macro": macro, "minimum_modality_accuracy": 0.19})
    return corpus, query_cache, query_replay, attention, lstm, long_budget


def test_existing_native_path_a_receipts_correct_the_stale_pre_fit_gate():
    receipts = _native_path_a_receipts()
    result = module().validate_existing_native_path_a(*receipts)
    assert result["corpus"]["train_questions"] == 100580
    assert result["corpus"]["question_candidate_pairs"] == 24950
    assert result["attention"]["best_step"] == 1792
    assert result["lstm"]["best_step"] == 1536
    assert result["long_budget_attention"]["presentations"] == 262144
    assert result["long_budget_attention"]["unique_questions"] == 6656
    assert result["long_budget_attention"]["unique_question_fraction_of_train"] < 0.067
    assert result["development_validation_was_exposed"]
    assert result["quality_result_is_not_blind_evidence"]


@pytest.mark.parametrize("receipt_index,field,value", [
    (0, "pairs", 1),
    (2, "replay_max_abs", 1e-6),
    (3, "best_step", 2048),
    (4, "sealed_audit_loaded", True),
    (5, "best_step", 32768),
])
def test_existing_native_path_a_receipts_fail_closed(receipt_index, field, value):
    from copy import deepcopy

    receipts = list(_native_path_a_receipts())
    receipts[receipt_index] = deepcopy(receipts[receipt_index])
    receipts[receipt_index][field] = value
    with pytest.raises(ValueError):
        module().validate_existing_native_path_a(*receipts)


def _native_intervention_receipts():
    support_macro = {"accuracy": 0.31836796543033163, "nll": 1.678652553084937,
                     "brier": 0.7520619447737658, "ece": 0.12634396480388474}
    full_macro = {"accuracy": 0.3875887425856237, "nll": 1.6735113805050017,
                  "brier": 0.7174324154092143, "ece": 0.13535088621677094}
    common = dict(phase="train", step=32768, validation_count=24346, encoder_updates=0,
                  sealed_audit_loaded=False, cloud_cost=0,
                  initialization="original native seed17 readout",
                  actual_accounting={"consumed": 262144, "unique_questions": 6656,
                                     "repeated_questions": 255488})
    support_fit = {**common, "status": "PASS_NATIVE_SUPPORT_TRAIN", "best_step": 4096,
                   "selected_metrics": {"macro": support_macro}}
    full_fit = {**common, "status": "PASS_NATIVE_FULL_EXTENT_TRAIN", "best_step": 12288,
                "selected_metrics": {"macro": full_macro}}
    support_report = {
        "status": "PASS_SUPPORT_EXECUTION_AND_REPLAY_AUDIT", "goal_complete": False,
        "product_promoted": False, "blind_evaluation": False,
        "comparisons": {"selected": {"control_step": 8192, "candidate_step": 4096,
                         "control": {"macro": {"accuracy": 0.37417434202153466,
                                                   "nll": 1.6302494144920978}},
                         "candidate": {"macro": support_macro}}},
        "support_events": {"event": {"replaced_unique": 292}},
        "research_retention": {"retain_for_further_research": False},
    }
    full_report = {
        "status": "PASS_FULL_EXTENT_EXECUTION_AND_REPLAY_AUDIT", "goal_complete": False,
        "product_promoted": False, "blind_evaluation": False,
        "comparisons": {"selected": {"control_step": 8192, "candidate_step": 12288,
                                       "candidate": {"macro": full_macro}}},
        "retention": {"retain_for_research": False,
                      "modality_accuracy_deltas": {"audio": -0.030958707322078616},
                      "checks": {"mean_visual_accuracy_improves": True}},
    }
    return support_fit, full_fit, support_report, full_report


def test_existing_data_interventions_reconcile_run_receipts_and_reported_metrics():
    result = module().validate_existing_native_data_interventions(
        *_native_intervention_receipts())
    assert result["positive_support"]["unique_positive_question_replacements"] == 292
    assert result["positive_support"]["macro_nll"] > result["positive_support"][
        "control_macro_nll"]
    assert result["positive_support"]["research_retained"] is False
    assert result["full_field_of_view"]["visual_accuracy_improves"] is True
    assert result["full_field_of_view"]["audio_accuracy_delta"] < -0.02


def test_existing_data_interventions_reject_report_receipt_mismatch():
    from copy import deepcopy

    receipts = list(_native_intervention_receipts())
    receipts[2] = deepcopy(receipts[2])
    receipts[2]["comparisons"]["selected"]["candidate"]["macro"]["accuracy"] = 0.9
    with pytest.raises(ValueError):
        module().validate_existing_native_data_interventions(*receipts)
