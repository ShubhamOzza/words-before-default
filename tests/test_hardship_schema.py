import json

from wbd.features.hardship_schema import HARDSHIP_TYPES, build_batch_prompt, normalize, parse_response


def test_prompt_contains_ids_and_truncates():
    p = build_batch_prompt([("A1", "word " * 1000), ("B2", "short text")], max_words=50)
    assert "### id: A1" in p and "### id: B2" in p
    assert p.count("word") < 100


def test_parse_and_normalize_coerces_off_schema_values():
    raw = json.dumps([{
        "id": 1, "hardship_type": "Job_Loss", "duration": "forever", "ability_to_pay": "none",
        "intent_to_pay": "wants_to_pay", "requested_remedy": "payment_plan",
        "vulnerability": ["military", "made_up"], "reg_f_concern": "excessive_calls",
        "distress": "HIGH", "evidence": "I lost my job",
    }])
    [r] = parse_response("```json\n" + raw + "\n```")
    assert r["id"] == "1"
    assert r["hardship_type"] == "job_loss"
    assert r["duration"] == "unclear"
    assert r["vulnerability"] == ["military"]
    assert r["reg_f_concern"] == ["excessive_calls"]
    assert r["distress"] == "high"


def test_parse_extracts_json_wrapped_in_prose():
    [r] = parse_response('Here is the label:\n{"id": "7", "hardship_type": "medical"}\nHope this helps.')
    assert r["id"] == "7" and r["hardship_type"] == "medical"


def test_parse_raises_when_no_json():
    import pytest
    with pytest.raises(json.JSONDecodeError):
        parse_response("sorry, I cannot help with that")


def test_duration_consistency_rules():
    assert normalize({"hardship_type": "dispute", "duration": "temporary"})["duration"] == "not_applicable"
    assert normalize({"hardship_type": "medical", "duration": "not_applicable"})["duration"] == "unclear"
    assert normalize({"hardship_type": "job_loss", "duration": "temporary"})["duration"] == "temporary"


def test_v1_ability_none_is_not_accepted():
    # v1 "none" was ambiguous; v2 only accepts cannot_pay
    assert normalize({"ability_to_pay": "none"})["ability_to_pay"] == "unclear"
    assert normalize({"ability_to_pay": "cannot_pay"})["ability_to_pay"] == "cannot_pay"


def test_prompt_examples_are_valid_schema():
    import re
    from wbd.features.hardship_schema import PROMPT
    for blob in re.findall(r"-> (\{.*?\})", PROMPT, flags=re.S):
        rec = json.loads(blob)
        assert normalize(rec) == {**rec, "vulnerability": sorted(rec["vulnerability"]),
                                  "reg_f_concern": sorted(rec["reg_f_concern"])}


def test_unknown_hardship_falls_back_to_other():
    assert normalize({"hardship_type": "alien abduction"})["hardship_type"] == "other"
    assert "other" in HARDSHIP_TYPES
