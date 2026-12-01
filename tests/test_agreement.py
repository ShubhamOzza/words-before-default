import json

from wbd.labeling.agreement import compare, load


def _write(tmp_path, name, recs):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return p


REC = {"hardship_type": "job_loss", "duration": "temporary", "ability_to_pay": "partial",
       "intent_to_pay": "wants_to_pay", "requested_remedy": "payment_plan", "vulnerability": [],
       "reg_f_concern": ["excessive_calls"], "distress": "high", "evidence": ""}


def test_identical_sets_agree_fully(tmp_path):
    recs = [{**REC, "id": "1"}, {**REC, "id": "2", "hardship_type": "dispute", "reg_f_concern": []}]
    a = load(_write(tmp_path, "a.jsonl", recs))
    r = compare(a, a)
    assert r["n"] == 2 and r["hardship_type"]["accuracy"] == 1.0
    assert r["reg_f_concern"]["f1"] == 1.0


def test_v1_ability_none_maps_to_cannot_pay_and_lists_partially_match(tmp_path):
    ref = load(_write(tmp_path, "r.jsonl", [{**REC, "id": "1", "ability_to_pay": "cannot_pay",
                                              "reg_f_concern": ["excessive_calls", "third_party_contact"]}]))
    cand = load(_write(tmp_path, "c.jsonl", [{**REC, "id": "1", "ability_to_pay": "none"}]))
    r = compare(ref, cand)
    assert r["ability_to_pay"]["accuracy"] == 1.0
    assert r["reg_f_concern"]["precision"] == 1.0 and r["reg_f_concern"]["recall"] == 0.5


def test_merge_records_dedupes_and_rejects_mixed_runs():
    import pytest
    from wbd.labeling.merge_labels import merge_records
    base = {"hardship_type": "none", "duration": "unclear", "ability_to_pay": "unclear", "intent_to_pay": "unclear",
            "requested_remedy": "none", "vulnerability": [], "reg_f_concern": [], "distress": "low",
            "evidence": "", "model": "m", "prompt_sha": "a"}
    df = merge_records([[{**base, "id": 1}], [{**base, "id": "1", "distress": "high"}, {**base, "id": 2}]])
    assert sorted(df["id"]) == ["1", "2"] and df.set_index("id").loc["1", "distress"] == "low"
    assert df.set_index("id").loc["1", "duration"] == "not_applicable"     # schema rules re-applied
    with pytest.raises(ValueError):
        merge_records([[{**base, "id": 1}], [{**base, "id": 2, "prompt_sha": "b"}]])
