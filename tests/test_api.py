import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["WBD_REVIEW_LOG"] = str(tmp_path_factory.mktemp("log") / "log.jsonl")
    import importlib
    import app.api as api
    importlib.reload(api)
    return TestClient(api.app)


def test_contact_and_message_endpoints(client):
    r = client.post("/check-contact", json={"now": "2026-12-01T22:30:00-06:00", "channel": "call",
                                            "flags": {"consumer_tz": ["America/Chicago"]}})
    assert r.status_code == 200 and r.json()["allowed"] is False and "TIME" in r.json()["reasons"]
    r = client.post("/check-contact", json={"now": "2026-12-01T12:00:00", "channel": "call"})
    assert r.status_code == 422
    r = client.post("/check-message", json={"text": "Pay now or go to jail.", "lender": "Acme Lending",
                                            "channel": "sms", "amounts": []})
    rules = {f["rule"] for f in r.json()["findings"]}
    assert not r.json()["ok"] and {"THREAT_CRIMINAL", "IDENTITY", "OPT_OUT"} <= rules


def test_triage_end_to_end_and_review_log(client):
    r = client.post("/triage", json={"text": "I was laid off last month and can only pay half for now.",
                                     "account": {"amount_due": 180, "lender": "Acme Lending"}})
    assert r.status_code == 200
    j = r.json()
    assert j["signals"]["hardship_group"] in {"hardship", "contests", "none"}
    assert j["recommendation"]["supportive_clamps"] == []
    assert j["draft"]["guardrail_findings"] == []
    rv = client.post("/review", json={"case_id": "t1", "reviewer": "tester", "decision": "approve",
                                      "draft_text": j["draft"]["text"], "lender": "Acme Lending",
                                      "amounts": j["draft"]["amounts"], "hardship": j["draft"]["hardship"]})
    assert rv.status_code == 200 and rv.json()["recorded"]
    bad = client.post("/review", json={"case_id": "t2", "reviewer": "tester", "decision": "edit",
                                       "final_text": "Acme Lending: pay or we sue. Reply STOP.",
                                       "lender": "Acme Lending", "channel": "sms"})
    assert bad.status_code == 422
    v = client.get("/review/verify").json()
    assert v["intact"] and v["records"] == 1
    assert client.post("/triage", json={"text": "x" * 6000}).status_code == 422
    assert client.get("/health").json()["models_loaded"] is True


def test_monitor_counts_signals_without_text(client):
    client.post("/triage", json={"text": "My hours were cut and I need a smaller payment."})
    m = client.get("/monitor").json()
    assert m["n"] >= 1 and m["checks"]["hardship_share"]["status"] == "collecting"
    import app.api as api
    assert all(set(r) == {"hardship", "low_conf", "specialist"} for r in api.SEEN)   # no text kept
