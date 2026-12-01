import itertools
import json

import pytest

from wbd.features import hardship_schema as hs
from wbd.guardrail.message import check_message
from wbd.treatment import drafts as DR
from wbd.treatment.policy import (BASELINE_CALL_CAP_7D, TREATMENTS, Account, baseline, recommend)
from wbd.treatment.review import ReviewLog
from wbd.treatment.signals import REG_F_USED, Signals
from wbd.models.distill import hardship_group

ACC = Account()


def grid():
    for t, a, i, r, d, rf, v, c in itertools.product(
            hs.HARDSHIP_TYPES, hs.ABILITY, hs.INTENT, hs.REMEDY, ("low", "medium", "high"),
            ([], list(REG_F_USED)), ([], ["bereavement"], ["unspecified"]), (0.9, 0.5)):
        yield Signals(hardship_type=t, hardship_group=hardship_group(t), ability_to_pay=a, intent_to_pay=i,
                      requested_remedy=r, distress=d, reg_f_concern=rf, vulnerability=v,
                      vulnerability_rule_hit=v == ["bereavement"], confidence={"hardship_group": c})


def test_supportive_only_holds_for_every_signal_combination():
    base = baseline(ACC)
    n = 0
    for s in grid():
        rec = recommend(s, ACC)
        n += 1
        assert rec.supportive_clamps == [], (s, rec)
        assert rec.call_cap_7d <= base.call_cap_7d
        assert rec.treatment in TREATMENTS
    assert n == 12 * 4 * 3 * 9 * 3 * 2 * 3 * 2


def test_baseline_and_routes():
    assert recommend(Signals(), ACC).treatment == "payment_reminder"
    assert recommend(Signals(), ACC).call_cap_7d == BASELINE_CALL_CAP_7D
    fr = recommend(Signals(hardship_type="fraud_claim", hardship_group="contests"), ACC)
    assert fr.route == "fraud_team" and fr.collection_paused and fr.needs_specialist
    tm = recommend(Signals(hardship_type="income_timing", hardship_group="hardship"), ACC)
    assert tm.treatment == "due_date_change" and tm.call_cap_7d == 2 and not tm.needs_specialist
    cp = recommend(Signals(hardship_type="job_loss", hardship_group="hardship", ability_to_pay="cannot_pay"), ACC)
    assert cp.treatment == "hardship_pause" and cp.route == "hardship_specialist"


def test_stop_contact_reg_f_and_vulnerability_overlays():
    s = Signals(hardship_type="none", requested_remedy="stop_contact",
                reg_f_concern=["excessive_calls", "third_party_contact"])
    rec = recommend(s, ACC)
    assert rec.treatment == "cease_review" and rec.call_cap_7d == 0
    assert "compliance_review" in rec.escalations and "no_third_party_contact" in rec.restrictions
    v = recommend(Signals(hardship_type="medical", hardship_group="hardship", vulnerability=["military"],
                          vulnerability_rule_hit=True), ACC)
    assert "scra_check" in v.escalations and v.route == "hardship_specialist" and v.call_cap_7d == 1
    banner = recommend(Signals(vulnerability=["unspecified"]), ACC)
    assert banner.banners and not banner.needs_specialist
    low = recommend(Signals(confidence={"hardship_group": 0.4}), ACC)
    assert "low_confidence" in low.escalations


def test_every_template_passes_the_guardrail_on_both_channels():
    for ch in ("email", "sms"):
        acc = Account(channel=ch, amount_due=1234.5)
        for t in DR.TEMPLATES:
            text = DR.TEMPLATES[t].format(lender=acc.lender, amount=f"{acc.amount_due:,.2f}", due=acc.due_date)
            text += " " + DR.OPT_OUT[ch]
            assert check_message(text, acc.lender, ch, [acc.amount_due], hardship=True) == [], (t, text)


def test_llm_rewrite_is_used_only_when_it_passes():
    rec = recommend(Signals(hardship_type="job_loss", hardship_group="hardship", ability_to_pay="partial"), ACC)
    bad = DR.draft(rec, ACC, True, llm=lambda p: "Acme Lending: pay $250 now or we will sue. Reply UNSUBSCRIBE.")
    assert bad.source == "template" and {f.rule for f in bad.llm_rejected} >= {"LEGAL_THREAT"}
    good_text = ("Hello from Acme Lending. We can lower your monthly payment for a while - just reply and our team "
                 "will work out the details with you. To stop these emails, reply UNSUBSCRIBE.")
    good = DR.draft(rec, ACC, True, llm=lambda p: good_text)
    assert good.source == "llm" and good.text == good_text

    def boom(p):
        raise TimeoutError("quota")
    assert DR.draft(rec, ACC, True, llm=boom).source == "template"
    seen = {}
    DR.draft(rec, ACC, True, llm=lambda p: seen.setdefault("p", p) and good_text)
    assert "lost my job" not in seen["p"].lower()          # the borrower's text is never in the prompt


def test_cease_review_has_no_automated_draft():
    rec = recommend(Signals(requested_remedy="stop_contact"), ACC)
    assert DR.draft(rec, ACC, False).source == "none"


def test_review_log_chain_detects_tampering_and_blocks_bad_sends(tmp_path):
    log = ReviewLog(tmp_path / "log.jsonl")
    rec = recommend(Signals(), ACC)
    text = DR.template(rec, ACC)
    kw = dict(lender=ACC.lender, channel=ACC.channel, amounts=(ACC.amount_due,))
    log.record("c1", "agent_7", "approve", {}, rec.to_dict(), text, **kw)
    log.record("c2", "agent_7", "reject", {}, rec.to_dict(), text, note="wrong account", **kw)
    assert log.verify() == (True, None)
    with pytest.raises(ValueError):
        log.record("c3", "agent_7", "edit", {}, rec.to_dict(), text, final_text="Pay now or go to jail.", **kw)
    with pytest.raises(ValueError):
        log.record("c4", "", "approve", {}, rec.to_dict(), text, **kw)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["sent"] = "something else"
    lines[0] = json.dumps(first, sort_keys=True)
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert log.verify() == (False, 1)


def test_safety_net_flags_possible_contest_and_stop_requests():
    from wbd.treatment import safety_rules as SR
    assert SR.contest_hit("I do not owe this, I already paid it off in June")
    assert SR.stop_hit("Please stop calling me at work")
    assert not SR.contest_hit("I lost my job and need a lower payment") and not SR.stop_hit("I lost my job")
    hard = dict(hardship_type="job_loss", hardship_group="hardship")
    c = recommend(Signals(**hard, confidence={"hardship_group": 0.8, "p_contest": 0.25}), ACC)
    assert "possible_contest" in c.escalations and c.needs_specialist
    assert "possible_contest" not in recommend(Signals(hardship_type="dispute", hardship_group="contests",
                                                       contest_keywords=True), ACC).escalations
    st = recommend(Signals(**hard, stop_keywords=True), ACC)
    assert "possible_stop_request" in st.escalations and st.call_cap_7d == 0
    assert "written_channel_only" in st.restrictions
    quiet = recommend(Signals(**hard, confidence={"hardship_group": 0.9, "p_contest": 0.1, "p_stop_contact": 0.05}),
                      ACC)
    assert not quiet.escalations


def test_supportive_only_on_random_signals_with_safety_inputs():
    import random
    rnd = random.Random(0)
    base = baseline(ACC)
    for _ in range(20000):
        t = rnd.choice(hs.HARDSHIP_TYPES)
        s = Signals(hardship_type=t, hardship_group=hardship_group(t), ability_to_pay=rnd.choice(hs.ABILITY),
                    intent_to_pay=rnd.choice(hs.INTENT), requested_remedy=rnd.choice(hs.REMEDY),
                    distress=rnd.choice(["low", "medium", "high"]),
                    reg_f_concern=rnd.sample(list(REG_F_USED), rnd.randint(0, 3)),
                    vulnerability=rnd.choice([[], ["unspecified"], ["domestic_abuse"], ["language_barrier"]]),
                    contest_keywords=rnd.random() < 0.3, stop_keywords=rnd.random() < 0.2,
                    confidence={"hardship_group": rnd.random(), "p_contest": rnd.random(),
                                "p_stop_contact": rnd.random()})
        s.vulnerability_rule_hit = s.vulnerability not in ([], ["unspecified"])
        rec = recommend(s, ACC)
        assert rec.supportive_clamps == [] and rec.call_cap_7d <= base.call_cap_7d


def test_no_payment_request_when_a_person_must_check_first():
    from wbd.treatment import safety_rules as SR
    msg = "I paid this loan off in March. You call me five times a day and called my sister."
    assert SR.contest_hit(msg) and SR.third_party_hit(msg)
    s = Signals(confidence={"hardship_group": 0.8, "p_contest": 0.05}, contest_keywords=SR.contest_hit(msg))
    rec = recommend(s, ACC)
    assert rec.treatment == "payment_reminder" and "possible_contest" in rec.escalations
    d = DR.draft(rec, ACC, hardship=False)
    assert "$" not in d.text and "reviewing" in d.text
    plain = DR.draft(recommend(Signals(), ACC), ACC, hardship=False)
    assert "$250.00" in plain.text
    assert TREATMENTS.keys() - DR.TEMPLATES.keys() == DR.NO_DRAFT


def test_brand_blind_keeps_columns_and_zeroes_brand_features():
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from wbd.models.brand_blind import blind, brand_tokens
    texts = ["zorbacash charged me twice", "zorbacash called my job", "zorbacash fees",
             "I lost my job and cannot pay", "medical bills, cannot pay the loan", "the loan fees are high"]
    comps = ["Zorba Inc", "ZORBA HOLDINGS", "Zorba Inc", "A Co", "B Co", "C Co"]
    toks = brand_tokens(texts, comps, min_count=3)
    assert "zorbacash" in toks and "loan" not in toks and "pay" not in toks
    v = TfidfVectorizer(ngram_range=(1, 2)).fit(texts)
    n = len(v.vocabulary_)
    removed = blind(v, toks)
    X = v.transform(["zorbacash called about the loan"]).toarray()
    assert removed > 0 and len(v.vocabulary_) == n and X.shape[1] == n
    assert not any("zorbacash" in k for k in v.vocabulary_)
    assert np.isclose(np.linalg.norm(X), 1.0)
