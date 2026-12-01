from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from wbd.guardrail.contact import AccountFlags, Attempt, check_contact

CHI = ZoneInfo("America/Chicago")
NOON = datetime(2026, 12, 1, 12, 0, tzinfo=CHI)
F = AccountFlags(consumer_tz=["America/Chicago"])


def calls(n, start=NOON - timedelta(days=6), **kw):
    return [Attempt(start + timedelta(hours=3 * i), **kw) for i in range(n)]


def test_clean_account_at_noon_is_allowed():
    d = check_contact(NOON, "call", [], F)
    assert d and d.reasons == [] and d.basis == "policy"


@pytest.mark.parametrize("hour,ok", [(7, False), (8, True), (20, True), (21, True), (22, False)])
def test_time_window_local(hour, ok):
    now = NOON.replace(hour=hour, minute=0)
    assert bool(check_contact(now, "sms", [], F)) is ok


def test_unknown_timezone_must_be_convenient_everywhere():
    # 8:30 in New York is 3:30 in Honolulu -> blocked when the zone is unknown
    now = datetime(2026, 12, 1, 8, 30, tzinfo=ZoneInfo("America/New_York"))
    assert check_contact(now, "call", [], AccountFlags(consumer_tz=["America/New_York"]))
    assert "TIME" in check_contact(now, "call", [], AccountFlags()).reasons


def test_seven_in_seven_counts_only_the_seven_day_window():
    assert "FREQ_7IN7" in check_contact(NOON, "call", calls(7), F).reasons
    assert check_contact(NOON, "call", calls(6), F)
    old = calls(7, start=NOON - timedelta(days=7, hours=1))          # day 8 back: outside the window
    assert "FREQ_7IN7" not in check_contact(NOON, "call", old, F).reasons


def test_consented_and_unconnected_calls_not_counted():
    h = calls(4) + calls(3, consented=True) + calls(2, failed_to_connect=True)
    assert check_contact(NOON, "call", h, F)


def test_conversation_blocks_calls_for_seven_days_but_not_email():
    talk = [Attempt(NOON - timedelta(days=6), conversation=True)]   # day 1 of 7 -> today is day 7
    assert "CONVERSATION" in check_contact(NOON, "call", talk, F).reasons
    assert check_contact(NOON, "email", talk, F)
    talk8 = [Attempt(NOON - timedelta(days=7), conversation=True)]
    assert check_contact(NOON, "call", talk8, F)


def test_policy_cap_is_stricter_than_law():
    d = check_contact(NOON, "call", calls(2), F, policy_cap_7d=2)
    assert d.reasons == ["POLICY_CAP"]


@pytest.mark.parametrize("flag,code", [("bankruptcy", "BANKRUPTCY"), ("cease_requested", "CEASE"),
                                       ("attorney_represented", "ATTORNEY"), ("dispute_open", "DISPUTE"),
                                       ("fraud_open", "FRAUD")])
def test_account_flags_block_every_channel(flag, code):
    f = AccountFlags(consumer_tz=["America/Chicago"], **{flag: True})
    for ch in ("call", "sms", "email"):
        assert code in check_contact(NOON, ch, [], f).reasons


def test_opt_out_and_workplace():
    f = AccountFlags(consumer_tz=["America/Chicago"], opted_out={"sms"}, employer_prohibits_work_contact=True)
    assert "OPTED_OUT" in check_contact(NOON, "sms", [], f).reasons
    assert check_contact(NOON, "email", [], f)
    assert "WORKPLACE" in check_contact(NOON, "call", [], f, to_workplace=True).reasons


def test_debt_collector_mode_states_legal_basis_and_naive_time_rejected():
    assert check_contact(NOON, "call", [], F, mode="debt_collector").basis == "law"
    with pytest.raises(ValueError):
        check_contact(datetime(2026, 12, 1, 12), "call", [], F)
