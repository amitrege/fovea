import pytest

from fovea.ledger import BudgetExceeded, CostMeter, LedgerEntry, SessionCapExceeded, SessionGuard


def test_charge_and_remaining():
    m = CostMeter(budget_cents=10.0, guard=SessionGuard(100.0))
    m.charge("saccade", 2.1, "clip A")
    m.charge("glance", 0.5, "search", estimated=True)
    assert m.spent_cents == 2.6
    assert m.remaining_cents == 7.4
    assert m.can_afford(7.4)
    assert not m.can_afford(7.5)


def test_budget_refusal_raises_and_charges_nothing():
    m = CostMeter(budget_cents=1.0, guard=SessionGuard(100.0))
    with pytest.raises(BudgetExceeded):
        m.charge("saccade", 1.05, "too big")
    assert m.spent_cents == 0.0
    assert m.guard.spent_cents == 0.0


def test_refund_restores_budget_and_guard():
    g = SessionGuard(100.0)
    m = CostMeter(budget_cents=10.0, guard=g)
    e = m.charge("saccade", 3.0, "will fail")
    assert g.spent_cents == 3.0
    m.refund(e)
    assert m.spent_cents == 0.0
    assert g.spent_cents == 0.0
    # double refund is a no-op
    m.refund(e)
    assert g.spent_cents == 0.0


def test_session_guard_spans_meters():
    g = SessionGuard(5.0)
    m1 = CostMeter(budget_cents=4.0, guard=g)
    m2 = CostMeter(budget_cents=4.0, guard=g)
    m1.charge("saccade", 3.0, "a")
    with pytest.raises(SessionCapExceeded):
        m2.charge("saccade", 3.0, "b")  # 3+3 > 5 session cap
    assert m2.spent_cents == 0.0  # nothing recorded on refused charge


def test_receipt_aggregation():
    m = CostMeter(budget_cents=20.0, guard=SessionGuard(100.0))
    m.charge("saccade", 1.0, "a")
    m.charge("saccade", 2.0, "b")
    m.charge("glance", 0.5, "c", estimated=True)
    r = m.receipt()
    assert r["by_kind"]["saccade"] == {"count": 2, "cents": 3.0, "estimated": False}
    assert r["by_kind"]["glance"]["estimated"] is True
    assert len(r["items"]) == 3
    assert r["spent_cents"] == 3.5


def test_budget_line_format():
    m = CostMeter(budget_cents=12.0, guard=SessionGuard(100.0))
    m.charge("glance", 0.5, "x")
    assert "0.5¢ spent" in m.budget_line()
    assert "11.5¢ of 12¢ remaining" in m.budget_line()
