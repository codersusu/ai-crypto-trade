"""Read-only, allowlisted health summary for the independent NY8 observer."""

from datetime import date
from pathlib import Path

from foundation import (
    F,
    M,
    SPEC,
    START,
    Store,
    decision,
    now,
    session,
    target,
    weekdays,
)

STAGES = {
    "idle",
    "daily_market",
    "armed",
    "entering",
    "holding",
    "reducing",
    "checking",
    "funding_pending",
    "finished",
    "retry",
}


class _Reader(Store):
    def __init__(self, path):
        # Store.__init__ creates the directory, even when used for reads only.
        self.home = Path(path)


def _risks(record, issues):
    if record.get("blocked"):
        issues.add("risk_blocked")
    for item in (record.get("risk") or record.get("marks") or {}).values():
        if item.get("partial_unknown"):
            issues.add("risk_incomplete")
        if item.get("gaps"):
            issues.add("mark_gaps")
        for r in (item, item.get("official", {})):
            if r.get("warn") or r.get("warning"):
                issues.add("risk_warning")
            if r.get("stop") or r.get("halt") or r.get("ruin"):
                issues.add("risk_stop")


def _check_session(s, d, n, out, issues):
    entry, exit_at = target(d), target(d, True)
    root = f"session/{d}"
    result = s.get(f"result/{d}") or {}
    pick = s.get(f"decision/{d}") or {}
    out.update(day=d.isoformat(), closed=bool(result))
    reason = result.get("reason") or pick.get("reason")
    if reason in ("missed_window", "late_signal"):
        issues.add("missed_entry")
    elif reason and reason not in ("major", "fallback", "no_signal", "range_filter"):
        issues.add("signal_unavailable")
    if result:
        _risks(result, issues)
        if result.get("pending"):
            issues.add("funding_pending")
        for account in result.get("accounts", {}).values():
            if account.get("left"):
                issues.add("unsettled")
            for t in account.get("missing", []):
                issues.add("missed_entry" if t == entry else "missed_exit")
        return
    if not pick and n >= entry:
        issues.add("missed_entry")
    if out["stage"] in ("idle", "finished") and n >= decision(d):
        issues.add("worker_stalled")
    if not pick.get("selected"):
        if pick and n >= entry + M:
            issues.add("unsettled")
        return

    book = s.get(f"{root}/book/{entry}") or {}
    leg = s.get(f"{root}/leg/{entry}") or {}
    orders = leg.get("orders", {})
    if n > entry + 10000 and (not book or book.get("status") == "missing"):
        issues.add("missed_entry")
    if n > entry + 2 * M and not leg:
        issues.add("entry_overdue")
    opened = book.get("lots") or any(x["lots"] for x in orders.values())
    if any(x["status"] == "missing" for x in orders.values()):
        issues.add("missed_entry")
    if leg and not opened and n > entry + 3 * M:
        issues.add("unsettled")
    if opened and n > exit_at + 10000:
        reduction = s.get(f"{root}/book/{exit_at}") or {}
        if book.get("lots") and (not reduction or reduction.get("status") == "missing"):
            issues.add("missed_exit")
        if n > exit_at + 2 * M and not s.get(f"{root}/leg/{exit_at}"):
            issues.add("exit_overdue")
    if n > exit_at + 5 * M:
        issues.add("unsettled")
    if n < entry + 10000 or out["stage"] in ("checking", "funding_pending"):
        return
    live = s.get("live_mark") or {}
    if live.get("root") != root:
        live = {}
    if live.get("last"):
        out["mark_age_s"] = (n - int(live["last"]["E"])) / 1000
    if opened or out["stage"] in ("holding", "reducing"):
        if (
            live.get("stale")
            or out["mark_age_s"] is None
            or not -1 <= out["mark_age_s"] < 10
        ):
            issues.add("mark_stale")
    if live.get("funding_issue"):
        issues.add("funding_error")
    if any(n - t > 3 * M for t in live.get("pending", [])):
        issues.add("funding_pending")
    _risks(live, issues)


def inspect_state(home):
    """No locks, writes or network calls. Never echo untrusted state or errors."""
    out = dict(
        ok=False,
        stage="unknown",
        heartbeat_age_s=None,
        mark_age_s=None,
        day=None,
        closed=False,
        issues=[],
    )
    issues = set()
    try:
        s = _Reader(home)
        n = now()
        if (s.get("identity") or {}).get("spec") != SPEC:
            return dict(out, issues=["identity_missing"])
        pulse = s.get("status") or {}
        if "at" in pulse:
            out["heartbeat_age_s"] = (n - int(pulse["at"])) / 1000
        if out["heartbeat_age_s"] is None or not -1 <= out["heartbeat_age_s"] < 45:
            issues.add("heartbeat_stale")
        stage = (s.get("health") or {}).get("stage")
        if stage in STAGES:
            out["stage"] = stage
        else:
            issues.add("stage_unknown")
        if stage == "retry":
            issues.add("worker_retry")
        if stage == "funding_pending":
            issues.add("funding_pending")
        starts = s.keys("start")
        last = date.fromisoformat(starts[-1].split("/")[-1]) if starts else None
        today = session(n)
        eligible = today >= START and today.weekday() in F["weekdays"]
        due = today if eligible and n >= target(today) else weekdays(today, 1)[0]
        if due >= START and (last is None or last < due):
            issues.add("missed_entry")
        if (
            eligible
            and n >= decision(today) - 44 * M
            and (last is None or last < today)
        ):
            issues.add("worker_stalled")
        if last:
            if not s.get(f"start/{last}"):
                issues.add("state_invalid")
            _check_session(s, last, n, out, issues)
    except Exception:
        issues.add("state_invalid")
    return dict(out, ok=not issues, issues=sorted(issues))
