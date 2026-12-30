"""Restart tests with a simulated minute clock and a completely offline data store."""

import copy
import unittest
from tempfile import TemporaryDirectory

from test_paper import T, TICKET, fake_frame, fake_obs
from foundation import Store, M, F, Invalid
from window import execute, opening_sizes, get_legs
from ledger import initial, accounts
from verify import check_orders

ROOT = "simulation"
CLOSE = T + F["hold_minutes"] * M


def prepare(s, t, narrow=False, miss=False, fail=False):
    f = fake_frame()
    for field in ("sent", "arrive", "planned", "checked"):
        f[field] += t - T
    for q in f["depth"]:
        for field in ("T", "E", "rx"):
            q[field] += t - T
        if narrow:
            q["b"] = [[99.9, 0.5], [99.8, 0.5]]
    for field in ("E", "rx"):
        f["mark"][field] += t - T
    f["contract"] = dict(evidence=dict(received=t - 1000))
    if not miss:
        s.put(f"{ROOT}/frame/{t}", f)
    z = fake_obs()
    z.update(symbol=TICKET["symbol"], start=t, finalized=t + M, first=t in (T, CLOSE))
    for bar in z["bars"]:
        bar[0] += t - T
        bar[6] += t - T
    for a in z["trades"]:
        a[0] += t - T
    from comparator import reconcile

    z.update(rest=reconcile(z["trades"], z["bars"][-1]), source_used="REST")
    if fail:
        z = dict(
            symbol=TICKET["symbol"], start=t, finalized=t + M, error="incomplete minute"
        )
    s.put(f"{ROOT}/obs/{t}", z)


def complete(s):
    sizes = opening_sizes(TICKET, initial())
    opening = execute(None, s, ROOT, T, TICKET, sizes, True)
    holdings = {m: x["lots"] for m, x in opening[0]["orders"].items()}
    execute(None, s, ROOT, CLOSE, TICKET, holdings, False)
    legs = get_legs(s, ROOT)
    verify = check_orders(s, ROOT, TICKET, initial(), T, CLOSE, True)
    results = accounts(initial(), TICKET, legs, [])
    return legs, verify, results


class Recovery(unittest.TestCase):
    def run_scenario(self, **flags):
        with TemporaryDirectory() as home:
            s = Store(home)
            prepare(s, T)
            prepare(s, CLOSE, **flags)
            prepare(s, CLOSE + M)
            original = complete(s)
            replay = complete(Store(home))
            self.assertEqual(original, replay)
            self.assertEqual(len(s.keys(ROOT + "/leg")), 3)
            self.assertEqual(len(s.keys(ROOT + "/book")), 3)
            for x in original[2].values():
                self.assertEqual(x["left"], 0)
            return original

    def test_partial_reductions_and_restart(self):
        legs, check, balances = self.run_scenario(narrow=True)
        self.assertEqual(check["paired_orders"], 3)
        self.assertEqual(legs[1]["orders"]["BOOK"]["lots"], 10)
        self.assertEqual(legs[2]["orders"]["BOOK"]["lots"], 25)
        self.assertEqual(legs[2]["orders"]["FLOW"]["lots"], 28)
        self.assertNotIn("MINUTE", legs[2]["orders"])
        self.assertEqual(balances["BOOK"]["end"], CLOSE + M + 750)

    def test_missed_exit_preserves_whole_exposure(self):
        legs, check, balances = self.run_scenario(miss=True)
        self.assertEqual(check["paired_orders"], 2)
        self.assertEqual(balances["BOOK"]["missing"], [CLOSE])
        self.assertEqual(legs[-1]["orders"]["BOOK"]["lots"], 35)
        self.assertEqual(legs[1]["orders"]["BOOK"]["status"], "missing")
        self.assertEqual(legs[1]["orders"]["MINUTE"]["lots"], 30)

    def test_failed_bar_preserves_both_controls(self):
        legs, check, balances = self.run_scenario(narrow=True, fail=True)
        for m in ("MINUTE", "FLOW"):
            self.assertEqual(balances[m]["missing"], [CLOSE])
            self.assertEqual(legs[2]["orders"][m]["lots"], 30)
        self.assertEqual(check["paired_orders"], 2)
        self.assertEqual(balances["BOOK"]["missing"], [])

    def test_restart_rejects_changed_size(self):
        with TemporaryDirectory() as home:
            s = Store(home)
            prepare(s, T)
            sizes = opening_sizes(TICKET, initial())
            execute(None, s, ROOT, T, TICKET, sizes, True)
            altered = copy.deepcopy(sizes)
            altered["MINUTE"] -= 1
            with self.assertRaises(Invalid):
                execute(None, s, ROOT, T, TICKET, altered, True)


if __name__ == "__main__":
    unittest.main()
