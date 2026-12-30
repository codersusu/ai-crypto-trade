"""Review gating and independent coverage checks on simulated observations."""

import copy
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from foundation import Store, Invalid, M, START, stamp
from test_paper import TICKET, INFO, fake_frame, fake_obs, T
from execution import book, paired, controls, MODELS
from ledger import initial
from monitor import live_legs
from paper import identity, current_build
from report import group_stats, export
from foundation import decision, target
from checkpoint import write, restore, safe
from service import health, resume_source
from foundation import now
from verify import check_orders
from window import opening_sizes


def matched(opening=True, minute=0.8, flow=0.9, valid=True, price=True):
    return dict(
        opening=opening,
        matched=dict(
            quantity_valid=valid,
            cost_valid=price,
            volume_error=dict(MINUTE=abs(minute - 1), FLOW=abs(flow - 1)),
            rates=dict(MINUTE=minute, FLOW=flow, BOOK=1),
            **(
                dict(
                    cost_bp=dict(BOOK=5.0, MINUTE=5.1, FLOW=6.0),
                    cost_error_bp=dict(MINUTE=0.1, FLOW=1.0),
                )
                if price
                else {}
            ),
        ),
    )


def sample(legs=None):
    return dict(closed=True, group="fallback", legs=legs or [matched(), matched(False)])


class ReviewTest(unittest.TestCase):
    def test_decision_before_observation(self):
        with TemporaryDirectory() as path:
            s = Store(Path(path) / "state")
            identity(s)
            s.put(
                "start/" + str(START),
                dict(day=str(START), capital=initial(), build=current_build()),
            )
            x = export(s, Path(path) / "report")
            self.assertEqual(x["days"][0]["group"], "pending")
            self.assertEqual(x["stats"]["all-all"]["orders"], 0)
            self.assertNotIn(
                "/*SNAPSHOT*/", (Path(path) / "report" / "ny8.html").read_text()
            )

    def test_do_not_mix_shadow_missing_or_unclosed(self):
        samples = [
            sample(),
            dict(sample(), group="shadow"),
            dict(sample(), closed=False),
            sample([matched(), matched(False, valid=False)]),
        ]
        result = group_stats(samples)
        self.assertEqual(result["volume_error"]["days"], 1)
        self.assertEqual(result["fallback"], 1)
        self.assertEqual(result["orders"], 2)
        self.assertEqual(group_stats(samples, "major")["orders"], 0)

    def test_30_days_not_30_orders(self):
        d = [sample() for _ in range(29)]
        self.assertIsNone(group_stats(d)["volume_error"]["closer"])
        d.append(sample())
        self.assertEqual(group_stats(d)["volume_error"]["closer"], "FLOW")
        self.assertEqual(group_stats(d)["cost_error_bp"]["closer"], "MINUTE")
        self.assertEqual(group_stats(d, "fallback", "exit")["orders"], 30)

    def test_retry_weight_and_zero_volume(self):
        a = sample(
            [
                matched(True, 0.5),
                matched(False, 1),
                matched(False, 0),
                matched(False, 0),
            ]
        )
        b = sample([matched(True, 1, 1, price=False)])
        result = group_stats([a, b])
        self.assertAlmostEqual(
            result["volume_error"]["mae"]["MINUTE"], (0.5 + 2 / 3) / 4
        )
        self.assertEqual(result["volume_error"]["different"], 1)
        self.assertEqual(result["cost_error_bp"]["days"], 1)
        self.assertEqual(result["orders"], 5)

    def test_same_prediction_is_not_a_winner(self):
        d = sample([matched(True, 0.8, 0.8, price=False)])
        q = group_stats([d] * 31)
        self.assertEqual(q["volume_error"]["different"], 0)
        self.assertIsNone(q["volume_error"]["closer"])
        self.assertIsNone(q["cost_error_bp"]["closer"])

    def test_explicit_control_gap(self):
        with TemporaryDirectory() as home:
            s = Store(home)
            r = "trial"
            sizes = opening_sizes(TICKET, initial())
            f = dict(fake_frame(), contract=dict(evidence=dict(received=T - 500)))
            s.put(f"{r}/frame/{T}", f)
            s.put(
                f"{r}/intent/{T}",
                dict(
                    symbol=INFO["symbol"],
                    opening=True,
                    first=True,
                    t=T,
                    side=1,
                    lots=60,
                ),
            )
            v = book(INFO, 100, 60, 1, True, f)
            s.put(f"{r}/book/{T}", v)
            self.assertEqual(live_legs(s, r, T)[0]["orders"], {"BOOK": v})
            z = dict(fake_obs(), symbol=INFO["symbol"], trade_error="coverage")
            z.pop("trades")
            s.put(f"{r}/obs/{T}", z)
            controls_ = {
                m: controls(m, INFO, 100, 60, 1, True, z, True) for m in MODELS[1:]
            }
            leg = dict(
                t=T,
                opening=True,
                first=True,
                orders=dict(BOOK=v, **controls_),
                sizes=sizes,
                matched=paired(INFO, 100, v, z, True, True),
            )
            s.put(f"{r}/leg/{T}", leg)
            result = check_orders(s, r, TICKET, initial(), T, T + 480 * M)
            self.assertEqual(result["paired_orders"], 0)
            self.assertEqual(len(result["notices"]), 1)
            forged = copy.deepcopy(leg)
            forged["orders"]["BOOK"]["qty"] += 1
            with patch("verify.get_legs", return_value=[forged]):
                with self.assertRaises(Invalid):
                    check_orders(s, r, TICKET, initial(), T, T + 480 * M)
            self.assertTrue(stamp(T).endswith("Z"))


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.bundle = self.directory / "flat.zip"
        self.state = Store(self.directory / "paper")
        identity(self.state)
        self.state.put(
            f"start/{START}",
            dict(day=str(START), capital=initial(), build=current_build()),
        )

    def flat(self):
        self.state.put(
            f"decision/{START}",
            dict(
                time=decision(START),
                entry=target(START),
                exit=target(START, True),
                reason="missed_window",
                selected=None,
                finished=target(START) + 1,
            ),
        )
        self.state.put(
            f"result/{START}",
            dict(opening=initial(), closing=initial(), reason="missed_window"),
        )
        self.state.put("temp/cached", dict(y=2))
        self.state.put("live_mark", dict(y=3))

    def test_refuse_running_and_open_state(self):
        with self.assertRaises(Invalid):
            write(self.state, self.bundle)
        self.flat()
        with self.state.lock(), self.assertRaises(Invalid):
            write(self.state, self.bundle)
        self.assertFalse(self.bundle.exists())

    def test_restore_sealed_only(self):
        self.flat()
        stats = write(self.state, self.bundle)
        self.assertEqual(stats["records"], 4)
        backup = self.directory / "recovered"
        check = restore(self.bundle, backup)
        self.assertEqual(check["closed_balances"], initial())
        self.assertIsNone(Store(backup).get("temp/cached"))
        with self.assertRaises(Invalid):
            restore(self.bundle, self.state.home)
        with self.assertRaises(Invalid):
            write(self.state, self.bundle)

    def test_resume_checks_volume_and_pulse(self):
        missing = self.directory / "not-mounted"
        with self.assertRaises(Invalid):
            resume_source(missing)
        self.assertFalse(missing.exists())
        empty = self.directory / "empty"
        empty.mkdir()
        with self.assertRaises(Invalid):
            resume_source(empty)
        s = resume_source(self.state.home)
        s.put("status", dict(at=now()), replace=True)
        s.put("health", dict(stage="armed"), replace=True)
        self.assertFalse(health(s)["healthy"])
        with s.lock():
            self.assertTrue(health(s)["healthy"])
            s.put("health", dict(stage="holding"), replace=True)
            self.assertFalse(health(s)["healthy"])
            s.put("live_mark", dict(last=dict(E=now())), replace=True)
            self.assertTrue(health(s)["healthy"])
            s.put("status", dict(at=now() - M), replace=True)
            self.assertFalse(health(s)["healthy"])

    def test_containment(self):
        for path in (
            "../file",
            "root//secret",
            "/tmp/state",
            "credentials",
            "session/../../log",
            ".env",
            "status",
        ):
            self.assertFalse(safe(path))
        self.assertTrue(safe("session/2026-12-30/obs/123"))


if __name__ == "__main__":
    unittest.main()
