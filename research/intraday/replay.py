"""Python interface to the bounded C++ ledger. CPU arrays only."""

import ctypes as ct
from dataclasses import dataclass
import hashlib
import re
import subprocess
import numpy as np
import pandas as pd

from archive import CACHE, HERE
from panel import CAL, D, N, calendar, panel
from signals import HORIZONS
from notices import eligible, exchange_times

SRC = HERE / "replay.cpp"
OUTAGES = ["2021-05-19", "2022-05-12", "2022-11-09", "2024-08-05", "2025-10-10"]
P = ct.c_void_p
Integer = ct.c_int
R = ct.c_double


def header(enum):
    block = re.search(r"enum " + enum + r" \{(.*?)\};", SRC.read_text(), re.S).group(1)
    return [s.strip() for s in block.split(",")][:-1]


DAILY = header("Daily")
RECORD = header("Record")


def compile_ledger():
    digest = hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]
    obj = CACHE / f"replay_{digest}.so"
    if not obj.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-O3",
                "-shared",
                "-fPIC",
                str(SRC),
                "-o",
                str(obj),
            ],
            check=True,
        )
    lib = ct.CDLL(str(obj)).replay
    lib.argtypes = (
        [Integer]
        + [P] * 11
        + [Integer] * 5
        + [R, R, Integer, Integer, P, P, Integer, Integer, Integer]
    )
    lib.restype = Integer
    return lib


@dataclass(frozen=True)
class Scenario:
    bps: float = 12.0
    delay: int = 2
    participation: float = 0.001
    funding: int = 0  # archive, zero, payments only, direct when available
    severe: bool = False
    first_print: bool = False
    vwap_only: bool = False
    outage: bool = False
    static: bool = False
    blackout: bool = False


SCENARIOS = {
    "base": Scenario(),
    "fee_only": Scenario(bps=5),
    "joint": Scenario(bps=24, delay=7),
    "thin": Scenario(participation=0.0001),
    "pay_only": Scenario(funding=2),
    "zero": Scenario(funding=1),
    "late": Scenario(delay=7),
    "outage": Scenario(outage=True),
    "terminal": Scenario(severe=True),
    "spec": Scenario(static=True),
    "direct": Scenario(funding=3),
    "idealized": Scenario(bps=0, first_print=True),
    "disputed": Scenario(blackout=True),
}


class Account:
    def __init__(self):
        z, r = calendar()
        self.z = z
        self.hours = exchange_times(z)
        self.ranks = r.astype("i4")
        self.info = z[["day", "id"]].to_numpy(dtype="i4").copy(order="C")
        self.tape = panel("minute")
        self.five = panel("flow")
        self.mark = panel("mark")
        self.fund = panel("fund")
        self.direct = (
            np.load(CACHE / "direct.npy", mmap_mode="r")
            if (CACHE / "direct.npy").exists()
            else None
        )
        self.rules = resolve_rules()
        self.static = resolve_rules(static=True)
        self.lib = compile_ledger()

    def run(self, sig, hold, first=0, stop=D, case=Scenario(), log=False):
        assert 0 <= first < stop <= len(self.ranks)
        assert sig.dtype == np.int8 and sig.shape == (len(self.ranks) * 96, N)
        assert not (case.first_print and case.vwap_only)
        assert 1 <= case.delay < 15 and hold in (15, 60, 240)
        if case.funding == 3 and self.direct is None:
            raise ValueError("Build direct settlement audit first")
        if case.blackout:
            # Remove decisions on and immediately following known disputed dates.
            # No retroactive cancellation of an existing position's funding or exit.
            sig = sig.copy()
            for s in ["2024-10-28", "2025-01-14", "2025-10-10", "2022-05-12"]:
                k = CAL.get_loc(s)
                sig[k * 96 : (k + 2) * 96] = 0
        outage = (
            CAL.isin(pd.DatetimeIndex(OUTAGES)).astype("i1")
            if case.outage
            else np.zeros(len(self.ranks), dtype="i1")
        )
        arrays = [
            self.ranks,
            self.info,
            self.static if case.static else self.rules,
            self.tape,
            self.five,
            self.mark,
            self.fund,
            sig,
            outage,
            self.direct,
            getattr(self, "hours", None),
        ]
        validate_shapes(arrays)
        daily = np.empty((stop - first, len(DAILY)), dtype="f8")
        nmax = 8192 if log else 0
        while True:
            records = np.empty((nmax, len(RECORD)), dtype="f8")
            used = self.lib(
                len(self.info),
                *[x.ctypes.data if x is not None else None for x in arrays],
                first,
                stop,
                hold,
                case.delay,
                case.funding,
                case.bps / 10000,
                case.participation,
                int(case.severe),
                2 if case.vwap_only else int(case.first_print),
                daily.ctypes.data,
                records.ctypes.data,
                nmax,
                len(DAILY),
                len(RECORD),
            )
            if used < 0:
                raise ValueError(f"Ledger halted, status {used}")
            if used <= nmax:
                break
            nmax = used
        return pd.DataFrame(daily, columns=DAILY, index=CAL[first:stop]), pd.DataFrame(
            records[:used], columns=RECORD
        )


def validate_shapes(arrays):
    days = len(arrays[0])
    rows = len(arrays[1])
    for i, (arr, shape) in enumerate(
        zip(
            arrays,
            [
                (days, N),
                (rows, 2),
                (rows, 3),
                (rows, 1440, 4),
                (rows, 288, 8),
                (rows, 288, 4),
                (rows, 24, 2),
                (days * 96, N),
                (days,),
                (rows, 24),
                (rows, 2),
            ],
        )
    ):
        if arr is None and i in (9, 10):
            continue
        dtype = np.int32 if i in (0, 1, 10) else np.int8 if i in (7, 8) else np.float64
        assert arr.dtype == dtype and arr.flags.c_contiguous and arr.shape == shape, (
            i,
            arr.dtype,
            arr.shape,
        )


def resolve_rules(static=False):
    z, r = calendar()
    if static:
        # Diagnostic only. Do not feed snapshot specifications to selection.
        with np.load(HERE.parent / "data9/public9.npz") as x:
            spec = pd.DataFrame(x["rules"][:, :3], index=x["symbol"])
        vals = spec.loc[z.symbol].to_numpy()
        rule = vals[:, [1, 0, 2]].copy(order="C")
    else:
        step = np.roll(panel("step")[:, 0], 1)
        rule = np.column_stack(
            [step, np.where(z.symbol.eq("BTC"), 100.0, 25.0), np.full(len(z), np.inf)]
        )
    assert r.min() > 1 and r.max() < len(rule)
    return np.ascontiguousarray(rule, dtype="f8")


def signal(name):
    if name not in HORIZONS:
        raise ValueError(name)
    raw = np.load(CACHE / f"signal_{name}.npy", mmap_mode="r")
    return eligible(raw, HORIZONS[name])
