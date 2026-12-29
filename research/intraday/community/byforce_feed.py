"""Bounded observation of a public liquidation stream. No keys or order API."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
import math
import websockets

from forward import SYMS, milliseconds, now

A = milliseconds("2026-12-29T16:40:00+00:00")
B = milliseconds("2026-12-29T20:40:00+00:00")
URL = "wss://stream.bybit.com/v5/public/linear"
OUT = Path(__file__).resolve().parent / "cache" / "byforce"
TOPIC = "allLiquidation."
COLS = "recv sent update symbol side amount bankruptcy batch row".split()
HEALTH = "recv connection event".split()


def decode(message, recv, batch):
    assert message["type"] == "snapshot"
    for j, r in enumerate(message["data"]):
        s = r["s"]
        assert s in SYMS and message["topic"] == TOPIC + s
        assert r["S"] in ("Buy", "Sell")
        # S is the side of the liquidated POSITION, not the market order.
        side = "sell" if r["S"] == "Buy" else "buy"
        for k in ("v", "p"):
            assert math.isfinite(float(r[k])) and float(r[k]) > 0
        yield [recv, int(message["ts"]), int(r["T"]), s, side, r["v"], r["p"], batch, j]


async def collect(probe):
    begin = now()
    end = begin + 24000 if probe else B + 1500
    assert begin < end
    folder = OUT / (("probe-" if probe else "") + str(begin))
    folder.mkdir(exist_ok=False, parents=True)
    conn = errors = ack = packets = count = 0
    with (
        (folder / "stream.csv").open("x", buffering=1) as events,
        (folder / "health.csv").open("x", buffering=1) as status,
    ):
        data, log = csv.writer(events), csv.writer(status)
        data.writerow(COLS)
        log.writerow(HEALTH)
        while now() < end:
            conn += 1
            log.writerow((now(), conn, "attempt"))
            try:
                async with websockets.connect(
                    URL, open_timeout=10, close_timeout=2, max_queue=512
                ) as ws:
                    await ws.send(
                        json.dumps(dict(op="subscribe", args=[TOPIC + s for s in SYMS]))
                    )
                    sent = now()
                    last = sent
                    need_ack = True
                    while now() < end:
                        t = now()
                        if (need_ack and t > sent + 12000) or t > last + 37000:
                            raise TimeoutError("public heartbeat")
                        if t >= sent + 18000:
                            await ws.send('{"op":"ping"}')
                            sent = now()
                        until = min(end, sent + 18000, last + 37100, t + 10000)
                        try:
                            raw = await asyncio.wait_for(
                                ws.recv(), max(0.001, (until - now()) / 1000)
                            )
                        except asyncio.TimeoutError:
                            continue
                        rx = now()
                        msg = json.loads(raw)
                        if msg.get("op") == "subscribe":
                            if not msg.get("success"):
                                raise ValueError(msg.get("ret_msg"))
                            ack += 1
                            need_ack = False
                            log.writerow((rx, conn, "accepted"))
                            print("accepted", rx, conn, flush=True)
                        elif msg.get("op") in ("ping", "pong"):
                            log.writerow((rx, conn, "heartbeat"))
                            last = rx
                        else:
                            assert msg["topic"].startswith(TOPIC)
                            packets += 1
                            for row in decode(msg, rx, packets):
                                data.writerow(row)
                                count += 1
                log.writerow((now(), conn, "end"))
            except (OSError, TimeoutError, websockets.WebSocketException) as exc:
                errors += 1
                log.writerow((now(), conn, "interrupted"))
                print(type(exc).__name__, str(exc)[:123], flush=True)
                if errors >= (1 if probe else 8):
                    raise
                if now() < end:
                    await asyncio.sleep(min(10, max(0, (end - now()) / 1000)))
    print("complete", ack, packets, count, errors, flush=True)
    assert ack > 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--collect", action="store_true")
    asyncio.run(collect(cli.parse_args().probe))
