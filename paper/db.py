"""One elected writer. A fully separate read-only login sees only dashboard views."""

import gzip
import json
import os
import re
import time
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from . import BOOKS, DAY, HOUR, VERSION
from .ledger import Incomplete, book, replay

LOCK_ID = 5842617302
READ_ROLE = "paper_dashboard"
SCHEMA = """
CREATE SCHEMA IF NOT EXISTS sim;
REVOKE ALL ON SCHEMA sim FROM PUBLIC;
CREATE TABLE IF NOT EXISTS sim.runs (
    run text PRIMARY KEY, version text NOT NULL, created bigint NOT NULL, state jsonb NOT NULL,
    market bytea, last_seq bigint NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS sim.journal (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run text NOT NULL REFERENCES sim.runs, account text NOT NULL, ts bigint NOT NULL,
    kind text NOT NULL, symbol text NOT NULL, event jsonb NOT NULL,
    UNIQUE (run,account,ts,kind,symbol)
);
CREATE TABLE IF NOT EXISTS sim.timeline (
    run text NOT NULL REFERENCES sim.runs, slot bigint NOT NULL,
    kind text NOT NULL, tag text NOT NULL, payload jsonb NOT NULL, created bigint NOT NULL,
    PRIMARY KEY (run, kind, slot, tag)
);
CREATE TABLE IF NOT EXISTS sim.viewdata (
    run text NOT NULL REFERENCES sim.runs, tag text NOT NULL, payload jsonb NOT NULL,
    updated bigint NOT NULL, PRIMARY KEY (run, tag)
);
CREATE TABLE IF NOT EXISTS sim.outbox (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, run text NOT NULL REFERENCES sim.runs,
    dedup text NOT NULL, created bigint NOT NULL, body text NOT NULL, delivered bigint,
    retry bigint NOT NULL DEFAULT 0, attempts int NOT NULL DEFAULT 0, UNIQUE(run,dedup)
);
CREATE TABLE IF NOT EXISTS sim.alerts (
    run text NOT NULL REFERENCES sim.runs, code text NOT NULL, opened bigint NOT NULL,
    closed bigint, severity text NOT NULL, detail text NOT NULL, PRIMARY KEY (run,code,opened)
);
CREATE UNIQUE INDEX IF NOT EXISTS sim_one_active ON sim.alerts(run,code) WHERE closed IS NULL;
CREATE OR REPLACE VIEW sim.history AS
    SELECT run,slot,kind,tag,payload,created FROM sim.timeline
    WHERE kind IN ('daily','summary','intent','fills','depth','hour','decision','alpha','monthly','report');
CREATE OR REPLACE VIEW sim.transactions AS
    SELECT run,account,ts,kind,symbol,event->'cashflow' AS cashflow,event->'rate' AS rate,
           event->'price' AS price,event->'units' AS units,event->'fee' AS fee
      FROM sim.journal;
CREATE OR REPLACE VIEW sim.delivery AS
    SELECT run, max(delivered) AS last_sent,
           count(*) FILTER(WHERE delivered IS NULL AND created>=extract(epoch from now())-172800) AS pending,
           max(attempts) FILTER(WHERE delivered IS NULL AND created>=extract(epoch from now())-172800) AS attempts,
           count(*) FILTER(WHERE delivered IS NULL AND created<extract(epoch from now())-172800) AS expired,
           min(created) FILTER(WHERE delivered IS NULL AND created>=extract(epoch from now())-172800) AS oldest,
           max(retry) FILTER(WHERE delivered IS NULL AND created>=extract(epoch from now())-172800) AS retry
           FROM sim.outbox GROUP BY run;
"""


def run_id():
    s = os.getenv("PAPER_RUN", "r12-trial-01")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,39}", s):
        raise ValueError("Invalid PAPER_RUN")
    return s


def connect(url, reader=False):
    if not url:
        raise ValueError("Database not configured")
    return psycopg.connect(
        url,
        autocommit=True,
        connect_timeout=7,
        prepare_threshold=None,
        application_name="paper_web" if reader else "paper_worker",
        options="-c statement_timeout=15000 -c lock_timeout=5000"
        + (" -c default_transaction_read_only=on" if reader else ""),
    )


def role(conn, password):
    if len(password) < 28 or not password.isascii():
        raise ValueError("Use a strong DB_READER_PASSWORD")
    name = sql.Identifier(READ_ROLE)
    if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (READ_ROLE,)).fetchone():
        conn.execute(
            sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT").format(
                name
            )
        )
    # Client-side verifier: never send a plaintext role password as SQL text.
    verifier = conn.pgconn.encrypt_password(password.encode(), READ_ROLE.encode(), b"scram-sha-256")
    conn.execute(sql.SQL("ALTER ROLE {} PASSWORD {}").format(name, sql.Literal(verifier.decode())))
    conn.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only TO on").format(name))
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA sim TO {}").format(name))
    conn.execute(
        sql.SQL(
            "GRANT SELECT ON sim.history,sim.viewdata,sim.alerts,sim.delivery,sim.transactions TO {}"
        ).format(name)
    )


def pack(data):
    return gzip.compress(
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode(),
        compresslevel=3,
        mtime=0,
    )


def _check_books(rebuilt, saved, branch):
    if not isinstance(saved, dict) or saved.keys() != rebuilt.keys():
        raise Incomplete(f"{branch} account set mismatch")
    for name, b in rebuilt.items():
        for field in (
            "qty",
            "cost",
            "listing",
            "cash",
            "realized",
            "funding",
            "fees",
            "terminal",
            "trades",
        ):
            if not isinstance(saved[name], dict) or b[field] != saved[name].get(field):
                raise Incomplete(f"Reconstruction failed {branch}/{name}/{field}")


def _replay_shadow(books, rows, start, end):
    """Every committed hour has one row, including hours without trades or funding."""
    expected = start
    seen = set()
    for slot, tag, batch in rows:
        if slot != expected or tag or not isinstance(batch, list):
            raise Incomplete(f"Shadow checkpoint mismatch at {expected}")
        # A late funding event in this batch can refer to the prior hour.
        seen = {key for key in seen if key[0] == slot - HOUR}
        earliest = max(start, slot - HOUR)
        for name, event in batch:
            ts, kind = event["ts"], event["kind"]
            key = (ts, name, kind, event["symbol"])
            if (
                ts < earliest
                or ts not in (slot - HOUR, slot)
                or kind in ("cut", "add")
                and ts != slot - HOUR
                or kind == "terminal"
                and ts != slot
                or key in seen
            ):
                raise Incomplete(f"Invalid shadow event at {slot}")
            earliest = ts
            seen.add(key)
            replay(books[name], event)
        expected += HOUR
    if expected != end + HOUR:
        raise Incomplete("Shadow checkpoint incomplete")


class Store:
    def __init__(self, conn, run=None):
        self.conn = conn
        self.run = run or run_id()
        self.writer = False

    def elect(self):
        if not self.writer:
            self.writer = self.conn.execute(
                "SELECT pg_try_advisory_lock(%s)", (LOCK_ID,)
            ).fetchone()[0]
        return self.writer

    @contextmanager
    def atomic(self):
        if not self.writer:
            raise RuntimeError("Standby cannot write")
        with self.conn.transaction():
            yield

    def setup(self, initial, now, password=None):
        with self.atomic():
            self.conn.execute(SCHEMA)
            if password:
                role(self.conn, password)
            self.conn.execute(
                """INSERT INTO sim.runs (run,version,created,state)
                 VALUES (%s,%s,%s,%s) ON CONFLICT(run) DO NOTHING""",
                (self.run, VERSION, int(now), Jsonb(initial)),
            )
        return self.load()

    def load(self):
        v, state, market = self.conn.execute(
            "SELECT version,state,market FROM sim.runs WHERE run=%s", (self.run,)
        ).fetchone()
        if v != VERSION or set(state["books"]) != set(BOOKS):
            raise Incomplete("Run metadata mismatch")
        return state, json.loads(gzip.decompress(market)) if market else None

    def save(self, state, market=None):
        if not self.writer:
            raise RuntimeError("Standby cannot write")
        self.conn.execute(
            """UPDATE sim.runs SET state=%s,market=coalesce(%s,market),
                 last_seq=coalesce((SELECT max(seq) FROM sim.journal WHERE run=%s),0) WHERE run=%s""",
            (Jsonb(state), pack(market) if market else None, self.run, self.run),
        )

    def append(self, name, event):
        self.conn.execute(
            """INSERT INTO sim.journal (run,account,ts,kind,symbol,event)
                 VALUES (%s,%s,%s,%s,%s,%s)""",
            (self.run, name, event["ts"], event["kind"], event["symbol"], Jsonb(event)),
        )

    def journal_size(self):
        # Runs share an identity sequence. A sequence value is not a row count.
        return self.conn.execute(
            "SELECT count(*) FROM sim.journal WHERE run=%s", (self.run,)
        ).fetchone()[0]

    def verify(self, state):
        """Detect changed events, missing rows, stale checkpoints and accidental replays."""
        try:
            return self._verify(state)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise Incomplete("Malformed ledger or checkpoint") from exc

    def _verify(self, state):
        ledgers = {name: book() for name in BOOKS}
        shadow = state.get("shadow")
        if shadow is not None:
            start = shadow["start"]
            if start % DAY or not state["start"] <= start <= state["last_ts"]:
                raise Incomplete("Invalid shadow start")
            baseline = {name: book() for name in BOOKS}
        elif self.first_slot("shadow_events") is not None:
            raise Incomplete("Missing shadow checkpoint")
        last = 0
        count = 0
        with self.conn.transaction(), self.conn.cursor(name="restore") as cur:
            cur.execute(
                "SELECT seq,account,ts,kind,symbol,event FROM sim.journal WHERE run=%s ORDER BY seq",
                (self.run,),
            )
            for seq, name, ts, kind, symbol, event in cur:
                if (ts, kind, symbol) != (event["ts"], event["kind"], event["symbol"]):
                    raise Incomplete("Journal event identity mismatch")
                replay(ledgers[name], event)
                # Fork before the first paired hour's retirements and funding.
                # Never copy a cached opening balance into the verification path.
                if shadow is not None and ts < start:
                    replay(baseline[name], event)
                last = seq
                count += 1
        saved = self.conn.execute(
            "SELECT last_seq FROM sim.runs WHERE run=%s", (self.run,)
        ).fetchone()[0]
        if saved != last:
            raise Incomplete("Checkpoint sequence mismatch")
        _check_books(ledgers, state["books"], "primary")
        if shadow is not None:
            with self.conn.transaction(), self.conn.cursor(name="restore_shadow") as cur:
                cur.execute(
                    """SELECT slot,tag,payload FROM sim.timeline
                       WHERE run=%s AND kind='shadow_events' ORDER BY slot,tag""",
                    (self.run,),
                )
                end = state["last_ts"]
                if "halted" in shadow:
                    stop = shadow["halted"]
                    if (
                        not start < stop <= end
                        or shadow["asof"] != stop - HOUR
                        or not self.has("shadow_halt", stop)
                    ):
                        raise Incomplete("Invalid end of paired comparison")
                    end = stop - HOUR
                _replay_shadow(baseline, cur, start, end)
            _check_books(baseline, shadow["books"], "shadow")
        return count

    def add(self, kind, slot, data, tag="", now=None):
        self.conn.execute(
            """INSERT INTO sim.timeline(run,kind,slot,tag,payload,created)
              VALUES (%s,%s,%s,%s,%s,%s)""",
            (self.run, kind, slot, tag, Jsonb(data), int(now or time.time())),
        )

    def has(self, kind, slot, tag=""):
        return bool(
            self.conn.execute(
                "SELECT 1 FROM sim.timeline WHERE run=%s AND kind=%s AND slot=%s AND tag=%s",
                (self.run, kind, slot, tag),
            ).fetchone()
        )

    def first_slot(self, kind):
        return self.conn.execute(
            "SELECT min(slot) FROM sim.timeline WHERE run=%s AND kind=%s", (self.run, kind)
        ).fetchone()[0]

    def recent(self, kind, start=0, end=2**62):
        return [
            (t, key, z)
            for t, key, z in self.conn.execute(
                """SELECT slot,tag,payload FROM sim.timeline WHERE run=%s AND kind=%s
               AND slot BETWEEN %s AND %s ORDER BY slot,tag""",
                (self.run, kind, start, end),
            )
        ]

    def show(self, tag, data, now):
        self.conn.execute(
            """INSERT INTO sim.viewdata(run,tag,payload,updated) VALUES (%s,%s,%s,%s)
               ON CONFLICT(run,tag) DO UPDATE SET payload=EXCLUDED.payload,updated=EXCLUDED.updated""",
            (self.run, tag, Jsonb(data), int(now)),
        )

    def view(self, tag):
        row = self.conn.execute(
            "SELECT payload FROM sim.viewdata WHERE run=%s AND tag=%s", (self.run, tag)
        ).fetchone()
        return row[0] if row else None

    def notify(self, key, text, now):
        self.conn.execute(
            """INSERT INTO sim.outbox(run,dedup,body,created)
                      VALUES (%s,%s,%s,%s) ON CONFLICT (run,dedup) DO NOTHING""",
            (self.run, key, text, int(now)),
        )

    def issue(self, key, active, text, now, level="red"):
        """Edge-triggered, durable alerts. Repeated polls never enqueue duplicates."""
        opened = self.conn.execute(
            "SELECT opened FROM sim.alerts WHERE run=%s AND code=%s AND closed IS NULL",
            (self.run, key),
        ).fetchone()
        if active and not opened:
            self.conn.execute(
                "INSERT INTO sim.alerts(run,code,opened,severity,detail) VALUES(%s,%s,%s,%s,%s)",
                (self.run, key, int(now), level, text),
            )
            self.notify(f"alarm:{key}:{int(now)}", ("🔴 " if level == "red" else "🟠 ") + text, now)
        if not active and opened:
            self.conn.execute(
                "UPDATE sim.alerts SET closed=%s WHERE run=%s AND code=%s AND closed IS NULL",
                (int(now), self.run, key),
            )
            self.notify(f"clear:{key}:{opened[0]}", "🟢 已恢复 · " + text, now)

    def pending(self, now):
        return self.conn.execute(
            """WITH queue AS (
                 SELECT id,created,body,attempts,retry FROM sim.outbox
                  WHERE run=%s AND delivered IS NULL AND created>=%s)
               SELECT id,created,body,attempts FROM queue
                  WHERE NOT EXISTS (SELECT 1 FROM queue WHERE retry>%s)
                  ORDER BY id LIMIT 8""",
            (self.run, int(now) - 2 * DAY, int(now)),
        ).fetchall()

    def delivery(self, i, ok, now, delay):
        self.conn.execute(
            """UPDATE sim.outbox SET delivered=%s,attempts=attempts+1,retry=%s
                 WHERE run=%s AND id=%s AND delivered IS NULL""",
            (int(now) if ok else None, int(now + delay), self.run, i),
        )
