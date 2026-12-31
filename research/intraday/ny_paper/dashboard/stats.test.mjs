import assert from 'node:assert/strict';
import test from 'node:test';
import { summarize } from './stats.js';

const M = 60_000;
const base = Date.UTC(2026, 11, 30, 15);
const date = (t) => new Date(t).toISOString().slice(0, 10);
const timing = (signal) => ({ signal, entry: signal + M, exit: signal + 481 * M });

function cash(t, opening, group = 'no_signal') {
  const closed = group !== 'pending';
  const capital = { BOOK: opening };
  return {
    day: date(t),
    capital,
    timing: timing(t),
    group,
    closed,
    ticket: null,
    final: closed ? { closing: capital, finished: t + 15_000, pending: [] } : null,
  };
}

function session(t, opening, equity, closed = true) {
  const day = cash(t, opening);
  const end = day.timing.exit + 500;
  const account = {
    opened: 2,
    left: closed ? 0 : 2,
    start: t + M + 500,
    end: closed ? end : null,
    balance: equity,
    cash: closed ? equity : opening - 1,
    commission: 1,
    extra: 0,
    funding: -0.25,
    missing: [],
  };
  if (!closed) account.marked = { pnl: equity - account.cash, nav: equity };
  return {
    ...day,
    closed,
    group: 'major',
    ticket: {},
    accounts: { BOOK: account },
    final: closed ? { closing: { BOOK: equity }, finished: end + 65_000, pending: [] } : null,
    history: {
      BOOK: [
        [t + M + 500, opening - 1],
        [t + 2 * M, equity],
      ],
    },
    pending: [],
  };
}

const summarizeDays = (days, generated = base + 10 * 86400_000, model = 'BOOK') =>
  summarize({ days, generated, missing: [] }, model);

test('sort without mutation, persist the high-water mark and include booked live costs', () => {
  const a = session(base, 1000, 1100);
  const b = session(base + 86400_000, 1100, 960);
  const c = session(base + 2 * 86400_000, 960, 980, false);
  a.history.BOOK = [
    [base + 2 * M, 1200],
    [base + M, 1020],
  ];
  b.history.BOOK = [[base + 86400_000 + M, 900]];
  c.accounts.BOOK.funding = 0.75;
  const days = [c, a, b];
  const before = structuredClone(days);
  const s = summarizeDays(days);
  assert.deepEqual(days, before);
  assert.deepEqual(
    s.days.map((day) => day.day),
    [a.day, b.day, c.day]
  );
  assert.equal(s.initial, 1000);
  assert.equal(s.equity, 980);
  assert.equal(s.pnl, -20);
  assert.equal(s.returnRate, -0.02);
  assert.equal(s.closedEquity, 960);
  assert.equal(s.closedPnl, -40);
  assert.equal(s.drawdown, 0.25); // 1200 -> 900, not a reset to 1100
  assert.deepEqual([s.settled, s.trades, s.wins, s.winRate], [2, 2, 1, 0.5]);
  assert.deepEqual([s.fees, s.extra, s.funding], [3, 0, 0.25]);
  assert.deepEqual([s.today, s.unrealized], [20, 21]);
  assert.equal(s.days[1].returnRate, -140 / 1100);
  assert.equal(s.days[1].cumulative, -0.04);
  assert.equal(s.complete, true);
  assert.deepEqual(s.days[0].points, [
    [base, 1000],
    [base + M, 1020],
    [base + 2 * M, 1200],
    [a.final.finished, 1100],
  ]);
  assert.deepEqual(s.days[2].points.at(-1), c.history.BOOK.at(-1));
});

test('no signal, filtered, unfilled and waiting days are not trades', () => {
  const a = cash(base, 1000);
  const b = cash(base + 86400_000, 1000, 'range_filter');
  const c = session(base + 2 * 86400_000, 1000, 1000);
  Object.assign(c.accounts.BOOK, { opened: 0, commission: 0, funding: 0, end: null });
  c.history.BOOK = [];
  const d = cash(base + 5 * 86400_000, 1000, 'pending');
  const generated = d.timing.signal - 30 * M;
  const s = summarizeDays([a, b, c, d], generated);
  assert.deepEqual([s.trades, s.wins, s.winRate, s.settled], [0, 0, null, 3]);
  assert.deepEqual([s.today, s.unrealized, s.fees, s.drawdown], [0, 0, 0, 0]);
  assert.equal(s.complete, true);
  assert.deepEqual(s.days[0].points, [
    [base, 1000],
    [a.final.finished, 1000],
  ]);
  assert.deepEqual(s.days.at(-1).points, [[generated, 1000]]);
});

test('a single live day carries opening cash as the closed balance, without forecasting exit', () => {
  const d = session(base, 1200, 1190, false);
  const s = summarizeDays([d], base + 3 * M);
  assert.deepEqual([s.closedEquity, s.closedPnl, s.settled, s.trades], [1200, 0, 0, 0]);
  assert.deepEqual([s.equity, s.today, s.unrealized, s.winRate], [1190, -10, -9, null]);
  assert.equal(s.days[0].points.at(-1)[0], base + 2 * M);
  assert.equal(s.complete, true);
});

test('only the selected model counts, including funding credit and extra friction', () => {
  const d = session(base, 1000, 1200);
  for (const model of ['MINUTE', 'FLOW']) {
    d.capital[model] = 1100;
    d.final.closing[model] = 1095;
    d.accounts[model] = { ...d.accounts.BOOK, balance: 1095, cash: 1095, extra: 0.6, funding: 2 };
    d.history[model] = [[d.accounts[model].end, 1095]];
    const s = summarizeDays([d], d.final.finished, model);
    assert.deepEqual([s.initial, s.equity, s.trades, s.winRate, s.pnl], [1100, 1095, 1, 0, -5]);
    assert.deepEqual([s.fees, s.extra, s.funding], [1, 0.6, 2]);
    assert.equal(s.days[0].points.length, 2); // no duplicate settlement mark
  }
});

test('missing mark is not flat cash, and known funding and commissions are retained', () => {
  const d = session(base, 1000, 1010, false);
  Object.assign(d.accounts.BOOK, { balance: null, marked: undefined });
  delete d.history;
  const s = summarizeDays([d]);
  assert.equal(s.complete, false);
  for (const field of ['equity', 'pnl', 'returnRate', 'today', 'unrealized']) {
    assert.equal(s[field], null);
  }
  assert.equal(s.days[0].cumulative, null);
  assert.deepEqual([s.fees, s.funding, s.closedPnl], [1, -0.25, 0]);
  assert.deepEqual(s.days[0].points, [[base, 1000]]);
});

test('latest point per minute wins, including settlement; ignore future observations', () => {
  const d = session(base, 1000, 950);
  d.history.BOOK = [
    [base + M + 1, 2500],
    [base + M + 999, 1000],
    [base + M, 700],
    [d.final.finished - 1, 1600],
    [d.final.finished + 1, 10],
  ];
  const s = summarizeDays([d], d.final.finished);
  assert.equal(s.drawdown, 0.05);
  assert.equal(s.complete, false);
  assert.ok(s.days[0].points.every(([t]) => t <= d.final.finished));
  assert.deepEqual(s.days[0].points.at(-1), [d.final.finished, 950]);
});

test('missing sessions or booked legs, stale marks and unsettled funding flag partial data', () => {
  const d = session(base, 1000, 1010, false);
  assert.equal(summarize({ days: [d], missing: ['2026-12-29'] }, 'BOOK').complete, false);
  for (const overrides of [{ stale: true }, { pending: [base + M] }]) {
    assert.equal(summarizeDays([{ ...d, ...overrides }]).complete, false);
  }
  d.accounts.BOOK.missing.push(base + M);
  assert.equal(summarizeDays([d]).complete, false);
  delete d.accounts.BOOK.funding;
  assert.equal(summarizeDays([d]).funding, null);
  assert.equal(summarizeDays([cash(base, 1000, 'missed_window')]).complete, false);
});

test('empty, unknown or absent model is never silently assigned the BOOK performance', () => {
  const empty = summarizeDays([]);
  assert.equal(empty.complete, false);
  assert.deepEqual([empty.equity, empty.pnl, empty.winRate, empty.drawdown], [null, null, null, null]);
  const d = session(base, 1000, 1020);
  d.capital.FLOW = 1000;
  const s = summarizeDays([d], d.final.finished, 'FLOW');
  assert.equal(s.equity, null);
  assert.equal(s.complete, false);
  assert.throws(() => summarize({ days: [d] }, 'bad'), RangeError);
});
