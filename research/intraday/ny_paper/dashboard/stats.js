// Model-specific accounting over the immutable NY8 report. No shadow orders,
// paired reference fills, estimated exit charges or unposted funding are booked.
const finite = Number.isFinite;
const number = (value) => (finite(value) ? value : null);
const diff = (x, y) => (finite(x) && finite(y) ? x - y : null);
const rate = (x, base) => (finite(x) && base > 0 ? (x - base) / base : null);
const minute = (t) => Math.floor(t / 60_000);

function observations(d, model, account, opening, equity, cutoff) {
  // report.curve already retains the last observation of each minute. Keep
  // that convention even when replaying an unsorted or partially merged series.
  const minutes = new Map();
  let complete = true;
  for (const point of d.history?.[model] ?? []) {
    if (!Array.isArray(point) || !finite(point[0]) || !finite(point[1]) || point[0] > cutoff) {
      complete = false;
      continue;
    }
    const [t, nav] = point;
    const key = minute(t);
    if (!minutes.has(key) || minutes.get(key)[0] <= t) minutes.set(key, [t, nav]);
  }
  const points = [...minutes.values()].sort((a, b) => a[0] - b[0]);
  const tail = points.at(-1);
  if (account?.opened > 0 && !tail) complete = false;

  // Anchor at the signal (before any fill). During preflight the ledger has
  // already been opened but the signal time itself has not yet arrived.
  const signal = number(d.timing?.signal) ?? number(d.timing?.entry) ?? cutoff;
  const start = Math.min(signal, cutoff, points[0]?.[0] ?? Infinity);
  if (finite(opening) && (!points.length || start < points[0][0])) {
    points.unshift([start, opening]);
  }

  // A final cash settlement can differ from the last mark. Never substitute
  // the scheduled exit time for an actual close or extend a live position.
  if (d.closed && finite(equity)) {
    const end = number(d.final?.finished) ?? number(account?.end) ?? number(d.finished);
    const missingEnd = !tail || tail[0] < account?.end || Math.abs(tail[1] - equity) > 0.0000005;
    if (missingEnd && finite(end) && end <= cutoff && end >= (points.at(-1)?.[0] ?? -Infinity)) {
      if (points.at(-1)?.[0] === end) points.pop();
      points.push([end, equity]);
    } else if (missingEnd && tail && tail[1] !== equity) {
      complete = false;
    }
  }
  return { points, complete };
}

/**
 * Values are USDT, except counts and fractional rates (including cumulative
 * and positive maximum drawdown). "today" means the last report session.
 * Missing values stay null. A live or waiting day alone is not a data gap.
 */
export function summarize(data, model) {
  if (!['BOOK', 'MINUTE', 'FLOW'].includes(model)) throw new RangeError('Unknown NY8 model');
  const records = [...(data?.days ?? [])].sort((a, b) => a.day.localeCompare(b.day));
  const cutoff = number(data?.generated) ?? Date.now();
  const initial = number(records[0]?.capital?.[model]);
  let complete = initial !== null && !data?.missing?.length;
  let settled = 0,
    wins = 0,
    trades = 0;
  let closedEquity = initial,
    peak = initial,
    drawdown = null,
    unrealized = null;
  const costs = { commission: 0, extra: 0, funding: 0 };
  const days = [];

  for (const d of records) {
    const closed = d.closed === true;
    const opening = number(d.capital?.[model]);
    const a = d.accounts?.[model] ?? d.final?.accounts?.[model];
    const cashDay =
      !d.ticket &&
      !a &&
      !d.accounts &&
      (['pending', 'no_signal', 'range_filter'].includes(d.group) || (closed && d.final?.legs === 0));
    const flat = cashDay || a?.left === 0;
    const marked = number(a?.balance) ?? number(a?.marked?.nav);
    const equity =
      (closed ? number(d.final?.closing?.[model]) : null) ??
      marked ??
      (cashDay ? opening : flat ? number(a?.cash) : null);
    const pnl = diff(equity, opening);
    unrealized = flat ? 0 : (number(a?.marked?.pnl) ?? diff(equity, a?.cash));
    const series = observations(d, model, a, opening, equity, cutoff);
    const risk = d.final?.risk?.[model];
    if (
      !series.complete ||
      pnl === null ||
      unrealized === null ||
      d.stale ||
      d.pending?.length ||
      d.final?.pending?.length ||
      a?.missing?.length ||
      risk?.partial_unknown ||
      risk?.gaps ||
      (days.length && opening !== closedEquity) ||
      (cashDay && !['pending', 'no_signal', 'range_filter'].includes(d.group))
    ) {
      complete = false;
    }
    for (const key of Object.keys(costs)) {
      if (cashDay) continue;
      if (!finite(a?.[key])) {
        costs[key] = null;
        complete = false;
      } else if (costs[key] !== null) {
        costs[key] += a[key];
      }
    }

    if (closed) {
      settled++;
      closedEquity = equity;
      if (a?.opened > 0 && pnl !== null) {
        trades++;
        if (pnl > 0) wins++;
      }
    }
    // Keep the running peak across NY sessions, including the initial cash.
    // The opening anchor is a baseline, not a separate intraminute mark.
    for (const [i, [t, nav]] of series.points.entries()) {
      const next = series.points[i + 1];
      if (next && minute(next[0]) === minute(t)) continue;
      peak = Math.max(peak ?? nav, nav);
      if (peak > 0) drawdown = Math.max(drawdown ?? 0, (peak - nav) / peak);
    }
    days.push({
      day: d.day,
      opening,
      equity,
      pnl,
      returnRate: rate(equity, opening),
      cumulative: rate(equity, initial),
      closed,
      points: series.points,
    });
  }

  const last = days.at(-1);
  const equity = last?.equity ?? null;
  return {
    initial,
    equity,
    pnl: diff(equity, initial),
    returnRate: rate(equity, initial),
    closedEquity,
    closedPnl: diff(closedEquity, initial),
    drawdown,
    winRate: trades ? wins / trades : null,
    wins,
    trades,
    settled,
    fees: last ? costs.commission : null,
    extra: last ? costs.extra : null,
    funding: last ? costs.funding : null,
    today: last?.pnl ?? null,
    unrealized,
    complete,
    days,
  };
}
