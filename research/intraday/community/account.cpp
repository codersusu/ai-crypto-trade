// Public data only. Sparse, one-position replay. No parameters are chosen here.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

using std::max;
using std::min;
using I = int32_t;
constexpr I DAY = 86400, INF = 2000000000;
constexpr double LOT = .001;
struct Tick {
  I o, h, l, c, dollars;
};
struct Minute {
  double close, quote, minimum, fund_sec, rate, fund_price, high, low, mark,
      proxy_error;
};
struct Order {
  double minute, side, stop, target, distance, reward, kind;
};
struct Day {
  double cash_delta, carry, nav, high, low, stress, margin, max_exposure;
  double gross, cost, fee, paid, received, turnover, settlements, proxy_error;
  double signals, overlap, attempts, stale, too_small, no_tape, no_capacity,
      partial;
  double entries, exits, open, exposed_seconds, trims, exit_wait, submin,
      barrier_conflicts;
};
struct Trade {
  double minute, side, entry, exit, want, lots, entry_px, exit_px, stop, target;
  double before, after, gross, cost, fee, paid, received, turnover, settlements,
      proxy_error;
  double high, low, first_partial, reason, close_request, parts, exit_wait,
      conflict;
};
struct Fill {
  double trade, second, lots, reference, price, fee, realized, cash, why,
      request;
};
static_assert(sizeof(Tick) == 5 * sizeof(I) && sizeof(Order) == 7 * 8 &&
              sizeof(Minute) == 10 * 8);
static_assert(sizeof(Day) == 32 * 8 && sizeof(Trade) == 28 * 8 &&
              sizeof(Fill) == 10 * 8);
enum Action {
  ENTRY = 0,
  TIME = 1,
  STRATEGY = 2,
  STOP = 3,
  TARGET = 4,
  PART = 5,
  PERIOD = 6,
  GAP = 7
};

I condition(const I *ptr, I n, I after) {
  if (n == 0)
    return INF;
  auto i = std::upper_bound(ptr, ptr + n, after / 60);
  return i == ptr + n ? INF : *i * 60;
}
struct Account {
  double fee, impact;
  bool adverse, volume;
  I fillcap, nfills = 0;
  Fill *journal;
  double cash = 1000., peak = 1000.;
  I capacity(const Tick &b, double price) const {
    if (b.o <= 0)
      return 0;
    if (!volume)
      return INF;
    return I(min(double(INF), std::floor(b.dollars * .01 / (price * LOT))));
  }
  double reference(const Tick &b, int sign) const {
    return (adverse ? (sign > 0 ? b.h : b.l) : b.o) * .0001;
  }
  bool fill(Trade &r, Day &d, I id, I t, I orderlots, int why, I request,
            const Tick &b) {
    double raw = reference(b, orderlots);
    double px = raw * (1 + (orderlots > 0 ? impact : -impact));
    double notional = std::abs(orderlots) * LOT * px;
    double f = notional * fee, slip = orderlots * LOT * (px - raw);
    r.turnover += notional;
    d.turnover += notional;
    r.cost += slip;
    d.cost += slip;
    r.fee += f;
    d.fee += f;
    double pnl = 0.;
    if (why == ENTRY)
      r.entry_px = px;
    else {
      pnl = -orderlots * LOT * (px - r.entry_px);
      r.exit_px += std::abs(orderlots) * px / r.lots;
      double gross =
          -orderlots * LOT * (raw - r.entry_px / (1 + r.side * impact));
      r.gross += gross;
      d.gross += gross;
      r.parts += 1;
    }
    cash += pnl - f;
    d.cash_delta += pnl - f;
    if (fillcap) {
      if (nfills >= fillcap)
        return false;
      journal[nfills++] = {
          double(id), double(t),   double(orderlots), raw, px, f, pnl,
          cash,       double(why), double(request)};
    }
    return true;
  }
  void risk(Day &d, Trade &r, const Minute &m, I live) {
    // Includes the entire minute of entry and of exit. Conservative bounds,
    // never used to generate orders. Mark and trade extrema are combined.
    double low_px = r.side > 0 ? m.low : m.high;
    double high_px = r.side > 0 ? m.high : m.low;
    double worst = cash + live * LOT * r.side * (low_px - r.entry_px);
    double best = cash + live * LOT * r.side * (high_px - r.entry_px);
    d.high = max(d.high, best);
    d.low = min(d.low, worst);
    peak = max(peak, best);
    d.stress = max(d.stress, 1 - worst / peak);
    double marked = live * LOT * m.high;
    d.margin = min(d.margin, worst - .10 * marked);
    d.max_exposure = max(d.max_exposure, marked / max(1e-8, worst));
    r.low = min(r.low, worst);
    r.high = max(r.high, best);
  }
  void settle(Day &d, Trade &r, const Minute &m, I live) {
    double pay = live * LOT * r.side * m.rate * m.fund_price;
    cash -= pay;
    d.cash_delta -= pay;
    r.paid += max(0., pay);
    d.paid += max(0., pay);
    r.received += max(0., -pay);
    d.received += max(0., -pay);
    r.settlements++;
    d.settlements++;
    double error = live * LOT * std::abs(m.rate) * m.proxy_error;
    r.proxy_error += error;
    d.proxy_error += error;
  }
};

extern "C" int replay(const double *args, const Tick *tape, const Minute *grid,
                      const Order *sig, const I *long_close,
                      const I *short_close, Day *days, Trade *trades,
                      Fill *fills, I *used) {
  const I start = I(args[0]) * DAY, stop = I(args[1]) * DAY, cut = stop - 300;
  const I delay = I(args[2]);
  Account a{args[3] / 10000.,
            args[4] / 10000.,
            args[5] != 0,
            args[6] != 0,
            I(args[7]),
            0,
            fills};
  const I norder = I(args[8]), nl = I(args[9]), ns = I(args[10]);
  const bool hold = args[11] != 0;
  I filled = 0;
  I ready = start;
  auto day = [=](I s) -> Day & { return days[(s - start) / DAY]; };
  for (I i = 0; i < norder; ++i) {
    auto &o = sig[i];
    I minute = I(o.minute);
    I decision = minute * 60;
    I entry = decision + delay;
    if (decision < start)
      continue;
    if (entry >= cut)
      break;
    Day &attempt = day(decision);
    ++attempt.signals;
    if (decision < ready) {
      attempt.overlap++;
      continue;
    }
    ++attempt.attempts;
    auto &b = grid[minute];
    if (!(b.close > 0 && b.quote > 0)) {
      ++attempt.stale;
      continue;
    }
    double budget = min(a.cash * .25, b.quote * .001);
    I want = I(std::floor(budget / (b.close * LOT)));
    if (want <= 0 || want * LOT * b.close + 1e-10 < b.minimum) {
      ++attempt.too_small;
      continue;
    }
    int side = I(o.side);
    ready =
        entry + 1; // do not send subsequent orders while this one is in flight
    auto &snap = tape[entry];
    if (!snap.o) {
      ++attempt.no_tape;
      continue;
    }
    I live = min(want, a.capacity(snap, a.reference(snap, side)));
    if (!live) {
      ++attempt.no_capacity;
      continue;
    }
    if (live < want)
      ++attempt.partial;
    if (live * LOT * b.close + 1e-10 < b.minimum)
      ++attempt.submin;
    Trade &r = trades[filled];
    r.minute = minute;
    r.side = side;
    r.entry = entry;
    r.want = want;
    r.lots = live;
    r.before = r.high = r.low = a.cash;
    r.first_partial = -1;
    Day &entry_day = day(entry);
    entry_day.entries++;
    if (!a.fill(r, entry_day, filled, entry, side * live, ENTRY, entry, snap))
      return -1;
    double px = r.entry_px;
    double sl = o.distance > 0 ? px - side * o.distance : o.stop;
    double risk = side * (px - sl);
    double tp = o.reward > 0 ? px + side * o.reward * risk : o.target;
    if (o.kind == 2) {
      sl = px * .96;
      tp = px * 1.01;
    }
#ifdef CHANNEL_REPLAY
    // Additional scripts only. With CHANNEL_REPLAY undefined the original
    // compiler input is unchanged (see test_channels.py).
    if (o.kind == 3) {
      sl = px * (1. - side * .004);
      tp = px * (1. + side * .005);
    }
    if (o.kind == 4 || o.kind == 8)
      sl = px * .985;
    I move_to_entry = INF;
    const double protect = (sl + 2. * tp) / 3.;
#endif
    r.stop = sl;
    r.target = tp;
    double half_level = px + side * risk;
    bool split = (o.kind == 1);
    I half = live / 2, part_due = INF;
    I due = cut;
    int reason = PERIOD;
#ifdef CHANNEL_REPLAY
    if (!hold && o.kind != 7 && o.kind != 8 && entry + 14400 < due) {
#else
    if (!hold && entry + 14400 < due) {
#endif
      due = entry + 14400;
      reason = TIME;
    }
    if (!hold) {
      I flag = side > 0 ? condition(long_close, nl, entry)
                        : condition(short_close, ns, entry);
      if (flag < INF && flag + delay < due) {
        due = flag + delay;
        reason = STRATEGY;
      }
    }
    // A price already beyond its prespecified stop or target is an
    // executed trade. Request a close, never delete this observation.
    if (((sl > 0 && side * (px - sl) <= 0) ||
         (tp > 0 && side * (tp - px) <= 0)) &&
        entry + 1 + delay < due) {
      due = entry + 1 + delay;
      reason = GAP;
    }
    I t = entry;
    while (t < stop && live) {
      I idx = t / 60;
      const auto &m = grid[idx];
      Day &d = day(t);
      I end = (idx + 1) * 60;
      a.risk(d, r, m, live);
      I from = t;
      for (; t < end && live; ++t) {
        if (t == m.fund_sec && t > entry) {
          a.settle(d, r, m, live);
          a.risk(d, r, m, live);
        }
#ifdef CHANNEL_REPLAY
        // At the new UTC quarter-hour the last closed price is available.
        if (o.kind == 5 && t % 900 == 0 && t > entry && t + delay < due &&
            m.close > 0 && side * (m.close - px) > .01 * px) {
          due = t + delay;
          reason = STRATEGY;
        }
        if (o.kind == 6 && t >= move_to_entry)
          sl = px;
#endif
        const auto &tick = tape[t];
        if (t >= due) {
          I n = min(live, a.capacity(tick, a.reference(tick, -side)));
          if (n) {
            if (!a.fill(r, d, filled, t, -side * n, reason, due, tick))
              return -1;
            live -= n;
            if (live)
              a.risk(d, r, m, live);
          }
          if (live) {
            d.exit_wait++;
            r.exit_wait++;
          }
          continue;
        }
        if (t >= part_due) {
          I n = min(half, a.capacity(tick, a.reference(tick, -side)));
          if (n) {
            if (!a.fill(r, d, filled, t, -side * n, PART, part_due, tick))
              return -1;
            ++d.trims;
            live -= n;
            half -= n;
            if (r.first_partial < 0)
              r.first_partial = t;
            sl = px;
            a.risk(d, r, m, live);
          }
          if (half == 0) {
            part_due = INF;
            split = false;
            sl = px;
          }
        }
        if (!tick.o)
          continue;
        double adverse = side > 0 ? tick.l * .0001 : tick.h * .0001;
        double positive = side > 0 ? tick.h * .0001 : tick.l * .0001;
#ifdef CHANNEL_REPLAY
        // Examine only ticks after the entry second. A protective change
        // triggered during a bar is effective after that bar + latency.
        if (o.kind == 6 && t > entry && side * (positive - protect) >= -1e-9)
          move_to_entry = min(move_to_entry, (t / 900 + 1) * 900 + delay);
#endif
        bool stop_hit = sl > 0 && side * (adverse - sl) <= 1e-9;
        bool gain_hit = t > entry && tp > 0 && side * (positive - tp) >= -1e-9;
        bool half_hit =
            t > entry && split && side * (positive - half_level) >= -1e-9;
        if (stop_hit && (gain_hit || half_hit)) {
          ++d.barrier_conflicts;
          ++r.conflict;
        }
        I next = t + 1 + delay;
        if (next >= due)
          continue;
        if (stop_hit) {
          due = next;
          reason = STOP;
        } else if (half_hit) {
          part_due = min(part_due, next);
        } else if (gain_hit && !split) {
          due = next;
          reason = TARGET;
        }
      }
      d.exposed_seconds += t - from;
      if (live && t % DAY == 0) {
        d.open = live * side;
        d.carry = live * LOT * side * (m.mark - px);
      }
    }
    if (live)
      return -2;
    r.exit = t - 1;
    r.after = a.cash;
    r.reason = reason;
    r.close_request = due;
    auto &end_day = day(t - 1);
    end_day.exits++;
    a.peak = max(a.peak, a.cash);
    end_day.stress = max(end_day.stress, 1 - a.cash / a.peak);
    end_day.low = min(end_day.low, a.cash);
    end_day.high = max(end_day.high, a.cash);
    if (a.cash <= 0 || !std::isfinite(a.cash))
      return -3;
    ++filled;
    ready = t;
    if (hold)
      break;
  }
  double cash = 1000.;
  for (I i = 0; i < (stop - start) / DAY; ++i) {
    Day &d = days[i];
    cash += d.cash_delta;
    d.nav = cash + d.carry;
    d.high = max(d.high, d.nav);
    d.low = min(d.low, d.nav);
    d.margin = min(d.margin, d.nav);
  }
  used[0] = filled;
  used[1] = a.nfills;
  if (std::abs(a.cash - cash) > .00001)
    return -4;
  return 0;
}
