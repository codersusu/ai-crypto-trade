// Event replay for two constrained passive mechanisms. Strict penetration
// is a model of execution, never an exchange receipt. No candle-touch fills.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using I = int32_t;
using std::max;
using std::min;
constexpr int DAY = 86400, RESET = 14400, OFF = 1000000000;
constexpr double STEP = 0.001, SCALE = 10000.;
struct Second {
  I o, h, l, c, dollars;
};
struct Minute {
  double close, quote, minimum, on, rate, px, hi, lo, mark, error;
};
struct Day {
  double nav, gross, fees, impact, funding, turn, volume_passive, settlements,
      price_error, entries, flat, forced, cross, partial, submin, pending,
      eligible, reject, stale, too_small, strict_miss, capacity_skip, ambiguous,
      cancel_risk, inventory, exposure_seconds, peak, trough, stress,
      max_exposure, margin_min, carry, passive_pnl, force_pnl, cross_pnl,
      current_fills, maker, opened_long, paired;
};
struct Fill {
  double second, order, submit, units, raw, px, fee, cash, why, capacity,
      wanted, ref, reference_time, basis, entry;
};
static_assert(sizeof(Second) == 20 && sizeof(Minute) == 80);
static_assert(sizeof(Fill) == 15 * 8 && sizeof(Day) == 39 * 8);
enum Action { OPEN = 0, PAIR, FLATTEN, CROSS };
struct Quote {
  int dir = 0, qty = 0, order = 0, arrive = 0, ref_time = 0;
  double raw = 0., reference = 0.;
  bool valid = false;
  bool touch(const Second &s) const {
    return valid &&
           (dir > 0 ? s.l / SCALE <= raw + 1e-8 : s.h / SCALE >= raw - 1e-8);
  }
  bool through(const Second &s, bool any) const {
    if (!valid)
      return false;
    return dir > 0 ? (any ? s.l : s.h) / SCALE < raw - 1e-8
                   : (any ? s.h : s.l) / SCALE > raw + 1e-8;
  }
};
struct Model {
  const Second *s;
  const Minute *m;
  Fill *out;
  const int cap, lag;
  const double maker, taker, extra, share, tick;
  const bool pmm, any;
  int written = 0, pos = 0, entry = -1, center_time = -1, send = OFF,
      force = OFF, forced_type = FLATTEN, force_order = -1, last_sec = -DAY,
      cancel_until = -1;
  double cash = 1000., basis = 0., pivot = 0., last = 0., running_high = 1000.;
  Quote bid{}, ask{}, opposite{};
  double round_price(double px, int sign) const {
    double step = tick;
    if (step == 0.)
      step = std::pow(10., std::floor(std::log10(px)) - 4);
    double units = px / step;
    return step *
           (sign > 0 ? std::floor(units + 1e-8) : std::ceil(units - 1e-8));
  }
  void cancel() {
    bid = {};
    ask = {};
  }
  int room(double raw, int t) const {
    return int(
        min(double(OFF), std::floor(s[t].dollars * share / (STEP * raw))));
  }
  void new_quotes(int now, Day &d) {
    cancel();
    send = OFF;
    const auto &b = m[now / 60];
    if (!pmm && pos && pivot <= 0.)
      return;
    if ((!pos && !(b.quote > 0 && b.close > 0)) ||
        (pmm && (!last || now - last_sec > 60)) || (!pmm && pivot <= 0.)) {
      d.stale++;
      return;
    }
    const double center = pmm ? last : pivot;
    const int time = pmm ? last_sec : center_time;
    const double gap = pmm ? .001 : .005;
    for (int dir : {1, -1}) {
      if (dir * pos > 0)
        continue;
      const double px =
          round_price(pos && !pmm ? center : center * (1 - dir * gap), dir);
      if (!(px > 0))
        continue;
      int qty =
          pos ? std::abs(pos)
              : int(std::floor(min(.25 * cash, b.quote * .001) / (px * STEP)));
      if (qty <= 0 || (!pos && qty * STEP * px + 1e-9 < b.minimum)) {
        d.too_small++;
        continue;
      }
      Quote &q = dir > 0 ? bid : ask;
      q = Quote{dir, qty, now, now + lag, time, px, center, true};
      d.pending++;
    }
  }
  void arrived(Quote &q, int t, Day &d) {
    if (!q.valid || t != q.arrive)
      return;
    if (!last || t - last_sec > 60) {
      d.stale++;
      q.valid = false;
      if (!pmm && pos)
        send = t + 1;
    } else if (q.dir * (last - q.raw) < .0002 * last - 1e-10) {
      d.reject++;
      q.valid = false;
      if (pos && !pmm) {
        force = t;
        forced_type = CROSS;
        force_order = q.order;
      }
    } else
      d.eligible++;
  }
  void risk(int t, Day &d) {
    if (!pos)
      return;
    const auto &a = m[t / 60];
    double bad = cash + pos * STEP * ((pos > 0 ? a.lo : a.hi) - basis);
    double good = cash + pos * STEP * ((pos > 0 ? a.hi : a.lo) - basis);
    d.peak = max(d.peak, good);
    d.trough = min(d.trough, bad);
    running_high = max(running_high, good);
    d.stress = max(d.stress, 1 - bad / running_high);
    d.max_exposure =
        max(d.max_exposure, std::abs(pos) * STEP * a.hi / max(1e-8, bad));
    d.margin_min = min(d.margin_min, bad - .01 * std::abs(pos) * STEP * a.hi);
  }
  bool fill(int t, Day &d, const Quote &q, int why) {
    // All maker prints at the posted price, with no price improvement.
    bool passive = why <= PAIR;
    double raw = passive ? q.raw : s[t].o / SCALE;
    int avail = room(raw, t), qty = min(q.qty, avail);
    if (qty <= 0) {
      d.capacity_skip++;
      return false;
    }
    if (qty < q.qty)
      d.partial++;
    double amount = qty * STEP;
    double px = raw * (1 + (passive ? 0. : extra * q.dir));
    double fee = amount * px * (passive ? maker : taker);
    double comp = (why == OPEN) ? 0. : (basis - raw) * q.dir * amount;
    double cost = (px - raw) * q.dir * amount;
    cash += comp - cost - fee;
    if (why == OPEN) {
      basis = px;
      entry = t;
      d.entries++;
      if (q.dir > 0)
        d.opened_long++;
      if (amount * px + 1e-9 < m[q.order / 60].minimum)
        d.submin++;
    }
    if (why == PAIR)
      d.passive_pnl += comp;
    if (why == FLATTEN)
      d.force_pnl += comp;
    if (why == CROSS)
      d.cross_pnl += comp;
    if (passive) {
      d.volume_passive += amount * px;
      d.maker++;
    }
    d.current_fills++;
    d.gross += comp;
    d.fees += fee;
    d.impact += cost;
    d.turn += amount * px;
    if (written < cap) {
      out[written] = Fill{double(t),
                          double(q.order),
                          double(q.arrive),
                          double(q.dir * qty),
                          raw,
                          px,
                          fee,
                          cash,
                          double(why),
                          double(avail),
                          double(q.qty),
                          q.reference,
                          double(q.ref_time),
                          basis,
                          double(entry)};
    }
    written++;
    pos += q.dir * qty;
    if (!pos) {
      d.flat++;
      if (why == PAIR)
        d.paired++;
      if (why == FLATTEN)
        d.forced++;
      if (why == CROSS)
        d.cross++;
      force = OFF;
      basis = 0;
      entry = -1;
    }
    return true;
  }
  void trade(int t, Day &d) {
    if (force < OFF) {
      if (t < force || !s[t].o)
        return;
      Quote q{pos > 0 ? -1 : 1,
              std::abs(pos),
              force_order,
              force,
              -1,
              0.,
              0.,
              true};
      if (fill(t, d, q, forced_type) && !pos && !pmm)
        send = t + 1;
      return;
    }
    if (!s[t].o)
      return;
    bool buy = bid.valid && t >= bid.arrive && bid.through(s[t], any);
    bool sell = ask.valid && t >= ask.arrive && ask.through(s[t], any);
    if (!buy && !sell) {
      if ((t >= bid.arrive && bid.touch(s[t])) ||
          (t >= ask.arrive && ask.touch(s[t])))
        d.strict_miss++;
      return;
    }
    if (buy && sell) {
      d.ambiguous++;
      return;
    }
    Quote &q = buy ? bid : ask;
    bool open = !pos;
    if (!fill(t, d, q, open ? OPEN : PAIR))
      return;
    if (open || !pos) {
      if (open) {
        opposite = buy ? ask : bid;
        cancel_until = t + lag;
        // Count possible same-second fills separately from the proxy ledger.
        if (opposite.touch(s[t])) {
          d.cancel_risk++;
          opposite.valid = false;
        }
      }
      cancel();
      if (!pmm)
        send = t + 1;
    } else
      q.qty = std::abs(pos);
  }
  int simulate(int left, int end, Day *days) {
    const int start = left * DAY, cut = end * DAY - 60;
    for (int j = max(0, start - 60); j < start; j++)
      if (s[j].o) {
        last = s[j].c / SCALE;
        last_sec = j;
      }
    for (int t = start; t < end * DAY; t++) {
      auto &d = days[t / DAY - left];
      const auto &a = m[t / 60];
      if (t % DAY == 0)
        d.peak = d.trough = d.margin_min = cash;
      // Settlement occurs before a same-second fill.
      if (pos && a.on == t) {
        double funding = -pos * STEP * a.rate * a.px;
        cash += funding;
        d.funding += funding;
        d.settlements++;
        d.price_error += std::abs(pos) * STEP * std::abs(a.rate) * a.error;
      }
      if (t % RESET == 0 || t == cut) {
        cancel();
        send = OFF;
        pivot = (a.close > 0 && a.quote > 0) ? a.close : 0.;
        center_time = t - 1;
        if (pos && force == OFF) {
          force_order = t;
          force = t + lag;
          forced_type = FLATTEN;
        } else if (!pos)
          send = t;
      }
      if (t < cut && force == OFF &&
          ((pmm && !(t % 15)) || (!pmm && t == send)))
        new_quotes(t, d);
      arrived(bid, t, d);
      arrived(ask, t, d);
      if (t <= cancel_until && opposite.valid && s[t].o &&
          opposite.touch(s[t])) {
        d.cancel_risk++;
        opposite.valid = false;
      }
      bool held = pos != 0;
      if (held && (t % 60 == 0 || s[t].o))
        risk(t, d);
      trade(t, d);
      if (pos && !held)
        risk(t, d);
      if (held || pos)
        d.exposure_seconds++;
      if (!(cash > 0.))
        return 2;
      if (s[t].o) {
        last = s[t].c / SCALE;
        last_sec = t;
      }
      if (t % DAY == DAY - 1) {
        d.inventory = pos;
        d.carry = pos * STEP * (a.mark - basis);
        d.nav = cash + d.carry;
        d.peak = max(d.peak, d.nav);
        d.trough = min(d.trough, d.nav);
        running_high = max(running_high, d.peak);
        d.stress = max(d.stress, 1 - d.nav / running_high);
      }
    }
    return pos ? 1 : 0;
  }
};
extern "C" int run_grid(const double *x, const Second *s, const Minute *m,
                        Day *d, Fill *f, int *n) {
  Model sim{s,          m,          f,    int(x[2]), int(x[3]), x[4] / 1e4,
            x[5] / 1e4, x[6] / 1e4, x[7], x[8],      x[9] != 0, x[10] != 0};
  int code = sim.simulate(int(x[0]), int(x[1]), d);
  *n = sim.written;
  return code;
}
