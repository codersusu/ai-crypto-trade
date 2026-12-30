// Chronological, flat-to-flat USD-M linear futures accounting. The caller
// supplies the decisions. There is no symbol selection inside the simulator.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
using std::max;
using std::min;
using i64 = std::int64_t;
constexpr double BP = .0001;
enum Field {
  BEFORE,
  AFTER,
  STATUS,
  ASK,
  ORDER,
  LOTS,
  QTY,
  ENTRY,
  EXIT,
  NOTIONAL,
  EXPOSURE,
  TURNOVER,
  GROSS,
  COMMISSION,
  FRICTION,
  PAID,
  RECEIVED,
  FUNDING,
  EVENTS,
  PROXIES,
  BOUND,
  PENALTY,
  NET,
  NET_BP,
  PARTS,
  WAIT,
  END_MIN,
  LOW,
  HIGH,
  LOCAL_DD,
  MARGIN,
  RISK_MIN,
  CONFLICT,
  FORCED,
  UNFUNDED,
  FLAG,
  BANKRUPT,
  NS
};
enum Input {
  SIDE,
  REF,
  STEP,
  FLOOR_DOLLARS,
  TERM,
  LAST,
  SHRINK,
  ALT,
  PERMITTED,
  NI
};
enum Parameter {
  FEE,
  SLIP,
  LAG,
  SHARE,
  STYLE,
  PAY,
  RESIZE,
  ALT_MIN,
  SEVERE,
  BUDGET,
  FIXED,
  NP
};
enum Quote { VWAP = 0, BAD = 1, LEGACY = 2, OPEN = 3, BBO = 4 };
enum Status {
  OK = 0,
  BLOCKED = 1,
  MINIMUM = 2,
  CAPACITY = 3,
  PARTICIPATION = 4,
  DISABLED = 5,
  AFTER_LOSS = 6
};
constexpr int durations[] = {0, 240, 420, 480};
inline i64 lots(double amount, double step) {
  return static_cast<i64>(std::floor(amount / step + 1e-10));
}
inline double price(const double *b, int side, int style) {
  if (style == VWAP)
    return b[1];
  if (style == BAD)
    return side == 1 ? max(b[0], b[1]) : min(b[0], b[1]);
  return b[0];
}
inline void range(double *s, double hi, double lo, double &peak) {
  s[HIGH] = max(s[HIGH], hi);
  s[LOW] = min(s[LOW], lo);
  peak = max(peak, hi);
  s[LOCAL_DD] = max(s[LOCAL_DD], 1 - lo / peak);
}
extern "C" int
run_pool(i64 n, i64 market_n, int hidx, double capital, int fields, int nin,
         int npar, const i64 *pick, const double *inputs, const double *cfg,
         const i64 *offsets, const i64 *hours, const double *quote,
         const double *mark, const double *fund, const signed char *conflicts,
         double *out, int band_len, double *band, const double *tape) {
  if ((band_len && (!band || n != 1)) || (tape && n != 1))
    return -9;
  if (fields != NS || nin != NI || npar != NP || hidx < 1 || hidx > 3)
    return -1;
  const int lag = static_cast<int>(cfg[LAG]),
            style = static_cast<int>(cfg[STYLE]);
  if ((lag != 1 && lag != 6) || style < 0 || style > BBO ||
      (style == BBO && (tape || lag != 1)))
    return -2;
  const double fee = cfg[FEE] * BP, slip = cfg[SLIP] * BP, cost = fee + slip,
               participation = cfg[SHARE];
  const int target = durations[hidx] + lag;
  double cash = capital;
  for (i64 row = 0; row < n; ++row) {
    i64 i = pick[row];
    if (i < 0 || i >= market_n)
      return -3;
    const double *a = inputs + NI * i;
    double *s = out + NS * row;
    s[BEFORE] = s[AFTER] = s[LOW] = s[HIGH] = cash;
    s[MARGIN] = std::numeric_limits<double>::quiet_NaN();
    if (cash <= 0) {
      s[STATUS] = AFTER_LOSS;
      continue;
    }
    if (!a[PERMITTED]) {
      s[STATUS] = BLOCKED;
      continue;
    }
    double scale = cfg[RESIZE] ? a[SHRINK] : 1.;
    if (scale <= 0) {
      s[STATUS] = DISABLED;
      continue;
    }
    const int u = static_cast<int>(a[SIDE]);
    const double step = a[STEP], ref = a[REF],
                 floor = a[ALT] ? cfg[ALT_MIN] : a[FLOOR_DOLLARS];
    if ((u != -1 && u != 1) || !(step > 0 && ref > 0 && scale <= 1))
      return -4;
    i64 wish = lots((cfg[FIXED] ? min(cash, capital) : cash) * cfg[BUDGET] *
                        scale / ref,
                    step);
    s[ASK] = wish;
    if (wish < 1 || wish * step * ref < floor) {
      s[STATUS] = MINIMUM;
      continue;
    }
    const double *b = quote + 3 * (offsets[i] + lag);
    i64 order =
        (style == LEGACY) ? wish : min(wish, lots(b[-1] * participation, step));
    s[ORDER] = order;
    if (order < 1 || order * step * ref < floor) {
      s[STATUS] = CAPACITY;
      continue;
    }
    // In a native-book scenario the three fields are executable top price,
    // displayed quantity and market volume. Only *previous* minute volume
    // caps the order. The current minute total must not determine a BBO fill.
    i64 accepted =
        min(order, lots(style == BBO ? b[1] : b[2] * participation, step));
    double entry = price(b, u, style);
    if (tape) {
      accepted = static_cast<i64>(tape[0]);
      entry = tape[1];
      if (accepted > order || accepted < 0)
        return -10;
    }
    if (accepted < 1 || entry <= 0 ||
        (style == LEGACY && accepted * step * entry < floor)) {
      s[STATUS] = PARTICIPATION;
      continue;
    }
    const double size = accepted * step;
    s[LOTS] = accepted;
    s[QTY] = size;
    s[ENTRY] = entry;
    s[NOTIONAL] = s[TURNOVER] = entry * size;
    s[EXPOSURE] = entry * size / cash;
    double realized = cash - cost * entry * size, peak = cash;
    s[MARGIN] = std::numeric_limits<double>::infinity();
    i64 left = accepted;
    double close_value = 0;
    const i64 ptr = hidx * market_n + i, offset = offsets[ptr],
              length = offsets[ptr + 1] - offset;
    const int term = static_cast<int>(a[TERM]);
    for (int t = lag / 5 * 5; t < 60 * (hours[i + 1] - hours[i]) && left > 0;
         t += 5) {
      const double q = left * step;
      if (t >= term) {
        if (t != term || !(a[LAST] > 0))
          return -5;
        double v = q * a[LAST];
        s[PENALTY] = v * (cfg[SEVERE] ? (u > 0 ? 1. : 5.) : .05);
        s[FORCED] = 1;
        s[END_MIN] = t;
        close_value += v;
        left = 0;
        break;
      }
      const double before_fee = realized;
      if (t && t % 60 == 0) {
        const double *f = fund + (hours[i] + t / 60) * 6;
        if (f[5] > 0) {
          double amount = cfg[PAY] ? (-u * q * f[0] * f[2]) : 0.;
          s[PAID] += max(0., -amount);
          s[RECEIVED] += max(0., amount);
          s[EVENTS] += 1;
          s[PROXIES] += f[3];
          s[BOUND] += std::abs(q * f[0]) * f[4];
          realized += amount;
        }
      }
      // Include both extremes of each touched 5m bar and both sides of
      // a funding timestamp. High then low is the adverse order for DD.
      i64 pos = 12 * hours[i] + t / 5;
      const double *k = mark + pos * 2;
      double hi = -std::numeric_limits<double>::infinity(), lo = -hi;
      for (int v = 0; v <= 1; ++v) {
        double value = q * k[v], pnl = u * q * (k[v] - entry) - value * cost;
        double l = min(before_fee, realized) + pnl;
        hi = max(hi, max(before_fee, realized) + pnl);
        lo = min(lo, l);
        if (l / value < s[MARGIN]) {
          s[MARGIN] = l / value;
          s[RISK_MIN] = t;
        }
      }
      range(s, hi, lo, peak);
      if (band_len) {
        if (t / 5 >= band_len)
          return -11;
        double *record = band + 3 * (t / 5);
        record[0] = lo - cash;
        record[1] = hi - cash;
        record[2] = q * k[1];
      }
      s[CONFLICT] += int(conflicts[pos] != 0);
      if (t + 5 <= target)
        continue;
      for (int tm = max(t, target); tm < t + 5 && left > 0; ++tm) {
        i64 j = tm - durations[hidx];
        if (j >= length)
          return static_cast<int>(row) + 1;
        const double *c = quote + 3 * (offset + j);
        double volume = (style == LEGACY) ? c[2] : min(c[2], c[-1]);
        double capacity = style == BBO ? min(c[1], participation * c[-1])
                                       : participation * volume;
        i64 part = min(left, lots(capacity, step));
        double p = price(c, -u, style);
        if (tape && tm == target) {
          part = static_cast<i64>(tape[2]);
          p = tape[3];
          if (part > left || part < 0 ||
              part > lots(c[-1] * participation, step))
            return -12;
        }
        if (part <= 0)
          continue;
        if (!(p > 0))
          return -6;
        double qx = step * part;
        close_value += qx * p;
        realized += u * qx * (p - entry) - cost * qx * p;
        s[PARTS] += 1;
        s[END_MIN] = tm;
        left -= part;
      }
    }
    if (left > 0)
      return static_cast<int>(row) + 1;
    s[WAIT] = max(0., s[END_MIN] - target);
    s[EXIT] = close_value / size;
    s[TURNOVER] += close_value;
    s[COMMISSION] = fee * s[TURNOVER];
    s[FRICTION] = slip * s[TURNOVER];
    s[GROSS] = u * (close_value - entry * size);
    s[FUNDING] = s[RECEIVED] - s[PAID];
    double net =
        s[GROSS] - s[COMMISSION] - s[FRICTION] + s[FUNDING] - s[PENALTY];
    if (!s[FORCED] && std::abs(realized - cash - net) > 1.e-7 * (1 + cash))
      return -7;
    s[FLAG] = s[MARGIN] < .15;
    s[BANKRUPT] = (s[LOW] <= 0 || cash + net <= 0);
    s[UNFUNDED] = s[BANKRUPT] ? net + cash : 0.;
    s[NET] = s[BANKRUPT] ? -cash : net;
    s[NET_BP] = 10000 * s[NET] / s[NOTIONAL];
    if (band_len) {
      int done = static_cast<int>(s[END_MIN]) / 5;
      if (done >= band_len)
        return -13;
      double *closing = band + 3 * done;
      closing[0] = min(closing[0], s[NET]);
      closing[1] = max(closing[1], s[NET]);
      for (int tm = done + 1; tm < band_len; tm++) {
        band[3 * tm] = band[3 * tm + 1] = s[NET];
      }
    }
    cash += s[NET];
    s[AFTER] = cash;
    range(s, cash, cash, peak);
    if (!(cash >= 0 && std::isfinite(cash)))
      return -8;
  }
  return 0;
}
