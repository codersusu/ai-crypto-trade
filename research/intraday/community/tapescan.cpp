// Public aggregate prints -> seconds, reconciliation totals and daily price
// histogram. Read in file order. Do not silently sort conflicts or treat
// missing prints as fills.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using I = long long;
constexpr I DAY = 86400000;
constexpr int scale = 10000;
using Bar = std::array<int32_t, 5>;
using Totals = std::array<double, 14>;
using Bins = std::array<double, 100>;
[[noreturn]] void fail(const char *x) {
  std::fprintf(stderr, "bad trade record: %s\n", x);
  std::exit(2);
}
template <class T> T field(const char *&p, const char *end) {
  T v{};
  auto r = std::from_chars(p, end, v);
  if (r.ec != std::errc{} || r.ptr == p || r.ptr >= end || *r.ptr != ',')
    fail("numeric");
  p = r.ptr + 1;
  return v;
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  I base = std::stoll(argv[1]);
  int n = std::stoi(argv[2]);
  if (n < 1 || n > 31)
    fail("days");
  int ns = n * 86400;
  std::vector<Bar> bar(ns);
  std::vector<Totals> m(ns / 60);
  std::vector<Bins> profiles(n);
  std::vector<double> dollar(ns);
  std::vector<std::unordered_map<int32_t, double>> hist(n);
  std::vector<int> lo(n, INT32_MAX), hi(n);
  I lines = 0, tprev = 0, iprev = -1, aprev = -1, first_agg = -1,
    first_tid = -1, bad = 0, pre = 0, post = 0;
  I holes = 0, missing = 0, timeback = 0, dupe = 0, back = 0, minstep = 0;
  I lastprice = -1;
  char line[2048];
  while (std::fgets(line, sizeof(line), stdin)) {
    const char *p = line;
    const char *end = p + std::strlen(line);
    if (!lines && (!std::strncmp(line, "agg_trade_id,", 13) ||
                   !std::strncmp(line, "aggregate_trade_id,", 19)))
      continue;
    if (!std::strchr(line, '\n') && !std::feof(stdin))
      fail("oversize");
    ++lines;
    I a = field<I>(p, end);
    double px = field<double>(p, end), q = field<double>(p, end);
    I first = field<I>(p, end), last = field<I>(p, end), ts = field<I>(p, end);
    if (*p != 'f' && *p != 't' && *p != 'F' && *p != 'T' && *p != '1' &&
        *p != '0')
      fail("maker flag");
    bool is_buy = (*p == 'f' || *p == 'F' || *p == '0');
    if (ts < base) {
      ++pre;
      continue;
    }
    if (ts >= base + DAY * n) {
      ++post;
      continue;
    }
    int k = (ts - base) / 1000, day = k / 86400;
    Totals &z = m[k / 60];
    if (!(px > 0 && px * scale < INT32_MAX && q > 0 && std::isfinite(q)) ||
        last < first) {
      ++bad;
      z[13] += 1;
      continue;
    }
    I p10 = std::llround(px * scale);
    if (std::abs(double(p10) - px * scale) > 1e-5)
      fail("sub-tick precision");
    int32_t x = int32_t(p10);
    if (first_agg == -1) {
      first_agg = a;
      first_tid = first;
    }
    if (a == aprev) {
      ++dupe;
      z[13] += 1;
      if (tprev >= base)
        m[(tprev - base) / 60000][13] += 1;
      continue;
    }
    if (a < aprev || ts < tprev) {
      if (a < aprev)
        ++back;
      if (ts < tprev)
        ++timeback;
      z[13] += 1;
      m[(tprev - base) / 60000][13] += 1;
    }
    if (iprev >= 0 && first != iprev + 1) {
      ++holes;
      z[11] += 1;
    }
    if (aprev >= 0 && a != aprev + 1) {
      ++missing;
      z[12] += 1;
    }
    if (lastprice > 0 && x != lastprice &&
        (minstep == 0 || std::abs(lastprice - x) < minstep))
      minstep = std::abs(lastprice - x);
    tprev = ts;
    iprev = last;
    aprev = a;
    lastprice = x;
    Bar &b = bar[k];
    if (!b[0])
      b[0] = b[1] = b[2] = x;
    b[3] = x;
    b[1] = std::max(b[1], x);
    b[2] = std::min(b[2], x);
    dollar[k] += px * q;
    if (!z[0])
      z[0] = z[1] = z[2] = px;
    z[3] = px;
    z[1] = std::max(z[1], px);
    z[2] = std::min(z[2], px);
    z[4] += q;
    z[5] += q * px;
    z[6] += last - first + 1;
    if (is_buy) {
      z[7] += q;
      z[8] += q * px;
    }
    z[9] += 1;
    z[10] += px * px * q;
    hist[day][x] += q;
    lo[day] = std::min(lo[day], int(x));
    hi[day] = std::max(hi[day], int(x));
  }
  if (std::ferror(stdin) || !lines || first_agg < 0)
    fail("empty");
  for (int d = 0; d < n; ++d) {
    for (const auto &[p, q] : hist[d]) {
      int bin =
          std::min<I>(99, (I(p) - lo[d]) * 100 / std::max(1, hi[d] - lo[d]));
      profiles[d][bin] += q;
    }
  }
  for (int i = 0; i < ns; ++i)
    bar[i][4] = int32_t(std::min(dollar[i], double(INT32_MAX)));
  if (std::fwrite(bar.data(), sizeof(Bar), ns, stdout) != size_t(ns))
    return 2;
  if (std::fwrite(m.data(), sizeof(Totals), m.size(), stdout) != m.size())
    return 2;
  if (std::fwrite(profiles.data(), sizeof(Bins), n, stdout) != size_t(n))
    return 2;
  std::fprintf(
      stderr,
      "%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
      lines, bad, pre, post, holes, missing, timeback, dupe, back, first_agg,
      aprev, first_tid, iprev, minstep);
  return 0;
}
