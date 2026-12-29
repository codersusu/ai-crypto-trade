// Public Bybit linear trades. All transactions contribute to the kline
// reconciliation. Trades flagged as RPI never supply automated fill capacity.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

using I = long long;
using Slice = std::string_view;
using Second = std::array<int32_t, 5>;
using Totals = std::array<double, 8>;
constexpr int n = 86400;
[[noreturn]] void fail(const char *msg) {
  std::fprintf(stderr, "Bybit archive: %s\n", msg);
  std::exit(2);
}
double read_number(Slice s) {
  double x = 0;
  auto f = std::from_chars(s.begin(), s.end(), x);
  if (f.ec != std::errc{} || f.ptr != s.end() || !std::isfinite(x))
    fail("number");
  return x;
}
struct Clock {
  double first = -1, last = -1;
  template <typename T, typename U> void record(T &a, double t, U p) {
    if (first < 0 || t < first) {
      a[0] = p;
      first = t;
    }
    if (t >= last) {
      a[3] = p;
      last = t;
    }
    a[1] = std::max(a[1], p);
    if (!a[2] || a[2] > p)
      a[2] = p;
  }
};
int main(int argc, char **argv) {
  if (argc != 3)
    fail("usage: byscan midnight_sec symbol");
  I start = std::atoll(argv[1]);
  Slice symbol = argv[2];
  std::vector<Second> sec(n);
  std::vector<Totals> bars(n / 60);
  std::vector<double> notion(n);
  std::vector<Clock> sc(n), bc(n / 60);
  char line[2048];
  bool rpi_col = false;
  I count = 0, rpi = 0, pre = 0, post = 0, reverse = 0, tie = 0, identical = 0;
  char prev[2048] = {};
  double last = -1;
  while (std::fgets(line, sizeof(line), stdin)) {
    Slice s = line;
    if (s.size() + 1 >= sizeof(line))
      fail("long record");
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n'))
      s.remove_suffix(1);
    if (s.empty())
      continue;
    std::array<Slice, 16> fields;
    int k = 0;
    for (;;) {
      auto stop = s.find(',');
      if (k >= int(fields.size()))
        fail("width");
      fields[k++] = s.substr(0, stop);
      if (stop == Slice::npos)
        break;
      s.remove_prefix(stop + 1);
    }
    if (fields[0] == "timestamp") {
      if (k != 10 && !(k == 11 && fields[10] == "RPI"))
        fail("header");
      rpi_col = k == 11;
      continue;
    }
    if (k != 10 + int(rpi_col) || fields[1] != symbol)
      fail("contract or width");
    if (!std::strcmp(prev, line))
      identical++;
    std::strcpy(prev, line);
    double t = read_number(fields[0]), size = read_number(fields[3]),
           price = read_number(fields[4]);
    if (size <= 0 || price <= 0)
      fail("nonpositive");
    if (t < last)
      reverse++;
    if (t == last)
      tie++;
    last = t;
    count++;
    I pos = I(t) - start;
    if (pos < 0) {
      pre++;
      continue;
    }
    if (pos >= n) {
      post++;
      continue;
    }
    Totals &a = bars[pos / 60];
    bc[pos / 60].record(a, t, price);
    a[4] += size;
    a[5] += size * price;
    a[6]++;
    if (rpi_col && fields[10] != "0") {
      if (fields[10] != "1")
        fail("RPI");
      rpi++;
      a[7] += size * price;
      continue;
    }
    Second &b = sec[pos];
    auto p = std::llround(1e4 * price);
    if (p <= 0 || p > INT32_MAX || std::abs(1e4 * price - p) > 1e-4)
      fail("precision");
    sc[pos].record(b, t, int32_t(p));
    notion[pos] += price * size;
  }
  for (int j = 0; j < n; j++)
    sec[j][4] =
        int32_t(std::min(std::floor(notion[j] + 1e-7), double(INT32_MAX)));
  if (std::ferror(stdin) || !count)
    fail("read");
  if (std::fwrite(sec.data(), sizeof(Second), sec.size(), stdout) != sec.size())
    fail("second");
  if (std::fwrite(bars.data(), sizeof(Totals), bars.size(), stdout) !=
      bars.size())
    fail("minute");
  std::fprintf(stderr, "%lld %lld %lld %lld %lld %lld %lld %d\n", count, rpi,
               pre, post, reverse, tie, identical, int(rpi_col));
}
