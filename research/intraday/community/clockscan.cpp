// Independent ten-second windows, evaluated on exactly the same aggregate file.
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using I = long long;
constexpr I Q = 900000;
using Row = std::array<double, 7>;
[[noreturn]] void error() { std::exit(2); }
template <class T> T get(const char *&p, const char *end) {
  T x = 0;
  auto h = std::from_chars(p, end, x);
  if (h.ec != std::errc{} || h.ptr == end || *h.ptr != ',')
    error();
  p = h.ptr + 1;
  return x;
}
int main(int argc, char **argv) {
  if (argc != 3)
    error();
  I base = std::stoll(argv[1]), days = std::stoll(argv[2]);
  if (days <= 0 || days > 31)
    error();
  std::vector<Row> a(days * 96 * 3);
  char line[2048];
  I rows = 0, last = -1, previous = -1;
  while (std::fgets(line, sizeof(line), stdin)) {
    if (!rows && (!std::strncmp(line, "agg_trade_id,", 13) ||
                  !std::strncmp(line, "aggregate_trade_id,", 19)))
      continue;
    ++rows;
    const char *p = line, *end = p + std::strlen(line);
    I id = get<I>(p, end);
    double px = get<double>(p, end), qty = get<double>(p, end);
    I first = get<I>(p, end), final = get<I>(p, end), t = get<I>(p, end) - base;
    if (t < 0 || t >= Q * 96 * days)
      continue;
    if (id == last)
      continue;
    if (t < previous || id < last || px <= 0 || qty <= 0 ||
        !std::isfinite(px + qty) || final < first)
      error();
    last = id;
    previous = t;
    int offset = t % Q;
    int phase = offset < 10000 ? 0
                               : (offset >= 300000 && offset < 310000
                                      ? 1
                                      : (offset >= 890000 ? 2 : -1));
    if (phase < 0)
      continue;
    bool pos = (*p == 'f' || *p == 'F' || *p == '0');
    if (!pos && *p != 't' && *p != 'T' && *p != '1')
      error();
    auto &r = a[(t / Q) * 3 + phase];
    if (!r[6]) {
      r[0] = offset;
      r[2] = px;
    }
    r[1] = offset;
    r[3] = px;
    r[4] += qty;
    r[5] += qty * pos;
    r[6]++;
  }
  if (!rows || std::ferror(stdin))
    error();
  if (std::fwrite(a.data(), sizeof(Row), a.size(), stdout) != a.size())
    error();
  std::fprintf(stderr, "%lld\n", rows);
}
