// Public futures aggTrades, preserving small prices as double. Print-time only.
// Write 86400 rows of [first,high,low,turnover], followed by audit counters.
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using I = int64_t;
struct Window {
  double open, high, low, turnover;
};
static Window day[86400];
static_assert(sizeof(Window) == 4 * sizeof(double));
[[noreturn]] void stop(const char *error) {
  std::fprintf(stderr, "%s\n", error);
  std::exit(2);
}
template <typename T> T field(const char *&p, const char *end) {
  T value;
  auto a = std::from_chars(p, end, value);
  if (a.ec != std::errc{} || a.ptr == end || *a.ptr != ',')
    stop("invalid aggTrades field");
  p = a.ptr + 1;
  return value;
}
int main(int argc, char **argv) {
  if (argc != 2)
    stop("expected UTC day origin in milliseconds");
  I base = std::atoll(argv[1]);
  if (base <= 0 || base % 86400000)
    stop("invalid day");
  I rows = 0, pre = 0, post = 0, gaps = 0, dupes = 0, reverse = 0, id_back = 0,
    trade_gaps = 0;
  I last = -1, previous = -1, time = -1;
  char line[1024];
  while (std::fgets(line, sizeof(line), stdin)) {
    const char *p = line, *end = p + std::strlen(p);
    if (!rows && (!std::strncmp(line, "agg_trade_id,", 13) ||
                  !std::strncmp(line, "aggregate_trade_id,", 19)))
      continue;
    if (!std::strchr(line, '\n') && !std::feof(stdin))
      stop("oversize");
    ++rows;
    I a = field<I>(p, end);
    double px = field<double>(p, end), q = field<double>(p, end);
    I f = field<I>(p, end), l = field<I>(p, end), stamp = field<I>(p, end);
    if (!(px > 0 && q > 0 && std::isfinite(px * q)) || l < f || a < 0 ||
        stamp < 0)
      stop("bad tick");
    if (stamp < base) {
      ++pre;
      continue;
    }
    if (stamp >= base + 86400000) {
      ++post;
      continue;
    }
    if (a == last) {
      ++dupes;
      continue;
    }
    if (last >= 0) {
      gaps += a > last + 1;
      id_back += a < last;
      reverse += stamp < time;
      trade_gaps += f != previous + 1;
    }
    previous = l;
    time = stamp;
    last = a;
    auto &w = day[(stamp - base) / 1000];
    if (!w.open)
      w.open = w.high = w.low = px;
    if (px > w.high)
      w.high = px;
    if (px < w.low)
      w.low = px;
    w.turnover += px * q;
  }
  if (std::ferror(stdin) || !rows)
    stop("incomplete input");
  std::array<I, 8> stats = {rows,  pre,     post,    gaps,
                            dupes, reverse, id_back, trade_gaps};
  if (std::fwrite(day, sizeof(Window), 86400, stdout) != 86400 ||
      std::fwrite(stats.data(), sizeof(I), 8, stdout) != 8)
    stop("write");
}
