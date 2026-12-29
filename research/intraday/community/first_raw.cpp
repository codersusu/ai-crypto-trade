// Public USD-M trades. Channels: all, aggressive buy, aggressive sell.
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using I = int64_t;

struct Bar {
  double first, high, low, turnover;
  void add(double px, double amount) {
    if (!first)
      first = high = low = px;
    if (px > high)
      high = px;
    if (px < low)
      low = px;
    turnover += amount;
  }
};
static std::array<Bar, 3> sec[86400];
static_assert(sizeof(sec) == 86400 * 12 * sizeof(double));

template <class T> T take(const char *&p, const char *end) {
  T u{};
  auto last = std::from_chars(p, end, u);
  if (last.ec != std::errc{} || last.ptr >= end || *last.ptr != ',') {
    std::fprintf(stderr, "number");
    std::exit(2);
  }
  p = last.ptr + 1;
  return u;
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  I t0 = std::atoll(argv[1]);
  if (t0 <= 0 || t0 % 86400000)
    return 2;
  char line[1024];
  I rows = 0, pre = 0, post = 0, gaps = 0, reverse = 0, back = 0, last = -1,
    prev_time = -1, dupes = 0;
  while (std::fgets(line, sizeof(line), stdin)) {
    if (!rows && !std::strncmp(line, "id,", 3))
      continue;
    const char *p = line, *end = p + std::strlen(p);
    if (!std::strchr(line, '\n') && !std::feof(stdin))
      return 2;
    I id = take<I>(p, end);
    double px = take<double>(p, end), sz = take<double>(p, end);
    take<double>(p, end);
    I t = take<I>(p, end);
    if (p >= end || !std::strchr("tTfF01", *p))
      return 2;
    bool buyer_is_maker = (*p == 't' || *p == 'T' || *p == '1');
    if (!(px > 0 && sz > 0 && std::isfinite(px * sz)))
      return 2;
    rows++;
    if (t < t0) {
      pre++;
      continue;
    }
    if (t >= t0 + 86400000) {
      post++;
      continue;
    }
    if (last >= 0) {
      gaps += id > last + 1;
      back += id < last;
      dupes += id == last;
      reverse += t < prev_time;
    }
    last = id;
    prev_time = t;
    auto &bins = sec[(t - t0) / 1000];
    bins[0].add(px, px * sz);
    bins[buyer_is_maker ? 2 : 1].add(px, px * sz);
  }
  if (!rows || std::ferror(stdin))
    return 2;
  std::array<I, 7> stats{rows, pre, post, gaps, dupes, reverse, back};
  if (std::fwrite(sec, sizeof(sec), 1, stdout) != 1 ||
      std::fwrite(stats.data(), sizeof(I), stats.size(), stdout) !=
          stats.size())
    return 2;
}
