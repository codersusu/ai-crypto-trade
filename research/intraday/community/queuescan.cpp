// Public Tardis monthly samples. Measure order flow after a hypothetical
// post at a fixed price. No cancellation or queue improvement is inferred.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
using I = long long;
constexpr I US = 1000000, MIN = 60 * US;
constexpr int N = 1440 * 2;
[[noreturn]] void error(const char *x) {
  std::fprintf(stderr, "%s", x);
  std::exit(2);
}
template <class T> T value(const char *&p, const char *end, bool last = false) {
  T a{};
  auto r = std::from_chars(p, end, a);
  if (r.ec != std::errc{} || r.ptr == p ||
      (!last && (r.ptr >= end || *r.ptr != ',')))
    error("numeric");
  p = r.ptr + 1;
  return a;
}
void next(const char *&p) {
  auto comma = std::strchr(p, ',');
  if (!comma)
    error("no comma");
  p = comma + 1;
}
struct Ticket {
  double price, front, step;
};
struct Flow {
  double at, through, first_us, strict_us;
};
int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  auto file = std::fopen(argv[2], "rb");
  std::array<Ticket, N> tickets{};
  if (!file || std::fread(tickets.data(), sizeof(Ticket), N, file) != N)
    error("presets");
  std::fclose(file);
  std::array<Flow, N> out{};
  I t0 = std::stoll(argv[1]) * 1000, rows = 0, outside = 0, reversed = 0,
    invalid = 0, prev = 0;
  char line[1024];
  while (std::fgets(line, sizeof(line), stdin)) {
    if (rows == 0 && !std::strncmp(line, "exchange,", 9))
      continue;
    ++rows;
    const char *p = line, *end = p + std::strlen(line);
    next(p);
    next(p);
    I time = value<I>(p, end);
    next(p);
    next(p);
    bool ask = (*p == 'b');
    if (!ask && *p != 's')
      error("side");
    next(p);
    double px = value<double>(p, end);
    double q = value<double>(p, end, true);
    if (time < prev)
      ++reversed;
    prev = time;
    if (time < t0 || time >= t0 + 1440 * MIN) {
      ++outside;
      continue;
    }
    if (!(px > 0 && q > 0 && std::isfinite(px + q))) {
      ++invalid;
      continue;
    }
    auto t = time - t0;
    if (t % MIN <= 2 * US)
      continue;
    auto id = (t / MIN) * 2 + int(ask);
    auto &r = tickets[id];
    auto &f = out[id];
    if (!(r.price > 0))
      continue;
    double beyond = (ask ? 1 : -1) * (px - r.price);
    if (beyond == 0)
      f.at += q;
    else if (beyond > 0)
      f.through += q;
    else
      continue;
    double gate = r.step * (1 - 1.e-10);
    if (f.through + std::max(0., f.at - r.front) >= gate && f.first_us == 0)
      f.first_us = t % MIN;
    if (f.through >= gate && f.strict_us == 0)
      f.strict_us = t % MIN;
  }
  if (!rows || std::ferror(stdin))
    error("empty");
  if (std::fwrite(out.data(), sizeof(Flow), N, stdout) != N)
    error("write");
  std::fprintf(stderr, "%lld %lld %lld %lld\n", rows, outside, reversed,
               invalid);
}
