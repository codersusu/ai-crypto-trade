// Event-clock minutes, limited by the time at which the archival observer
// actually recorded each row. Same timestamp ties stay in file order.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
using I = long long;
constexpr I MINUTE = 60000000;
constexpr int Gates = 9;
constexpr I Cut[Gates - 1] = {0,       100000,  400000,   900000,
                              1900000, 9900000, 61900000, 121900000};
struct Minute {
  double open, high, low, close, volume, quote, n, buy, buyquote;
  void add(double p, double v, bool side) {
    if (n == 0) {
      open = p;
      high = p;
      low = p;
    } else {
      high = std::max(high, p);
      low = std::min(low, p);
    }
    close = p;
    n += 1;
    volume += v;
    quote += p * v;
    if (side) {
      buy += v;
      buyquote += p * v;
    }
  }
};
static_assert(sizeof(Minute) == 9 * sizeof(double));
static Minute output[1440][Gates]{};
[[noreturn]] void error(const char *x) {
  std::fprintf(stderr, "%s", x);
  std::exit(2);
}
void skip(const char *&p) {
  auto x = std::strchr(p, ',');
  if (!x)
    error("field");
  p = x + 1;
}
template <class T> T value(const char *&p, const char *end, bool last = false) {
  T v{};
  auto r = std::from_chars(p, end, v);
  if (r.ec != std::errc{} || r.ptr == p ||
      (!last && (r.ptr >= end || *r.ptr != ',')))
    error("number");
  if (last && r.ptr < end && *r.ptr != '\r' && *r.ptr != '\n')
    error("tail");
  p = last ? r.ptr : r.ptr + 1;
  return v;
}
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  I start = std::stoll(argv[1]) * 1000, records = 0, outside = 0, reversed = 0,
    invalid = 0, last = 0, local_last = 0, local_reverse = 0, negative = 0,
    pre100 = 0, over500 = 0, over2000 = 0, late = 0;
  char line[1024];
  if (!std::fgets(line, sizeof(line), stdin))
    error("empty");
  std::string header(line);
  header.erase(header.find_last_not_of("\r\n") + 1);
  if (header !=
      "exchange,symbol,timestamp,local_timestamp,id,side,price,amount")
    error("schema");
  while (std::fgets(line, sizeof(line), stdin)) {
    ++records;
    const char *p = line, *end = p + std::strlen(line);
    skip(p);
    skip(p);
    I t = value<I>(p, end), u = value<I>(p, end);
    skip(p);
    bool buy = (*p == 'b');
    if (!buy && *p != 's')
      error("side");
    skip(p);
    double px = value<double>(p, end), sz = value<double>(p, end, true);
    if (t < last)
      ++reversed;
    if (u < local_last)
      ++local_reverse;
    last = t;
    local_last = u;
    if (t < start || t >= start + 1440 * MINUTE) {
      ++outside;
      continue;
    }
    if (!(px > 0 && sz > 0 && std::isfinite(px + sz))) {
      ++invalid;
      continue;
    }
    if (u <= 0)
      error("clock");
    negative += u < t;
    pre100 += u < t - 100000;
    over500 += u > t + 500000;
    over2000 += u > t + 2000000;
    int slot = (t - start) / MINUTE;
    I lag = u - start - (slot + 1) * MINUTE;
    late += lag > 0;
    int j = 0;
    while (j < Gates - 1 && lag > Cut[j])
      ++j;
    for (; j < Gates; j++)
      output[slot][j].add(px, sz, buy);
  }
  std::fprintf(stderr, "%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
               records, outside, reversed, invalid, local_reverse, negative,
               pre100, over500, over2000, late);
  if (std::ferror(stdin) || std::fwrite(output, sizeof(output), 1, stdout) != 1)
    error("io");
  return 0;
}
