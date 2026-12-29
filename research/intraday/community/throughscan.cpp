// Read ETHUSDC individual prints in publisher order, conditioned on an
// already known resting price. Last-minute bar closes are supplied separately.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using I = long long;
using Bar = std::array<double, 9>;
struct Hit {
  I limit = 0, millis = 57000, at_ms = 0, in_second = 0;
};
using Both = std::array<Hit, 2>;
static_assert(sizeof(Both) == 64 && sizeof(Bar) == 72);

[[noreturn]] void error(const char *msg) {
  std::fprintf(stderr, "unexpected raw print: %s\n", msg);
  std::exit(2);
}
template <typename T> T number(const char *&p, const char *end) {
  T v{};
  auto r = std::from_chars(p, end, v);
  if (r.ec != std::errc{} || r.ptr == p || r.ptr >= end || *r.ptr != ',')
    error("number");
  p = r.ptr + 1;
  return v;
}
bool flag(const char *&p) {
  if (std::strncmp(p, "true", 4) == 0) {
    p += 4;
    return true;
  }
  if (std::strncmp(p, "false", 5) == 0) {
    p += 5;
    return false;
  }
  error("flag");
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 1;
  const I base = std::atoll(argv[1]);
  const I n = std::atoll(argv[2]);
  if (n <= 0 || n > 44640)
    error("dates");
  std::vector<Bar> totals(n, Bar{});
  std::vector<Both> quotes(n);
  auto *file = std::fopen(argv[3], "rb");
  if (!file || std::fread(quotes.data(), sizeof(Both), n, file) != size_t(n) ||
      std::fgetc(file) != EOF)
    error("price input");
  std::fclose(file);
  I records = 0, links = 0, pre = 0, post = 0, excluded = 0, tie = 0;
  I first = -1, prev = -1, when = -1;
  char line[512];
  if (!std::fgets(line, sizeof(line), stdin))
    error("header");
  line[std::strcspn(line, "\r\n")] = '\0';
  bool has_rpi = !std::strcmp(
      line, "id,price,qty,quote_qty,time,is_buyer_maker,is_rpi_trade");
  if (!has_rpi &&
      std::strcmp(line, "id,price,qty,quote_qty,time,is_buyer_maker"))
    error("schema");
  while (std::fgets(line, sizeof(line), stdin)) {
    const char *p = line, *end = p + std::strlen(line);
    I id = number<I>(p, end);
    double price = number<double>(p, end), q = number<double>(p, end),
           value = number<double>(p, end);
    I ts = number<I>(p, end);
    bool buyer_maker = flag(p), rpi = false;
    if (has_rpi) {
      if (*p++ != ',')
        error("column");
      rpi = flag(p);
    }
    if (*p != '\n' && *p != '\r' && *p != '\0')
      error("extra column");
    if (!(price > 0 && q > 0 && value > 0) ||
        std::abs(price * q - value) > 1.e-4)
      error("value");
    if (prev >= 0 && id != prev + 1)
      ++links;
    if (prev >= id || when > ts)
      error("time or id ordering");
    if (first < 0)
      first = id;
    prev = id;
    when = ts;
    ++records;
    if (ts < base) {
      ++pre;
      continue;
    }
    I minute = (ts - base) / 60000, ms = (ts - base) % 60000;
    if (minute >= n) {
      ++post;
      continue;
    }
    auto &b = totals[minute];
    if (b[6] == 0) {
      b[0] = b[1] = b[2] = price;
    }
    b[1] = std::max(b[1], price);
    b[2] = std::min(b[2], price);
    b[3] = price;
    b[4] += q;
    b[5] += value;
    b[6]++;
    if (!buyer_maker) {
      b[7] += q;
      b[8] += value;
    }
    if (rpi) {
      ++excluded;
      continue;
    }
    if (ms == 2000)
      ++tie;
    if (ms <= 2000 || ms >= 57000)
      continue;
    auto &h = quotes[minute][buyer_maker ? 0 : 1];
    if (!h.limit || h.millis / 1000 < ms / 1000)
      continue;
    I px = std::llround(price * 1.e4);
    if (std::abs(price * 1.e4 - px) > 1.e-5)
      error("tick");
    if (buyer_maker ? px >= h.limit : px <= h.limit)
      continue;
    I units = std::llround(q * 1.e8);
    if (units <= 0 || std::abs(q * 1.e8 - units) > 0.01)
      error("qty precision");
    if (h.millis == 57000)
      h.millis = ms;
    if (h.millis == ms)
      h.at_ms += units;
    h.in_second += units;
  }
  if (std::ferror(stdin) || !records)
    error("incomplete");
  if (std::fwrite(quotes.data(), sizeof(Both), n, stdout) != size_t(n) ||
      std::fwrite(totals.data(), sizeof(Bar), n, stdout) != size_t(n))
    error("output");
  std::fprintf(stderr, "%lld %lld %lld %lld %lld %lld %lld %lld %d\n", records,
               links, pre, post, first, prev, excluded, tie, int(has_rpi));
}
