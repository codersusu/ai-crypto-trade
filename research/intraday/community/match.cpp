// Join two public daily files, in original order, by raw execution id.
// Two inputs remain separate, even when e.g. insurance fills have no match.
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using I = long long;
using Bar = std::array<double, 9>;
[[noreturn]] void fail(const char *x) {
  std::fprintf(stderr, "%s\n", x);
  std::exit(2);
}
template <class T> T read_field(const char *&p, const char *end) {
  T a{};
  auto r = std::from_chars(p, end, a);
  if (r.ec != std::errc{} || r.ptr == p || r.ptr >= end || *r.ptr != ',')
    fail("numeric");
  p = r.ptr + 1;
  return a;
}
struct Record {
  I id = -1, first = -1, last = -1, ts = 0;
  double px = 0, qty = 0;
  bool buy = false;
};
struct Feed {
  FILE *fd;
  bool aggregate;
  I origin;
  I rows = 0, holes = 0, reversed = 0, invalid = 0;
  Record r;
  std::vector<Bar> seconds = std::vector<Bar>(86400);
  bool next() {
    char line[1024];
    while (std::fgets(line, sizeof(line), fd)) {
      if (!rows &&
          ((line[0] == 'a' && aggregate) || (line[0] == 'i' && !aggregate)))
        continue;
      const char *p = line, *end = p + std::strlen(line);
      Record t;
      t.id = read_field<I>(p, end);
      t.px = read_field<double>(p, end);
      t.qty = read_field<double>(p, end);
      if (aggregate) {
        t.first = read_field<I>(p, end);
        t.last = read_field<I>(p, end);
      } else {
        read_field<double>(p, end);
        t.first = t.last = t.id;
      }
      t.ts = read_field<I>(p, end);
      if (*p != 'f' && *p != 'F' && *p != 't' && *p != 'T' && *p != '0' &&
          *p != '1')
        fail("side");
      t.buy = (*p == 'f' || *p == 'F' || *p == '0');
      if (rows && r.id + 1 != t.id)
        ++holes;
      if (rows && (r.id >= t.id || r.ts > t.ts))
        ++reversed;
      ++rows;
      r = t;
      if (t.ts < origin || t.ts >= origin + 86400000 ||
          !(t.px > 0 && t.qty > 0) || t.last < t.first) {
        ++invalid;
        continue;
      }
      auto &b = seconds[(t.ts - origin) / 1000];
      if (b[0] == 0)
        b[0] = b[1] = b[2] = t.px;
      b[1] = std::max(b[1], t.px);
      b[2] = std::min(b[2], t.px);
      b[3] = t.px;
      b[4] += t.qty;
      b[5] += t.qty * t.px;
      b[6] += t.last - t.first + 1;
      if (t.buy) {
        b[7] += t.qty;
        b[8] += t.qty * t.px;
      }
      return true;
    }
    if (std::ferror(fd) || !rows)
      fail("feed");
    return false;
  }
  void write() {
    if (std::fwrite(seconds.data(), sizeof(Bar), seconds.size(), stdout) !=
        seconds.size())
      fail("output");
    std::fprintf(stderr, "%lld %lld %lld %lld ", rows, holes, reversed,
                 invalid);
  }
};
int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  I start = std::stoll(argv[1]);
  FILE *right = fdopen(std::stoi(argv[2]), "r");
  if (!right)
    fail("second stream");
  Feed trades{stdin, false, start, 0, 0, 0, 0, {}},
      agg{right, true, start, 0, 0, 0, 0, {}};
  I raw_only = 0, empty = 0, incomplete = 0, mixed = 0, qdiff = 0, first_ok = 0,
    last_ok = 0;
  I prior = 0, after = 0, span = 0, cross_s = 0, cross_m = 0, wide = 0,
    matched = 0, timediff = 0;
  bool raw = trades.next();
  while (agg.next()) {
    auto &a = agg.r;
    while (raw && trades.r.id < a.first) {
      ++raw_only;
      raw = trades.next();
    }
    I first = -1, last = -1, n = 0;
    bool diff = false;
    double vol = 0;
    while (raw && trades.r.id >= a.first && trades.r.id <= a.last) {
      auto &t = trades.r;
      if (t.px != a.px || t.buy != a.buy)
        diff = true;
      vol += t.qty;
      if (!n)
        first = t.ts;
      last = t.ts;
      ++n;
      raw = trades.next();
    }
    if (!n) {
      ++empty;
      continue;
    }
    if (n != a.last - a.first + 1) {
      ++incomplete;
      continue;
    }
    mixed += diff;
    qdiff += std::abs(vol - a.qty) > 1e-7;
    matched += n;
    timediff += first != last;
    first_ok += first == a.ts;
    last_ok += last == a.ts;
    prior += a.ts < first;
    after += a.ts > last;
    span = std::max(span, last - first);
    wide += last - first > 100;
    cross_s += first / 1000 != last / 1000;
    cross_m += first / 60000 != last / 60000;
  }
  while (raw) {
    ++raw_only;
    raw = trades.next();
  }
  trades.write();
  agg.write();
  for (I x : {raw_only, empty, incomplete, mixed, qdiff, matched, timediff,
              first_ok, last_ok, prior, after, span, wide, cross_s, cross_m})
    std::fprintf(stderr, "%lld ", x);
  std::fputc('\n', stderr);
}
