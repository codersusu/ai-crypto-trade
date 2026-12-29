// Inserted inside the dated simulator's order loop by post_model.py.
// All price comparisons use the same integer units as the stored ticks.
    const I side = I(o.side);
    const int64_t increment = I(args[12]);
    const int64_t raw = std::llround(b.close * 10000.);
    const int64_t denom = 10000 * increment;
    const int64_t numerator = raw * (10000 - side * 2);
    const I limit = I((numerator + (side < 0 ? denom - 1 : 0)) / denom * increment);
    const double price = limit * .0001;
    const double budget = min(a.cash * .25, b.quote * .001);
    const I want = I(std::floor(budget / (max(price, b.close) * LOT)));
    if (limit <= 0 || want <= 0 ||
        want * LOT * min(price, b.close) + 1e-10 < b.minimum) {
      outcome[i] = -5;
      ++attempt.too_small;
      continue;
    }
    const I arrival = decision + 2;
    const I cancel = decision + 57;
    ready = cancel;
    I last = 0;
    for (I j = arrival - 1; j >= max(0, arrival - 5) && !last; --j)
      last = tape[j].c;
    if (!args[13] && (!last || side * (last - limit) <= 0)) {
      outcome[i] = !last ? -4 : -3;
      ++attempt.no_tape;
      continue;
    }
    for (entry = arrival; entry < cancel; ++entry) {
      const auto &x = tape[entry];
      if (!x.o)
        continue;
      const I worst = side > 0 ? x.l : x.h;
      if (side * (worst - limit) < (args[14] ? 1 : 0))
        break;
    }
    if (entry == cancel) {
      outcome[i] = -2;
      ++attempt.no_tape;
      continue;
    }
    // Single fill on first penetration. No further fills after a partial.
    const auto &actual = tape[entry];
    const Tick snap{limit, limit, limit, limit, actual.dollars};
    I live = args[15] ? want : min(want, a.capacity(actual, price));
    if (!live) {
      outcome[i] = -1;
      ++attempt.no_capacity;
      continue;
    }
    outcome[i] = entry - decision;
    if (live < want)
      ++attempt.partial;
    if (live * LOT * price + 1e-10 < b.minimum)
      ++attempt.submin;
