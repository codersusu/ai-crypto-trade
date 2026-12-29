"""Ex-post concentration of the already reported 500 ms field events.

No reordering or dropping entries based on later availability of exit quotes.
The overlap flag uses all candidate times, even for events lacking a price.
"""

import numpy as np
import pandas as pd

from field import B
from market import csv
from public_data import T
from snapshots import live, trade


def run():
    primary = pd.read_csv(T / "snapshot_field.csv")
    primary = primary[(primary.delay == "500") & (primary.depth == 0.5)].set_index(
        ["asset", "rule"]
    )
    events = []
    for tag, y, _, get in live(B):
        for label, sign in (("reverse", 1), ("continue", -1)):
            _, x = trade(y, get, 500, y.side.to_numpy() * sign, 0.5)
            times = x["time"]
            assert (np.diff(times) >= 0).all()
            for j, t in enumerate(times):
                events.append(
                    dict(
                        asset=tag["asset"],
                        symbol=tag["symbol"],
                        rule=label,
                        rank_in_time=j + 1,
                        entry_second=t,
                        hour=int(t // 3600 % 24),
                        overlap=int(j > 0 and t - times[j - 1] < 900),
                        paired=int(x["pair"][j]),
                        net_bp=x["net"][j] if x["pair"][j] else np.nan,
                    )
                )
    df = pd.DataFrame(events)
    summary = []
    for (asset, rule), a in df.groupby(["asset", "rule"]):
        r = primary.loc[(asset, rule)]
        p = a[a.paired == 1]
        z = np.sort(p.net_bp.to_numpy())
        assert len(a) == r.signals and len(z) == r.paired and len(z) > 5
        assert np.isclose(z.sum(), r.sum_net, rtol=1e-9, atol=1e-6)
        by_hour = p.groupby("hour").net_bp.sum()
        summary.append(
            dict(
                asset=asset,
                rule=rule,
                signals=len(a),
                overlap=a.overlap.sum(),
                paired=len(p),
                paired_overlap=p.overlap.sum(),
                wins=(z > 0).sum(),
                mean=z.mean(),
                median=np.median(z),
                strongest=z[-1],
                unfavorable=z[0],
                outside_one=z[:-1].mean(),
                outside_five=z[:-5].mean(),
                active_hours=len(by_hour),
                positive_hours=(by_hour > 0).sum(),
            )
        )
    assert len(summary) == 6
    csv(df, T / "snapshot_field_events.csv.gz")
    csv(pd.DataFrame(summary), T / "snapshot_field_tail.csv")


if __name__ == "__main__":
    run()
