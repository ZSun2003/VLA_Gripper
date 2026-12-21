"""Measure all frozen tracks independently of the scene renderer."""

import json
import numpy as np
from functools import lru_cache
from .tracks import OriginalTrack as Track, SOURCE_BANK as BANK, STAGES
from .clearance import geometry, LINKS, OUT
from IK_controller.fine_books import BookGuard, CLEAR


@lru_cache(None)
def guard():
    return BookGuard(geometry().books)


def check_raw(key):
    t = Track(key)
    g = geometry()
    gd = guard()
    v = gd.check(g.fk(t.q), g.initial, t.name, t.poses, cutoff=0.015)
    bad = np.flatnonzero(v[:, 0] < CLEAR)
    cases = []
    for s in np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1):
        if not len(s):
            continue
        i = s[np.argmin(v[s, 0])]
        cases.append(
            dict(
                lo=int(s[0]),
                hi=int(s[-1]),
                worst=int(i),
                link=LINKS[int(v[i, 1])],
                book=gd.names[int(v[i, 2])],
                gap_mm=round(float(v[i, 0]) * 1000, 4),
                stage=STAGES[int(t.stages[i])],
            )
        )
    return dict(min_mm=round(float(v[:, 0].min() * 1000), 4), issues=cases)


def raw():
    import multiprocessing as mp

    print(guard().counts)
    keys = sorted(json.loads((BANK / "index.json").read_text())["tracks"])
    with mp.get_context("fork").Pool(7) as pool:
        report = dict(zip(keys, pool.map(check_raw, keys, chunksize=1)))
    (OUT / "fine_old.json").write_text(json.dumps(report, indent=1))
    for key, r in report.items():
        if r["issues"]:
            print(
                key[7:],
                " ".join(
                    f"{i['link']}-{i['book'][-3:]} {i['gap_mm']:.1f}@{i['lo']}-{i['hi']}"
                    for i in r["issues"]
                ),
            )


if __name__ == "__main__":
    raw()
