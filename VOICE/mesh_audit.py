"""Independent triangle mesh check using Coal, without the fine-box solver."""

import json
import multiprocessing as mp
from .validate_paths import load_path, NEW, OUT, geometry, sha


def inspect(path):
    g = geometry()
    t = load_path(path.stem, NEW)
    gaps = g.gaps(t.q, t.name, t.poses, 0.004, precise=True)
    gap, pair, idx = min((float(x.min()), pair, int(x.argmin())) for pair, x in gaps.items())
    return path.stem, dict(
        mm_lower_bound=round(1000 * min(gap, 0.004), 5),
        index=idx,
        pair=pair,
        ok=bool(gap >= 0.0006),
        hash=sha(path),
    )


if __name__ == "__main__":
    geometry()
    out = OUT / "mesh.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    paths = [p for p in sorted(NEW.glob("*.npz")) if data.get(p.stem, {}).get("hash") != sha(p)]
    with mp.get_context("fork").Pool(7) as pool:
        for k, r in pool.imap_unordered(inspect, paths):
            data[k] = r
            if not r["ok"] or len(data) % 10 == 0:
                print(k, r, flush=True)
            out.write_text(json.dumps(data, indent=1, sort_keys=True))
