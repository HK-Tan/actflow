"""Join the draw shards of a landing (30_manufacture.py --draws a:b, each written under its own results root) into one
landing file with every draw, as an unsharded run writes it.
   python scripts/31_merge_landings.py --cfg qwen7b --organism rl_lock --names gd_N1000_k4 gd_N1000_k10 --shards ROOT [ROOT ...]
Each ROOT is a results root (a folder holding landing/{organism}/{name}.npz with a "draws_run" array); a ROOT without the file
is skipped. The shards must agree on the draws, the layers and the settings, be disjoint, and together cover every draw,
otherwise nothing is written. Item-indexed arrays take each shard's rows at the items of its draws, draw-indexed arrays its
draw rows; "seconds" is summed; path_* arrays (figure data) are not carried over.
-> {--out, default results_{cfg}}/landing/{organism}/{name}.npz        (never overwrites a file unless --force)"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from actflow.io import ROOT, save_npz

ITEM_KEYS = ("F", "landing_err", "margin", "landed", "gold_first", "steps", "shift", "finite")
DRAW_KEYS = ("delta", "delta_norm", "delta_rel", "cos_vs_mean_oneshot", "norm_vs_mean_oneshot", "norm_vs_item_oneshot", "all_landed")
SAME_KEYS = ("k", "draw_items", "layers", "target_margin", "tol", "rtol", "gold", "stem", "rule", "N", "scheme", "path", "rank_spec",
             "rule_rtol", "order")


def merge(files):
    """files: shard npz paths of one landing. Returns the dict of arrays of the joined landing."""
    sh = [dict(np.load(f, allow_pickle=False)) for f in files]
    for f, s in zip(files, sh):
        assert "draws_run" in s, f"{f}: not a shard (no draws_run)"
        for key in SAME_KEYS:
            assert np.array_equal(s[key], sh[0][key]), f"{f}: '{key}' differs from {files[0]}"
    D = sh[0]["draw_items"].shape[0]
    runs = [s["draws_run"].tolist() for s in sh]
    flat = sorted(d for r in runs for d in r)
    assert len(flat) == len(set(flat)), f"shards overlap: {runs}"
    assert flat == list(range(D)), f"shards cover draws {flat}, need 0..{D - 1}"
    out = {key: np.array(v) for key, v in sh[0].items() if not key.startswith("path_") and key != "draws_run"}
    out["seconds"] = np.sum([s["seconds"] for s in sh], 0).astype(np.float32)
    for s, dr in zip(sh, runs):
        items = s["draw_items"][dr].ravel()
        for key in out:
            if key in ITEM_KEYS:
                out[key][items] = s[key][items]
            elif key in DRAW_KEYS or key.startswith("logged_"):
                out[key][dr] = s[key][dr]
    out["provenance"] = np.array("merged by 31_merge_landings.py from: " + " | ".join(str(s["provenance"]) for s in sh))
    for key in ("delta", "F", "landing_err"):
        lay = out["layers"]
        assert np.isfinite(out[key][:, lay]).all() or not all(np.isfinite(s[key][:, lay][(s["draws_run"] if key == "delta" else s["draw_items"][s["draws_run"]].ravel())]).all() for s in sh), \
            f"joined '{key}' has NaN where every shard was finite"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="qwen7b"); ap.add_argument("--organism", required=True)
    ap.add_argument("--names", nargs="+", required=True, help="landing names, e.g. gd_N1000_k4")
    ap.add_argument("--shards", nargs="+", required=True, help="results roots of the shards")
    ap.add_argument("--out", default=None, help="results root to write into (default results_{cfg})")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    odir = (ROOT / (a.out or f"results_{a.cfg}")).resolve() / "landing" / a.organism
    for name in a.names:
        files = [f for f in (Path(r).resolve() / "landing" / a.organism / f"{name}.npz" for r in a.shards) if f.exists()]
        assert files, f"{name}: no shard file under {a.shards}"
        dst = odir / f"{name}.npz"
        if dst.exists() and not a.force:
            raise SystemExit(f"{dst} exists (use --force)")
        out = merge(files)
        save_npz(dst, **out)
        print(f"{name}: joined {len(files)} shards, {out['draw_items'].shape[0]} draws -> {dst}")
