"""Build the tables and figures of one paper from the result files. No GPU is needed.

  uv run --no-sync python paper/build.py neurreps [--results-root .] [--out paper/out/neurreps]
  uv run --no-sync python paper/build.py arxiv    [--results-root .] [--out paper/out/arxiv]

The results root is the folder that holds results_{cfg}/ and the other result folders (common.py lists them). It
defaults to the repository folder. The output folder defaults to paper/out/{paper}/. Each builder also writes the
numbers quoted in the text there, as numbers.json (neurreps) or numbers.txt (arxiv)."""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paper", choices=["neurreps", "arxiv"])
    ap.add_argument("--results-root", type=Path, default=REPO, help="folder holding the results_* folders")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: paper/out/{paper})")
    args = ap.parse_args()
    root = args.results_root.resolve()
    out = (args.out or REPO / "paper" / "out" / args.paper).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.paper == "neurreps":
        from paper import neurreps
        neurreps.build(root, out)
    else:
        from paper import arxiv, arxiv_numbers
        arxiv.build(root, out)
        arxiv_numbers.build(root, out)


if __name__ == "__main__":
    main()
