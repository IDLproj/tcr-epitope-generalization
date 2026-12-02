"""
Re-add the committed seeds to a manifest that a partial rebuild overwrote.

make_tchard_splits writes manifest["seeds"] from scratch each run, so building
only seeds 1-4 drops seed 0's stats and test_epitopes. This takes the union:
seeds already committed are kept as committed, new seeds are added.

    python merge_manifest.py splits/tchard/RN/hard/manifest.json
"""

import json
import subprocess
import sys
from pathlib import Path


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1
                else "splits/tchard/RN/hard/manifest.json")

    current = json.loads(path.read_text())
    committed = json.loads(subprocess.run(
        ["git", "show", f"HEAD:{path.as_posix()}"],
        capture_output=True, text=True, check=True).stdout)

    if current["params"] != committed["params"]:
        differing = {k for k in set(current["params"]) | set(committed["params"])
                     if current["params"].get(k) != committed["params"].get(k)}
        sys.exit(
            f"params differ on {sorted(differing)} -- the rebuild did not use "
            "the same filters as the committed splits. Stop and check before merging:\n"
            f"  committed: { {k: committed['params'].get(k) for k in differing} }\n"
            f"  current:   { {k: current['params'].get(k) for k in differing} }"
        )

    merged = dict(current)
    # committed entries win: they are the frozen reference other results cite
    merged["seeds"] = {**current["seeds"], **committed["seeds"]}
    merged["seeds"] = {k: merged["seeds"][k] for k in sorted(merged["seeds"], key=int)}

    kept = sorted(set(committed["seeds"]) & set(current["seeds"]), key=int)
    added = sorted(set(current["seeds"]) - set(committed["seeds"]), key=int)
    restored = sorted(set(committed["seeds"]) - set(current["seeds"]), key=int)

    path.write_text(json.dumps(merged, indent=2) + "\n")

    print(f"seeds now in {path}: {list(merged['seeds'])}")
    print(f"  restored from HEAD: {restored or 'none'}")
    print(f"  added by the rebuild: {added or 'none'}")
    print(f"  already present, kept as committed: {kept or 'none'}")

    for seed, entry in merged["seeds"].items():
        test = next(s for s in entry["stats"] if s["split"] == "test")
        print(f"  seed {seed}: test {test['n_rows']:,} rows, "
              f"{test['n_epitopes']} epitopes, pos_frac {test['pos_frac']}")


if __name__ == "__main__":
    main()
