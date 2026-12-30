"""Find copied / near-copied images in the old soil datasets (Phantom-fs, Sirajganj).

Kaggle soil sets contain many copies. A copy split across train and test inflates test
accuracy. This script hashes every image (exact md5 + 64-bit perceptual hash), groups
near-copies (pHash distance <= 10: checked by eye, 2026-12-30, every pair <= 8 was the same photo), and writes per-image records so training can split by group.

    python scripts/soil_dedup.py              # report + data/soil_v4/dedup_<name>.json
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "soil_v4"
REPOS = {"phantomfs": "ankit-iiitdmj/iks-soil-phantomfs",
         "sirajganj": "ankit-iiitdmj/iks-soil-sirajganj-moisture"}
SPLITS = ("train", "val", "test")


def load(repo: str):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    rows = []
    for s in SPLITS:
        t = pq.read_table(hf_hub_download(repo, f"data/{s}-00000-of-00001.parquet", repo_type="dataset"))
        for i, r in enumerate(t.to_pylist()):
            rows.append({"split": s, "idx": i, "label": r["class_name"], "bytes": r["image"]["bytes"]})
    return rows


def main(threshold: int) -> None:
    import imagehash
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    for name, repo in REPOS.items():
        rows = load(repo)
        for r in rows:
            r["md5"] = hashlib.md5(r["bytes"]).hexdigest()
            with Image.open(io.BytesIO(r["bytes"])) as im:
                r["phash"] = imagehash.phash(im.convert("RGB"))
        n = len(rows)
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        dists = Counter()
        for i in range(n):
            for j in range(i + 1, n):
                d = rows[i]["phash"] - rows[j]["phash"]
                if d <= 12: dists[d] += 1
                if rows[i]["md5"] == rows[j]["md5"] or d <= threshold:
                    parent[find(i)] = find(j)
        groups = defaultdict(list)
        for i in range(n): groups[find(i)].append(i)
        gid = {i: g for g, (root, mem) in enumerate(groups.items()) for i in mem}
        exact = n - len({r["md5"] for r in rows})
        multi = [m for m in groups.values() if len(m) > 1]
        split_of = lambda m: {rows[i]["split"] for i in m}
        cross = [m for m in multi if len(split_of(m)) > 1]
        test_leak = sum(1 for i, r in enumerate(rows) if r["split"] == "test"
                        and any(rows[j]["split"] != "test" for j in groups[find(i)]))
        conflict = [m for m in multi if len({rows[i]["label"] for i in m}) > 1]
        print(f"\n== {name}: {n} images ({Counter(r['split'] for r in rows)})")
        print(f"   exact copies (md5): {exact}")
        print(f"   pHash pair-distance counts 0..12: {[dists[d] for d in range(13)]}")
        print(f"   groups with >1 image (threshold {threshold}): {len(multi)}, images in them: {sum(map(len, multi))}")
        print(f"   groups spanning splits: {len(cross)} | test images with a copy in train/val: "
              f"{test_leak}/{sum(r['split'] == 'test' for r in rows)}")
        print(f"   groups with conflicting labels: {len(conflict)}")
        print(f"   unique images after dedup: {len(groups)}")
        # Clean split. Clean test = old-test images whose group never touches train/val, one
        # image per group, so the old model (trained on the old train) and the new model are
        # scored on the same clean test. A test image with a copy in train/val is dropped from
        # test; its train/val copy stays (one per group). Groups with conflicting labels are
        # dropped everywhere. Train/val keep one image per group.
        conflict_g = {gid[m[0]] for m in conflict}
        leak_g = {gid[m[0]] for m in cross if "test" in split_of(m)}
        seen, recs = set(), []
        order = sorted(range(n), key=lambda i: SPLITS.index(rows[i]["split"]))  # train first
        uses = {}
        for i in order:
            r, g = rows[i], gid[i]
            if g in conflict_g:
                use = "drop_label_conflict"
            elif r["split"] == "test" and g in leak_g:
                use = "drop_test_leak"
            else:
                use = "drop_dup" if g in seen else r["split"]
            if not use.startswith("drop"):
                seen.add(g)
            uses[i] = use
        for i, r in enumerate(rows):
            g, use = gid[i], uses[i]
            recs.append({"split": r["split"], "idx": r["idx"], "label": r["label"], "md5": r["md5"],
                         "phash": str(r["phash"]), "group": g, "use": use})
        print(f"   clean split: {dict(Counter(x['use'] for x in recs))}")
        (OUT / f"dedup_{name}.json").write_text(json.dumps(
            {"repo": repo, "threshold": threshold, "records": recs}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
