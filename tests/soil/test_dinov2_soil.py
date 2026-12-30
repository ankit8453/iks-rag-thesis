"""Soil v4 (DINOv2-Base, 4 heads): label rules, by-soil split, records, forward + save/load."""

import json
from collections import Counter
from pathlib import Path

import pytest

from src.soil import dinov2_soil as S

ROOT = Path(__file__).resolve().parents[2]


def test_bins_follow_the_agreed_edges() -> None:
    assert [S.texture_class(v) for v in (0, 11.99, 12, 34.9, 35, 100)] == [0, 0, 1, 1, 2, 2]
    assert [S.stoniness_class(v) for v in (0, 4.9, 5, 29.9, 30, 98)] == [0, 0, 1, 1, 2, 2]


def test_split_is_by_soil_and_stratified() -> None:
    tex = {s: s % 3 for s in range(300)}
    sp = S.split_samples(tex, seed=0)
    assert set(sp) == set(tex)                               # every soil exactly once
    for c in range(3):
        n = Counter(sp[s] for s in tex if tex[s] == c)
        assert n["train"] == 70 and n["val"] == 15 and n["test"] == 15
    assert sp == S.split_samples(tex, seed=0)                # deterministic


def test_frdr_records_skip_missing_views_and_keep_soils_together(tmp_path) -> None:
    import pandas as pd

    rows = []
    for s in (1, 2):
        for k in range(2):
            name = f"images/{s:04d}/{s:04d}_bulk_dry_t_{k}"
            rows.append({"sample": s, "state": "dry" if k else "moist", "%_0.08mm": 40.0 if s == 1 else 3.0,
                         "%_2mm": 50.0, "out_full": f"{name}__full.jpg", "out_c2": f"{name}__c2.jpg"})
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)
    for r in rows[:3]:                                        # last photo has no files -> skipped
        for v in ("out_full", "out_c2"):
            (tmp_path / r[v]).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / r[v]).write_bytes(b"x")
    recs = S.frdr_records(tmp_path / "labels.csv", tmp_path)
    assert len(recs) == 3
    assert {r["labels"]["texture"] for r in recs if r["sample"] == 1} == {2}       # 40% fines -> heavy
    assert all(r["labels"]["stoniness"] == 2 for r in recs)                         # gravel 50% -> high
    assert [r["labels"]["moisture"] for r in recs if r["sample"] == 1] == [1, 0]    # moist, dry
    assert len({r["split"] for r in recs if r["sample"] == 1}) == 1


@pytest.mark.parametrize("name,repo,head,expect", [
    ("phantomfs", "ankit-iiitdmj/iks-soil-phantomfs", "soil_type", {"train": 881, "val": 105, "test": 96}),
    ("sirajganj", "ankit-iiitdmj/iks-soil-sirajganj-moisture", "moisture", {"train": 914, "val": 112, "test": 112}),
])
def test_old_records_use_the_clean_split_and_class_names(name, repo, head, expect) -> None:
    hf = pytest.importorskip("huggingface_hub")
    try:
        parquets = {s: hf.hf_hub_download(repo, f"data/{s}-00000-of-00001.parquet", repo_type="dataset",
                                       local_files_only=True)
                    for s in ("train", "val", "test")}
    except Exception:
        pytest.skip("HF data not reachable")
    recs = S.old_records(name, head, ROOT / "data" / "soil_v4" / f"dedup_{name}.json", parquets)
    assert dict(Counter(r["split"] for r in recs)) == expect
    import pyarrow.parquet as pq   # label comes from class_name, not the parquet's label_idx
    rows = pq.read_table(parquets["train"]).to_pylist()
    first = next(r for r in recs if r["split"] == "train")
    assert S.HEADS[head][first["labels"][head]] in {r["class_name"] for r in rows}

def test_forward_loss_and_save_load_roundtrip(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    from PIL import Image

    model = S.build_model(pretrained=False)
    x = torch.randn(2, 3, S.IMAGE_SIZE, S.IMAGE_SIZE)
    out = model(x)
    assert {h: tuple(v.shape) for h, v in out.items()} == {h: (2, len(c)) for h, c in S.HEADS.items()}
    y = torch.tensor([[2, -1, -1, -1], [-1, 0, 1, 2]])
    loss = S.masked_loss(out, y)
    loss.backward()
    assert model.heads["soil_type"].weight.grad is not None and float(loss) > 0

    torch.save(model.state_dict(), tmp_path / "model.pt")
    (tmp_path / "classes.json").write_text(json.dumps(S.HEADS))
    eng = S.SoilV4Engine(str(tmp_path), device="cpu", tta=True)
    pred = eng.predict(Image.new("RGB", (300, 200), (120, 80, 40)))
    assert set(pred) == set(S.HEADS) and all(n in S.HEADS[h] for h, (n, _) in pred.items())
