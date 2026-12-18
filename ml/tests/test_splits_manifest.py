from pathlib import Path

import pytest

from pbml import manifest, splits
from pbml.manifest import DatasetItem, Rights

OK = Rights(status="authorised", permitted_uses=["train", "eval"])


def item(i: int, match: str, rights: Rights = OK, venue: str | None = None, group: str | None = None,
         quality: str = "ok") -> DatasetItem:
    return DatasetItem(item_id=f"{match}-{i:02d}", match_id=match, source_group=group, uri=f"s3://raw/{match}-{i}.mp4",
                       sha256=f"{i:064x}", size_bytes=1, venue=venue, quality=quality, rights=rights)


def test_same_match_never_spans_splits():
    items = [item(i, f"m{i % 7}") for i in range(40)]
    a = splits.assign_splits(items)
    assert splits.check_leakage(items, a) == []


def test_assignment_is_stable_when_matches_are_added():
    base = [item(i, f"m{i}") for i in range(20)]
    a1 = splits.assign_splits(base)
    a2 = splits.assign_splits(base + [item(99, "new-match")])
    assert all(a1[k] == a2[k] for k in a1)


def test_gold_and_holdout_venue():
    items = [item(1, "gold-match"), item(2, "m2", venue="chennai-court-3"), item(3, "m3")]
    a = splits.assign_splits(items, gold=["gold-match"], holdout_venues=["chennai-court-3"])
    assert a["gold-match-01"] == "gold"
    assert a["m2-02"] == "test"


def test_unauthorised_or_unsuitable_footage_is_excluded():
    pending = Rights(status="pending", permitted_uses=["train", "eval"])
    eval_only = Rights(status="authorised", permitted_uses=["eval"])
    items = [item(1, "a", pending), item(2, "b", quality="unsuitable")]
    a = splits.assign_splits(items)
    assert set(a.values()) == {"excluded"}
    # eval-only footage can never land in train
    many = [item(i, f"e{i}", eval_only) for i in range(30)]
    assert "train" not in splits.assign_splits(many).values()


def test_source_group_keeps_recordings_together():
    items = [item(1, "m1", group="rec-A"), item(2, "m2", group="rec-A")]
    a = splits.assign_splits(items)
    assert a["m1-01"] == a["m2-02"]


def test_bad_ratios_rejected():
    with pytest.raises(ValueError):
        splits.assign_splits([], ratios=(0.5, 0.5, 0.5))


def test_manifest_roundtrip_and_hash(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    it = manifest.build_item(video, "m1", OK, venue="hub")
    assert it.item_id.startswith("m1-") and it.size_bytes == 18
    path = tmp_path / "manifest.jsonl"
    manifest.write_manifest(manifest.upsert([], it), path)
    assert manifest.read_manifest(path) == [it]
    with pytest.raises(ValueError):
        manifest.write_manifest([it, it], path)


def test_split_file_and_gold_reader(tmp_path: Path):
    gold = tmp_path / "gold.txt"
    gold.write_text("# comment\nmatch-a\n\nmatch-b\n", encoding="utf-8")
    assert splits.read_gold(gold) == ["match-a", "match-b"]
    out = tmp_path / "splits" / "ds-test-v1.json"
    splits.write_split_file({"x": "train", "y": "gold"}, out, {"name": "ds-test-v1"})
    assert '"train": 1' in out.read_text(encoding="utf-8")
