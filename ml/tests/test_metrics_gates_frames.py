from pathlib import Path

import pytest

from pbml import frames, gates, metrics

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_classification_report_hand_worked():
    y_true = ["dink", "dink", "drive", "drop", "dink", "drive"]
    y_pred = ["dink", "unknown", "drive", "dink", "dink", "drop"]
    r = metrics.classification_report(y_true, y_pred)
    # dink: tp=2 fp=1 fn=1 -> p=r=f1=2/3
    assert r["per_class"]["dink"] == {"precision": 0.6667, "recall": 0.6667, "f1": 0.6667, "support": 3}
    # drive: tp=1 fp=0 fn=1 -> f1 = 2/3 ; drop: tp=0 -> f1 = 0
    assert r["per_class"]["drive"]["f1"] == 0.6667 and r["per_class"]["drop"]["f1"] == 0.0
    assert r["macro_f1"] == round((0.6667 + 0.6667 + 0.0) / 3, 4)
    assert r["unknown_rate"] == round(1 / 6, 4)
    assert "unknown" not in r["per_class"]  # abstaining is not a class to score


def test_selective_accuracy_and_ece():
    s = metrics.selective_accuracy(["a", "b", "c"], ["a", "x", "c"], [0.9, 0.4, 0.7], threshold=0.6)
    assert s == {"threshold": 0.6, "coverage": 0.6667, "accuracy": 1.0}
    assert metrics.expected_calibration_error([1.0, 1.0], [True, True]) == 0.0
    assert metrics.expected_calibration_error([0.9, 0.9], [False, False]) == 0.9


def test_event_matching_is_one_to_one():
    r = metrics.match_events([1000, 2000, 3000], [1050, 1100, 2900, 5000], tol_ms=200)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 2, 1)
    assert r["mean_abs_error_ms"] == 75.0


def test_rally_boundaries():
    gt = [(0, 10_000), (15_000, 30_000)]
    pred = [(300, 9_500), (16_500, 30_200)]
    r = metrics.rally_boundary_scores(gt, pred, tol_ms=1000)
    assert r["start"]["tp"] == 1 and r["end"]["tp"] == 2
    assert r["boundary_f1"] == 0.75


def test_detection_and_iou():
    assert metrics.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert metrics.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    gt = {0: [(0, 0, 10, 10), (50, 50, 60, 60)]}
    pred = {0: [((1, 1, 10, 10), 0.9), ((100, 100, 110, 110), 0.8)]}
    r = metrics.detection_scores(gt, pred, iou_thr=0.5)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)


def test_id_switches_ignore_gaps():
    r = metrics.id_switches({"AJ": [1, 1, None, 1, 2, 2], "MR": [3, None, 3]})
    assert r["id_switches"] == 1 and r["per_player"] == {"AJ": 1, "MR": 0}


def test_reprojection_error_identity_and_scale():
    ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert metrics.reprojection_error(ident, [(0, 0), (3, 4)], [(0, 0), (3, 4)])["mean_px"] == 0.0
    scale = [[100, 0, 0], [0, 100, 0], [0, 0, 1]]  # metres -> pixels
    r = metrics.reprojection_error(scale, [(1, 1)], [(103, 104)])
    assert r["mean_px"] == 5.0


def test_gates_pass_fail_and_missing():
    cfg = gates.load_config(CONFIGS / "shot_classification.yaml")
    report = {"macro_f1": 0.72, "unknown_rate": 0.1, "ece": 0.05,
              "per_class": {"serve": {"recall": 0.95}, "dink": {"recall": 0.7}}}
    ok, rows = gates.check_gates(report, cfg["gates"])
    assert not ok
    failed = {r.metric for r in rows if not r.passed}
    assert failed == {"per_class.dink.recall"}
    ok2, rows2 = gates.check_gates({}, {"macro_f1": {"op": ">=", "value": 0.7}})
    assert not ok2 and rows2[0].note == "missing from report"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_config_has_valid_gates(path: Path):
    cfg = gates.load_config(path)
    assert cfg["component"] == path.stem
    assert cfg["gates"], "each component needs at least one release gate"
    for rule in cfg["gates"].values():
        assert rule["op"] in gates.OPS and isinstance(rule["value"], (int, float))


def test_frame_plans_and_commands():
    assert frames.plan_sparse(25, 10) == [0, 10, 20]
    assert frames.plan_uniform(2, fps=2) == [0, 0.5, 1.0, 1.5, 2.0]
    assert frames.plan_windows([1000, 1500, 5000], 300, 300, merge_gap_ms=100) == [(700, 1800), (4700, 5300)]
    assert frames.plan_windows([100], 600, 600, duration_ms=500) == [(0, 500)]
    cmds = frames.ffmpeg_commands(Path("v.mp4"), Path("out"), "windows", windows=[(700, 1800)], window_fps=60)
    assert cmds[0][:6] == ["ffmpeg", "-hide_banner", "-ss", "0.700", "-to", "1.800"]
    with pytest.raises(ValueError):
        frames.ffmpeg_commands(Path("v.mp4"), Path("out"), "nope")
