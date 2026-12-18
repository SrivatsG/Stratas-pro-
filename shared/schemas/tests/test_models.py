import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from pickleball_schemas import SCHEMA_VERSION, Correction, Rally, ShotEvent
from pickleball_schemas.export_json import export

EXAMPLE = {
    "event_id": "e1", "match_id": "m1", "rally_id": "r18", "timestamp_ms": 48210, "event_type": "shot",
    "actor_track_id": "player_2", "shot_class": "dink", "image_xy": [812, 391], "court_xy_m": [1.46, 0.64],
    "confidence": 0.78, "provenance": "model_candidate", "model_version": "shot-classifier-0.3.1",
    "annotation_status": "needs_review", "source_clip": {"start_ms": 47000, "end_ms": 49500},
}


def test_example_event_from_requirements_validates():
    e = ShotEvent.model_validate(EXAMPLE)
    assert e.schema_version == SCHEMA_VERSION and e.shot_class == "dink"


@pytest.mark.parametrize("patch, reason", [
    ({"shot_class": None}, "shots need a class, 'unknown' if undecidable"),
    ({"model_version": None}, "model candidates must record a version"),
    ({"confidence": 1.4}, "confidence is 0..1"),
    ({"source_clip": {"start_ms": 5, "end_ms": 1}}, "clips must be ordered"),
    ({"surprise": 1}, "unknown fields are rejected"),
])
def test_invalid_events_rejected(patch, reason):
    with pytest.raises(ValidationError):
        ShotEvent.model_validate({**EXAMPLE, **patch})


def test_unknown_is_a_valid_class_and_human_labels_need_no_model():
    e = ShotEvent.model_validate({**EXAMPLE, "shot_class": "unknown", "provenance": "human_label", "model_version": None})
    assert e.shot_class == "unknown"


def test_rally_and_correction():
    with pytest.raises(ValidationError):
        Rally(rally_id="r", match_id="m", start_ms=10, end_ms=5, confidence=0.9, provenance="human_label")
    c = Correction(correction_id="c1", object_type="shot_event", object_id="e1", field="shot_class",
                   original_value="unknown", corrected_value="volley", user_id="coach-1", created_at="2026-11-05T10:00:00Z")
    assert c.review_status == "pending" and c.original_value == "unknown"


def test_json_schema_export(tmp_path: Path):
    paths = export(tmp_path)
    assert {p.stem for p in paths} >= {"ShotEvent.schema", "Rally.schema"}
    schema = json.loads((tmp_path / "ShotEvent.schema.json").read_text(encoding="utf-8"))
    assert schema["$id"].endswith(SCHEMA_VERSION) and "shot_class" in schema["properties"]
