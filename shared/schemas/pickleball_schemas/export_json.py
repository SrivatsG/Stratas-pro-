"""Write a JSON Schema file per record so the TypeScript side can share the contract.

    python -m pickleball_schemas.export_json [out_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .models import ALL_MODELS, SCHEMA_VERSION


def export(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for model in ALL_MODELS:
        schema = model.model_json_schema()
        schema["$id"] = f"pickleball/{model.__name__}/{SCHEMA_VERSION}"
        path = out_dir / f"{model.__name__}.schema.json"
        path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "json"
    for p in export(target):
        print(p)
