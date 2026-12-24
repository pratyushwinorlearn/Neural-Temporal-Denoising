"""Accept the exact pre-relocation fingerprint only for the equivalently moved source."""

import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "configs/render_compatibility.json"


def accepts(recorded, current, role):
    if recorded == current:
        return True
    if not PATH.exists():
        return False
    mapping = json.loads(PATH.read_text(encoding="utf-8"))[role]
    return current == mapping["relocated"] and recorded == mapping["original"]
