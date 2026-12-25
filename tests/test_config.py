from pathlib import Path

from kneeguard.config import load_config


def test_default_config_loads(tmp_path: Path):
    cfg = load_config(tmp_path)
    assert cfg["privacy"]["allow_temp_uploads"] is False
    assert cfg["fall_logic"]["confirm_seconds"] > 0
