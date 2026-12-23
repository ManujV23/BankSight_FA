import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import data  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Tests use the bundled prices so results do not change from day to day."""
    data.reset()
    monkeypatch.setitem(data._net, "until", time.time() + 1e6)
    monkeypatch.setattr(data, "CACHE", tmp_path)
    yield
    data.reset()
