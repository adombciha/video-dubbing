from pathlib import Path
from types import SimpleNamespace

import numpy as np

import live_bar as live
from dubbing_common import Settings

ROOT = Path(__file__).resolve().parent.parent


def test_glossary_defines_the_four_terms_with_en_dash():
    text = (ROOT / "GLOSSARY.md").read_text(encoding="utf-8")
    for term in ("**Segment**:", "**Chunk**:", "**File mode**:", "**Live mode**:"):
        assert term in text
    assert "3–5 seconds" in text
    assert "_Avoid_: segment (in live mode), frame, buffer" in text


def test_no_source_file_still_mentions_the_old_error_name():
    skip = {Path(__file__).resolve(), ROOT / "tests" / "test_live_bar.py"}
    for path in [*ROOT.glob("*.py"), *ROOT.glob("tests/*.py"), ROOT / "README.md"]:
        if path.exists() and path not in skip:
            assert "SegmentTranslationError" not in path.read_text(encoding="utf-8"), path


def test_process_maps_chunk_error_to_source_only_result():
    engine = live.LiveEngine(Settings(), "en", "zh")
    engine.whisper = SimpleNamespace(transcribe=lambda *a, **k: ([SimpleNamespace(text="Hi")], None))

    def boom(_source):
        raise live.ChunkTranslationError("本段翻譯失敗，顯示原文。")

    engine.translate = boom
    result = engine.process(np.ones(live.RATE, dtype=np.float32))
    assert result["source"] == "Hi"
    assert result["text"] == ""
    assert result["translation_failed"] is True
