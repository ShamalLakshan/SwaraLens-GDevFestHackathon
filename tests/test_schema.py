"""Tests for Pydantic schema models."""

import pytest
from swaralens.schema import Bar, HeaderInfo, LayoutResult, LineCropBox, NoteToken, SheetTranscription


def test_note_token_defaults():
    token = NoteToken(raw_symbol="ස", swara="sa")
    assert token.modifier == "shuddha"
    assert token.octave == "madhya"
    assert token.duration_beats == 1.0
    assert token.confidence == 1.0


def test_bar_serialization():
    notes = [
        NoteToken(raw_symbol="ස", swara="sa", duration_beats=1.0),
        NoteToken(raw_symbol="රි", swara="re", duration_beats=1.0),
    ]
    bar = Bar(bar_index=0, notes=notes, total_beats=2.0)
    data = bar.model_dump()
    assert data["bar_index"] == 0
    assert len(data["notes"]) == 2
    assert data["total_beats"] == 2.0


def test_layout_result():
    header = HeaderInfo(title="Test Song", raga="Yaman", taal="Teentaal")
    lines = [
        LineCropBox(line_index=0, line_type="header", bbox=[0, 0, 100, 1000]),
        LineCropBox(line_index=1, line_type="notation", bbox=[100, 0, 300, 1000]),
    ]
    layout = LayoutResult(header=header, lines=lines)
    assert layout.header.raga == "Yaman"
    assert len(layout.lines) == 2
