"""Tests for Western notation sheet image rendering and multi-format text exports."""

import pytest
from swaralens.mapper import (
    format_abc_notation,
    format_lead_sheet,
    format_tabular_csv,
    format_western_score,
)
from swaralens.schema import Bar, NotationLine, NoteToken, SheetTranscription
from swaralens.sheet_renderer import render_western_sheet_image, sheet_image_to_bytes


@pytest.fixture
def mock_sheet():
    notes1 = [
        NoteToken(raw_symbol="ස", swara="sa", western_note="C4", duration_beats=1.0),
        NoteToken(raw_symbol="රි", swara="re", western_note="D4", duration_beats=1.0),
        NoteToken(raw_symbol="ග", swara="ga", western_note="E4", duration_beats=1.0),
        NoteToken(raw_symbol="ම", swara="ma", western_note="F4", duration_beats=1.0),
    ]
    notes2 = [
        NoteToken(raw_symbol="ප", swara="pa", western_note="G4", duration_beats=1.0),
        NoteToken(raw_symbol="-", swara="sustain", western_note="G4", duration_beats=1.0),
        NoteToken(raw_symbol="ධ", swara="dha", western_note="A4", duration_beats=1.0),
        NoteToken(raw_symbol="නි", swara="ni", western_note="B4", duration_beats=1.0),
    ]
    bar1 = Bar(bar_index=0, notes=notes1, total_beats=4.0, is_valid=True)
    bar2 = Bar(bar_index=1, notes=notes2, total_beats=4.0, is_valid=True)
    line = NotationLine(line_index=0, bars=[bar1, bar2], lyrics="සරස්වතී නමෝස්තුතේ")

    return SheetTranscription(
        title="Saraswati Namostute",
        raga="Bilawal",
        taal="Keherwa",
        tempo_bpm=80,
        tonic="C",
        lines=[line],
    )


def test_western_sheet_image_render(mock_sheet):
    img = render_western_sheet_image(mock_sheet)
    assert img.size[0] == 1400
    assert img.size[1] > 200

    png_bytes = sheet_image_to_bytes(img)
    assert len(png_bytes) > 1000
    # PNG magic bytes
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_lead_sheet_format(mock_sheet):
    # Without octave numbers (default)
    lead = format_lead_sheet(mock_sheet, include_octave=False)
    assert "Saraswati Namostute" in lead
    assert "| C D E F |" in lead
    assert "සරස්වතී නමෝස්තුතේ" in lead

    # With octave numbers
    lead_oct = format_lead_sheet(mock_sheet, include_octave=True)
    assert "| C4 D4 E4 F4 |" in lead_oct


def test_abc_notation_format(mock_sheet):
    abc = format_abc_notation(mock_sheet)
    assert "X:1" in abc
    assert "T:Saraswati Namostute" in abc
    assert "K:C" in abc
    assert "w: සරස්වතී නමෝස්තුතේ" in abc


def test_tabular_csv_format(mock_sheet):
    csv_text = format_tabular_csv(mock_sheet)
    lines = csv_text.strip().split("\n")
    assert len(lines) == 9  # 1 header + 8 notes
    assert "Line_Index,Bar_Index,Note_Index,Western_Note" in lines[0]
    assert "C4" in csv_text
    assert "සරස්වතී නමෝස්තුතේ" in csv_text
