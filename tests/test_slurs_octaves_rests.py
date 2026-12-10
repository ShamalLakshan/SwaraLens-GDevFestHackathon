"""Tests verifying that rests, grouped notes (slurs on top/bottom), and octave dots are accurately handled and translated."""

import pytest
from swaralens.mapper import (
    SwaraMapper,
    format_abc_notation,
    format_lead_sheet,
    format_western_score,
)
from swaralens.schema import Bar, NotationLine, NoteToken, SheetTranscription
from swaralens.validate import RuleValidator


@pytest.fixture
def complex_notation_sheet():
    """A realistic measure containing:
    1. Dot on top (Taar Sa) -> 1.0 beat (C5)
    2. Grouped notes under slur (Re + Ga) -> 0.5 beats each (D4 + E4)
    3. Dot on bottom (Mandra Ni) -> 1.0 beat (B3)
    4. Rest symbol 's' -> 1.0 beat (Rest / z)
    Total measure duration: 1.0 + 0.5 + 0.5 + 1.0 + 1.0 = 4.0 beats (Keherwa taal)
    """
    notes = [
        NoteToken(raw_symbol="˙ස", swara="sa", modifier="shuddha", octave="taar", duration_beats=1.0),
        NoteToken(raw_symbol="රි", swara="re", modifier="shuddha", octave="madhya", duration_beats=0.5),
        NoteToken(raw_symbol="ග", swara="ga", modifier="shuddha", octave="madhya", duration_beats=0.5),
        NoteToken(raw_symbol=".නි", swara="ni", modifier="shuddha", octave="mandra", duration_beats=1.0),
        NoteToken(raw_symbol="s", swara="rest", modifier="shuddha", octave="madhya", duration_beats=1.0),
    ]
    bar = Bar(bar_index=0, notes=notes)
    line = NotationLine(line_index=0, bars=[bar], lyrics="පායන සඳ")
    sheet = SheetTranscription(
        title="Complex Slur and Octave Test",
        raga="Bilawal",
        taal="Keherwa",
        tempo_bpm=80,
        tonic="C",
        lines=[line],
    )
    # Map Western pitches
    mapper = SwaraMapper()
    return mapper.map_sheet(sheet, tonic="C")


def test_octave_dots_pitch_translation(complex_notation_sheet):
    bar = complex_notation_sheet.lines[0].bars[0]
    note_taar = bar.notes[0]
    note_mandra = bar.notes[3]

    # 1. Dot on top: Taar Sa (octave 5) -> C5 (MIDI 72)
    assert note_taar.western_note == "C5"
    assert note_taar.midi_pitch == 72

    # 2. Dot on bottom: Mandra Ni (octave 3) -> B3 (MIDI 59)
    assert note_mandra.western_note == "B3"
    assert note_mandra.midi_pitch == 59


def test_rests_translation(complex_notation_sheet):
    bar = complex_notation_sheet.lines[0].bars[0]
    note_rest = bar.notes[4]

    # Rest symbol 's' translates to "Rest" with no MIDI pitch
    assert note_rest.swara == "rest"
    assert note_rest.western_note == "Rest"
    assert note_rest.midi_pitch is None


def test_slurred_grouping_lead_sheet(complex_notation_sheet):
    # In lead sheet format, the sub-divided notes under the slur (D E) must be grouped in parentheses
    # Octave numbers are omitted by default (C instead of C5, D instead of D4)
    lead = format_lead_sheet(complex_notation_sheet, include_octave=False)
    assert "| C (D E) B Rest ||" in lead

    # When include_octave=True, full pitch names with octaves are preserved
    lead_oct = format_lead_sheet(complex_notation_sheet, include_octave=True)
    assert "| C5 (D4 E4) B3 Rest ||" in lead_oct


def test_abc_notation_duration_and_octave_encoding(complex_notation_sheet):
    abc = format_abc_notation(complex_notation_sheet)
    # C5 in ABC is 'c', D4/E4 half beat is 'D/2 E/2', B3 (octave 3) is 'B,', and rest is 'z'
    assert "c" in abc
    assert "D/2" in abc
    assert "E/2" in abc
    assert "B," in abc
    assert "z" in abc


def test_validation_passes_with_slurs_and_rests(complex_notation_sheet):
    validator = RuleValidator()
    bar = complex_notation_sheet.lines[0].bars[0]
    is_valid = validator.validate_bar(bar, "Keherwa")
    # Keherwa requires 4.0 beats. 1.0 + 0.5 + 0.5 + 1.0 + 1.0 = 4.0 beats exactly
    assert is_valid is True
    assert bar.total_beats == 4.0
