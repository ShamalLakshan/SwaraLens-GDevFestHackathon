"""Tests for deterministic validation engine."""

import pytest
from swaralens.schema import Bar, NotationLine, NoteToken, SheetTranscription
from swaralens.validate import RuleValidator


@pytest.fixture
def validator():
    return RuleValidator()


def test_valid_bar_keherwa(validator):
    # Keherwa requires 4 beats per bar
    notes = [
        NoteToken(raw_symbol="ස", swara="sa", duration_beats=1.0),
        NoteToken(raw_symbol="රි", swara="re", duration_beats=1.0),
        NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0),
        NoteToken(raw_symbol="ම", swara="ma", duration_beats=1.0),
    ]
    bar = Bar(bar_index=0, notes=notes)
    is_valid = validator.validate_bar(bar, "Keherwa")
    assert is_valid is True
    assert bar.is_valid is True
    assert len(bar.validation_errors) == 0


def test_invalid_beat_count(validator):
    # 3 beats in Keherwa (expects 4)
    notes = [
        NoteToken(raw_symbol="ස", swara="sa", duration_beats=1.0),
        NoteToken(raw_symbol="රි", swara="re", duration_beats=1.0),
        NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0),
    ]
    bar = Bar(bar_index=0, notes=notes)
    is_valid = validator.validate_bar(bar, "Keherwa")
    assert is_valid is False
    assert any("Beat count mismatch" in err for err in bar.validation_errors)


def test_achala_swara_modifier_error(validator):
    # Sa cannot be komal or tivra
    notes = [
        NoteToken(raw_symbol="ස", swara="sa", modifier="komal", duration_beats=1.0),
        NoteToken(raw_symbol="රි", swara="re", duration_beats=1.0),
        NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0),
        NoteToken(raw_symbol="ම", swara="ma", duration_beats=1.0),
    ]
    bar = Bar(bar_index=0, notes=notes)
    is_valid = validator.validate_bar(bar, "Keherwa")
    assert is_valid is False
    assert any("achala" in err.lower() for err in bar.validation_errors)


def test_tivra_ma_allowed_others_rejected(validator):
    # Ma tivra is valid
    notes = [
        NoteToken(raw_symbol="ම", swara="ma", modifier="tivra", duration_beats=4.0),
    ]
    bar = Bar(bar_index=0, notes=notes)
    assert validator.validate_bar(bar, "Keherwa") is True

    # Pa tivra is invalid
    notes_bad = [
        NoteToken(raw_symbol="ප", swara="pa", modifier="tivra", duration_beats=4.0),
    ]
    bar_bad = Bar(bar_index=0, notes=notes_bad)
    assert validator.validate_bar(bar_bad, "Keherwa") is False


def test_western_time_signatures_and_plus_rests(validator):
    notes_4_4 = [
        NoteToken(raw_symbol="+", swara="rest", duration_beats=1.0),
        NoteToken(raw_symbol="+", swara="rest", duration_beats=1.0),
        NoteToken(raw_symbol="+", swara="rest", duration_beats=1.0),
        NoteToken(raw_symbol="ග̲", swara="ga", modifier="komal", duration_beats=1.0),
    ]
    assert validator.validate_bar(Bar(bar_index=0, notes=notes_4_4), "4/4") is True

    notes_3_4 = [
        NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0),
        NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0),
        NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0),
    ]
    assert validator.validate_bar(Bar(bar_index=0, notes=notes_3_4), "3/4") is True
    assert validator.validate_bar(Bar(bar_index=0, notes=notes_3_4), "Keherwa") is False


def test_infer_taal_when_unspecified(validator):
    bars = [
        Bar(
            bar_index=i,
            notes=[
                NoteToken(raw_symbol="ස", swara="sa", duration_beats=1.0),
                NoteToken(raw_symbol="රි", swara="re", duration_beats=1.0),
                NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0),
            ],
        )
        for i in range(6)
    ]
    sheet = SheetTranscription(lines=[NotationLine(line_index=0, bars=bars)])
    assert validator.infer_taal_if_unspecified(sheet, None) == "Dadra"
    assert validator.infer_taal_if_unspecified(sheet, "4/4") == "Keherwa"
