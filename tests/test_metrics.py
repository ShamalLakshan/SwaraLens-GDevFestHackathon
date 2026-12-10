"""Tests for evaluation metrics (Symbol Error Rate and Note Accuracy)."""

import pytest
from eval.metrics import (
    calculate_bar_validity_rate,
    calculate_note_accuracy,
    calculate_symbol_error_rate,
)
from swaralens.schema import Bar, NotationLine, NoteToken, SheetTranscription


def create_sheet(symbols: list[str], western_notes: list[str]) -> SheetTranscription:
    notes = [
        NoteToken(raw_symbol=s, swara="sa", western_note=wn, duration_beats=1.0)
        for s, wn in zip(symbols, western_notes)
    ]
    bar = Bar(bar_index=0, notes=notes, is_valid=True)
    return SheetTranscription(lines=[NotationLine(line_index=0, bars=[bar])])


def test_ser_identical():
    s1 = create_sheet(["ස", "රි", "ග"], ["C4", "D4", "E4"])
    s2 = create_sheet(["ස", "රි", "ග"], ["C4", "D4", "E4"])
    assert calculate_symbol_error_rate(s1, s2) == 0.0
    assert calculate_note_accuracy(s1, s2) == 1.0


def test_ser_with_error():
    s1 = create_sheet(["ස", "රි", "ග", "ම"], ["C4", "D4", "E4", "F4"])
    # 1 note different
    s2 = create_sheet(["ස", "රි", "ප", "ම"], ["C4", "D4", "G4", "F4"])
    # Note accuracy should be 3/4 = 0.75
    assert calculate_note_accuracy(s1, s2) == 0.75


def test_bar_validity_rate():
    bar1 = Bar(bar_index=0, is_valid=True)
    bar2 = Bar(bar_index=1, is_valid=False)
    sheet = SheetTranscription(lines=[NotationLine(line_index=0, bars=[bar1, bar2])])
    rate, valid, total = calculate_bar_validity_rate(sheet)
    assert rate == 0.5
    assert valid == 1
    assert total == 2
