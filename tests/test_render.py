"""Tests for MIDI generation and WAV synthesis rendering."""

import pytest
from swaralens.render import midi_pitch_to_freq, midi_to_bytes, render_midi, synthesize_wav
from swaralens.schema import Bar, NotationLine, NoteToken, SheetTranscription


@pytest.fixture
def sample_sheet():
    notes = [
        NoteToken(raw_symbol="ස", swara="sa", duration_beats=1.0, midi_pitch=60, western_note="C4"),
        NoteToken(raw_symbol="රි", swara="re", duration_beats=1.0, midi_pitch=62, western_note="D4"),
        NoteToken(raw_symbol="ග", swara="ga", duration_beats=1.0, midi_pitch=64, western_note="E4"),
        NoteToken(raw_symbol="s", swara="rest", duration_beats=1.0, midi_pitch=None, western_note="Rest"),
    ]
    bar = Bar(bar_index=0, notes=notes, total_beats=4.0)
    line = NotationLine(line_index=0, bars=[bar])
    return SheetTranscription(
        title="Test Sheet",
        raga="Bilawal",
        taal="Keherwa",
        tempo_bpm=120,
        tonic="C",
        lines=[line],
    )


def test_freq_conversion():
    # A4 is MIDI 69 -> 440 Hz
    assert round(midi_pitch_to_freq(69), 1) == 440.0
    # Middle C (C4) is MIDI 60 -> ~261.63 Hz
    assert round(midi_pitch_to_freq(60), 1) == 261.6


def test_midi_render(sample_sheet):
    midi_file = render_midi(sample_sheet)
    assert len(midi_file.tracks) > 0
    raw_bytes = midi_to_bytes(midi_file)
    assert len(raw_bytes) > 0
    # MIDI header starts with b'MThd'
    assert raw_bytes.startswith(b"MThd")


def test_wav_synthesis(sample_sheet):
    wav_bytes = synthesize_wav(sample_sheet, sample_rate=22050)
    assert len(wav_bytes) > 0
    # WAV header starts with b'RIFF'
    assert wav_bytes.startswith(b"RIFF")
