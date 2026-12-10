"""Tests for Swara to Western note names and MIDI pitches mapping."""

import pytest
from swaralens.mapper import SwaraMapper, normalize_tonic
from swaralens.schema import NoteToken


@pytest.fixture
def mapper():
    return SwaraMapper()


def test_sa_pitch_tonic_c(mapper):
    # Sa in madhya octave with tonic C -> C4 (MIDI 60)
    token = NoteToken(raw_symbol="ස", swara="sa", modifier="shuddha", octave="madhya")
    pitch, name = mapper.map_note(token, tonic="C")
    assert pitch == 60
    assert name == "C4"


def test_komal_re_tonic_c(mapper):
    # Komal Re with tonic C -> Db4 / C#4 (MIDI 61)
    token = NoteToken(raw_symbol="රි", swara="re", modifier="komal", octave="madhya")
    pitch, name = mapper.map_note(token, tonic="C")
    assert pitch == 61
    assert name in ["C#4", "Db4"]


def test_tivra_ma_tonic_c(mapper):
    # Tivra Ma with tonic C -> F#4 (MIDI 66)
    token = NoteToken(raw_symbol="ම", swara="ma", modifier="tivra", octave="madhya")
    pitch, name = mapper.map_note(token, tonic="C")
    assert pitch == 66
    assert name == "F#4"


def test_octave_shifts(mapper):
    # Mandra Sa (-1 octave) -> C3 (MIDI 48)
    token_mandra = NoteToken(raw_symbol=".ස", swara="sa", modifier="shuddha", octave="mandra")
    pitch_m, name_m = mapper.map_note(token_mandra, tonic="C")
    assert pitch_m == 48
    assert name_m == "C3"

    # Taar Sa (+1 octave) -> C5 (MIDI 72)
    token_taar = NoteToken(raw_symbol="˙ස", swara="sa", modifier="shuddha", octave="taar")
    pitch_t, name_t = mapper.map_note(token_taar, tonic="C")
    assert pitch_t == 72
    assert name_t == "C5"


def test_tonic_transposition_to_d(mapper):
    # With Tonic D: Sa -> D4 (MIDI 62)
    token = NoteToken(raw_symbol="ස", swara="sa", modifier="shuddha", octave="madhya")
    pitch, name = mapper.map_note(token, tonic="D")
    assert pitch == 62
    assert name == "D4"


def test_rest_mapping(mapper):
    token = NoteToken(raw_symbol="s", swara="rest")
    pitch, name = mapper.map_note(token, tonic="C")
    assert pitch is None
    assert name == "Rest"


def test_normalize_tonic_variants(mapper):
    assert normalize_tonic("Cm") == "C"
    assert normalize_tonic("G Major") == "G"
    assert normalize_tonic("E Minor") == "E"
    assert normalize_tonic("F#m") == "F#"
    assert normalize_tonic("Eb") == "Eb"
    assert mapper.get_tonic_offset("Gm") == 7
    assert mapper.get_tonic_offset("Dm") == 2
