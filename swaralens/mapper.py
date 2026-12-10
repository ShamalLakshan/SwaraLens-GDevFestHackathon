"""Pass 6: Swara to Western note names and MIDI pitches mapping (configurable tonic)."""

import logging
from typing import Dict, Optional, Tuple
import yaml

import config
from swaralens.schema import NoteToken, SheetTranscription

logger = logging.getLogger(__name__)

# Semitone offsets for tonic pitch relative to C
TONIC_SEMITONES: Dict[str, int] = {
    "C": 0, "C#": 1, "DB": 1,
    "D": 2, "D#": 3, "EB": 3,
    "E": 4,
    "F": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10,
    "B": 11,
}

PITCH_CLASS_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Interval offsets from Sa (in semitones)
SWARA_INTERVALS: Dict[str, Dict[str, int]] = {
    "sa": {"shuddha": 0},
    "re": {"komal": 1, "shuddha": 2},
    "ga": {"komal": 3, "shuddha": 4},
    "ma": {"shuddha": 5, "tivra": 6},
    "pa": {"shuddha": 7},
    "dha": {"komal": 8, "shuddha": 9},
    "ni": {"komal": 10, "shuddha": 11},
}

OCTAVE_OFFSETS: Dict[str, int] = {
    "mandra": -12,
    "madhya": 0,
    "taar": 12,
}


def normalize_tonic(tonic: Optional[str]) -> str:
    """Normalize key signatures like 'Cm', 'F#m', 'G Major', 'Eb Minor' to pitch name 'C', 'F#', 'G', 'Eb'."""
    if not tonic:
        return "C"
    clean = tonic.strip()
    for suffix in ["major", "minor", "maj", "min"]:
        if clean.lower().endswith(suffix):
            clean = clean[: -len(suffix)].strip()
            break
    if len(clean) >= 2 and clean.endswith(("m", "M")) and clean[:-1].upper() in TONIC_SEMITONES:
        clean = clean[:-1]
    upper = clean.upper()
    if upper in TONIC_SEMITONES:
        # Preserve canonical capitalization from PITCH_CLASS_NAMES if possible
        semitone = TONIC_SEMITONES[upper]
        return PITCH_CLASS_NAMES[semitone]
    return "C"


class SwaraMapper:
    """Maps transcribed swara notes to Western pitches and MIDI note numbers."""

    def __init__(self, rules_path=config.RULES_PATH):
        self.rules = self._load_rules(rules_path)

    def _load_rules(self, path) -> dict:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("Could not load %s, using defaults: %s", path, e)
            return {}

    def get_tonic_offset(self, tonic: str) -> int:
        """Get semitone offset for a given tonic pitch."""
        norm = normalize_tonic(tonic)
        return TONIC_SEMITONES.get(norm.upper(), 0)

    def map_note(
        self,
        token: NoteToken,
        tonic: str = "C",
        last_pitch: Optional[int] = None,
        last_note_name: Optional[str] = None,
    ) -> Tuple[Optional[int], Optional[str]]:
        """Compute MIDI pitch number and Western note name for a single NoteToken."""
        # Handle rest
        if token.swara == "rest":
            token.midi_pitch = None
            token.western_note = "Rest"
            return None, "Rest"

        # Handle sustain: continue previous pitch
        if token.swara == "sustain":
            token.midi_pitch = last_pitch
            token.western_note = last_note_name or "-"
            return last_pitch, token.western_note

        # Standard swara note
        swara = token.swara or "sa"
        modifier = token.modifier or "shuddha"
        octave = token.octave or "madhya"

        intervals = SWARA_INTERVALS.get(swara, {"shuddha": 0})
        interval = intervals.get(modifier, intervals.get("shuddha", 0))

        tonic_offset = self.get_tonic_offset(tonic)
        octave_offset = OCTAVE_OFFSETS.get(octave, 0)

        # Base Middle C (C4) is MIDI 60
        midi_pitch = 60 + tonic_offset + interval + octave_offset

        # Calculate Western pitch name (e.g. "C4", "Eb4")
        pitch_class = midi_pitch % 12
        octave_num = (midi_pitch // 12) - 1
        western_name = f"{PITCH_CLASS_NAMES[pitch_class]}{octave_num}"

        token.midi_pitch = midi_pitch
        token.western_note = western_name
        return midi_pitch, western_name

    def map_sheet(self, sheet: SheetTranscription, tonic: Optional[str] = None) -> SheetTranscription:
        """Map all notes across all lines in the sheet using the selected tonic."""
        chosen_tonic = tonic or sheet.tonic or "C"
        sheet.tonic = chosen_tonic

        last_pitch: Optional[int] = None
        last_note_name: Optional[str] = None

        for line in sheet.lines:
            for bar in line.bars:
                for note in bar.notes:
                    pitch, name = self.map_note(
                        note,
                        tonic=chosen_tonic,
                        last_pitch=last_pitch,
                        last_note_name=last_note_name,
                    )
                    if note.swara not in ["rest", "sustain"]:
                        last_pitch = pitch
                        last_note_name = name

        return sheet


def strip_octave_number(note_str: Optional[str]) -> str:
    """Strip trailing octave number from a Western note (e.g., 'C5' -> 'C', 'F#4' -> 'F#', 'Eb3' -> 'Eb')."""
    if not note_str or note_str in ["-", "—", "–", "Rest"]:
        return note_str or "-"
    # If the string ends with a digit, remove the trailing digit(s)
    clean = note_str.rstrip("0123456789")
    return clean if clean else note_str


def format_western_score(sheet: SheetTranscription, include_octave: bool = False) -> str:
    """Format full transcribed sheet as an aligned Western note sheet (English letters) with Sinhala swaras.
    Bar lines are clearly demarcated, grouped notes under slurs are enclosed in parentheses,
    and octave numbers (e.g. C5) are omitted by default (displaying clean pitch letters like C, D, Eb).
    """
    lines_output = []
    header_banner = "=" * 72
    lines_output.append(header_banner)
    lines_output.append(f"COMPOSITION: {sheet.title or 'Untitled Composition'}")
    lines_output.append(f"TONIC (Sa): {sheet.tonic} | TAAL: {sheet.taal or 'Keherwa'} | TEMPO: {sheet.tempo_bpm} BPM")
    if sheet.raga:
        lines_output.append(f"RAGA: {sheet.raga}")
    lines_output.append(header_banner)
    lines_output.append("")

    for line in sheet.lines:
        line_num = line.line_index + 1
        lyrics_str = f"  [{line.lyrics}]" if line.lyrics else ""
        lines_output.append(f"[Line {line_num}]{lyrics_str}")

        western_bars = []
        sinhala_bars = []

        for bar in line.bars:
            # Process Western notes with grouping for sub-beat durations
            w_tokens = []
            s_tokens = []
            grouped_w = []
            grouped_s = []

            for note in bar.notes:
                w_raw = "Rest" if note.swara == "rest" else (note.western_note or "-")
                w_val = w_raw if include_octave else strip_octave_number(w_raw)
                s_val = note.raw_symbol or note.swara or "-"

                if note.duration_beats < 0.95:
                    grouped_w.append(w_val)
                    grouped_s.append(s_val)
                else:
                    if grouped_w:
                        w_tokens.append(f"({' '.join(grouped_w)})")
                        s_tokens.append(f"({' '.join(grouped_s)})")
                        grouped_w = []
                        grouped_s = []
                    w_tokens.append(w_val)
                    s_tokens.append(s_val)

            if grouped_w:
                w_tokens.append(f"({' '.join(grouped_w)})")
                s_tokens.append(f"({' '.join(grouped_s)})")

            w_bar_str = "  ".join(w_tokens)
            s_bar_str = "  ".join(s_tokens)

            western_bars.append(f"|  {w_bar_str}  ")
            sinhala_bars.append(f"|  {s_bar_str}  ")

        # Conclude line with double bar line ||
        lines_output.append("Western (Letters) : " + "".join(western_bars) + "||")
        lines_output.append("Sinhala (Swaras)  : " + "".join(sinhala_bars) + "||")
        lines_output.append("")

    return "\n".join(lines_output)


def format_lead_sheet(sheet: SheetTranscription, include_octave: bool = False) -> str:
    """Format as a clean Western lead sheet with bar lines '|', double bar lines '||', and slurred notes grouped in '( )'."""
    out = []
    out.append(f"{sheet.title or 'Untitled Composition'}")
    out.append(f"Key: {sheet.tonic}  |  Meter: {sheet.taal or 'Keherwa (4/4)'}  |  Tempo: {sheet.tempo_bpm} BPM")
    out.append("=" * 64)
    out.append("")

    for line in sheet.lines:
        bar_strs = []
        for bar in line.bars:
            tokens_in_bar = []
            grouped_sub = []

            for note in bar.notes:
                w_raw = "Rest" if note.swara == "rest" else (note.western_note or "-")
                w_str = w_raw if include_octave else strip_octave_number(w_raw)

                if note.duration_beats < 0.95:
                    grouped_sub.append(w_str)
                else:
                    if grouped_sub:
                        tokens_in_bar.append(f"({' '.join(grouped_sub)})")
                        grouped_sub = []
                    tokens_in_bar.append(w_str)
            if grouped_sub:
                tokens_in_bar.append(f"({' '.join(grouped_sub)})")

            bar_strs.append(f"| {' '.join(tokens_in_bar)} ")

        full_line_str = "".join(bar_strs) + "||"
        out.append(full_line_str)
        if line.lyrics:
            out.append(f"  {line.lyrics}")
        out.append("")

    return "\n".join(out)


def format_abc_notation(sheet: SheetTranscription) -> str:
    """Export to standard ABC notation format with duration multipliers and octave registers."""
    out = []
    out.append("X:1")
    out.append(f"T:{sheet.title or 'Untitled Composition'}")
    out.append("M:4/4")
    out.append("L:1/4")
    out.append(f"Q:1/4={sheet.tempo_bpm}")
    out.append(f"K:{sheet.tonic}")

    def to_abc_token(note: NoteToken) -> str:
        pitch_str = note.western_note
        if not pitch_str or pitch_str == "Rest" or note.swara == "rest":
            base = "z"
        elif note.swara == "sustain" or pitch_str == "-":
            base = "-"
        else:
            letter = pitch_str[:-1]
            octave = int(pitch_str[-1]) if pitch_str[-1].isdigit() else 4
            base = letter.lower() if octave >= 5 else letter
            if octave <= 3:
                base += "," * (4 - octave)
            elif octave >= 6:
                base += "'" * (octave - 5)

        # Duration suffix in ABC notation
        dur = note.duration_beats
        if abs(dur - 0.5) < 0.05:
            return f"{base}/2"
        elif abs(dur - 0.25) < 0.05:
            return f"{base}/4"
        elif abs(dur - 1.5) < 0.05:
            return f"{base}3/2"
        elif abs(dur - 2.0) < 0.05:
            return f"{base}2"
        elif abs(dur - 3.0) < 0.05:
            return f"{base}3"
        elif abs(dur - 4.0) < 0.05:
            return f"{base}4"
        return base

    for line in sheet.lines:
        line_abc = []
        for bar in line.bars:
            bar_tokens = [to_abc_token(n) for n in bar.notes]
            line_abc.append(" ".join(bar_tokens))

        out.append("| " + " | ".join(line_abc) + " |")
        if line.lyrics:
            out.append(f"w: {line.lyrics}")

    return "\n".join(out)


def format_tabular_csv(sheet: SheetTranscription) -> str:
    """Export all transcribed tokens as structured CSV."""
    import csv
    import io
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Line_Index", "Bar_Index", "Note_Index", "Western_Note",
        "Sinhala_Symbol", "Swara", "Modifier", "Octave",
        "Duration_Beats", "MIDI_Pitch", "Confidence", "Lyrics"
    ])

    for line in sheet.lines:
        for bar in line.bars:
            for idx, note in enumerate(bar.notes):
                writer.writerow([
                    line.line_index + 1,
                    bar.bar_index + 1,
                    idx + 1,
                    note.western_note or "",
                    note.raw_symbol,
                    note.swara or "",
                    note.modifier or "",
                    note.octave or "",
                    note.duration_beats,
                    note.midi_pitch or "",
                    round(note.confidence, 3),
                    line.lyrics or "",
                ])

    return output.getvalue()
