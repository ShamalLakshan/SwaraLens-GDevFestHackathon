"""Pydantic schemas for Swara Lens: layout detection, line transcription, validation, and rendering."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class HeaderInfo(BaseModel):
    """Header metadata extracted from sheet music (Raga, Taal, Tempo, Composer)."""
    title: Optional[str] = Field(default=None, description="Title of the composition or song")
    raga: Optional[str] = Field(default=None, description="Identified Raga (e.g., Yaman, Bilawal, Bhupali, Sarala)")
    taal: Optional[str] = Field(default="Keherwa", description="Identified Taal (e.g., Keherwa, Teentaal, Dadra, Roopak)")
    tempo_bpm: Optional[int] = Field(default=80, description="Estimated tempo in Beats Per Minute")
    tonic: Optional[str] = Field(default="C", description="Root tonic pitch Sa (e.g. C, D, Eb)")
    composer: Optional[str] = Field(default=None, description="Composer or lyricist if noted")


class LineCropBox(BaseModel):
    """Bounding box for a detected line on the sheet in normalized [ymin, xmin, ymax, xmax] (0-1000)."""
    line_index: int = Field(description="Sequential index of the line (0-based)")
    line_type: Literal["header", "notation", "lyrics"] = Field(description="Classification of the line")
    bbox: List[int] = Field(description="Normalized coordinates [ymin, xmin, ymax, xmax] scaled 0 to 1000")


class LayoutResult(BaseModel):
    """Pass 1 Layout detection result: header information and line crops."""
    header: HeaderInfo = Field(default_factory=HeaderInfo)
    lines: List[LineCropBox] = Field(default_factory=list)


SwaraType = Literal["sa", "re", "ga", "ma", "pa", "dha", "ni", "sustain", "rest"]
SwaraModifier = Literal["shuddha", "komal", "tivra"]
OctaveType = Literal["mandra", "madhya", "taar"]


class NoteToken(BaseModel):
    """Individual musical swara or symbol token."""
    raw_symbol: str = Field(description="Raw symbol extracted from notation (e.g. 'ස', 'රි', '-', 's')")
    swara: Optional[SwaraType] = Field(default="sa", description="Normalized swara note name or sustain/rest")
    modifier: SwaraModifier = Field(default="shuddha", description="Modifier: shuddha, komal (flat), or tivra (sharp)")
    octave: OctaveType = Field(default="madhya", description="Octave register: mandra (-1), madhya (0), taar (+1)")
    duration_beats: float = Field(default=1.0, description="Duration in beats / matras (e.g., 1.0, 0.5, 2.0)")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Model confidence score (0.0 to 1.0)")
    western_note: Optional[str] = Field(default=None, description="Mapped Western pitch name (e.g. 'C4', 'D#4')")
    midi_pitch: Optional[int] = Field(default=None, description="Standard MIDI pitch number (0-127)")


class Bar(BaseModel):
    """A measure / vibhag containing notes."""
    bar_index: int = Field(description="0-based index of bar within the line")
    notes: List[NoteToken] = Field(default_factory=list, description="Sequence of note tokens in the bar")
    total_beats: float = Field(default=0.0, description="Sum of beat durations in this bar")
    is_valid: bool = Field(default=True, description="Whether the bar passes deterministic validation")
    validation_errors: List[str] = Field(default_factory=list, description="List of validation errors if invalid")


class NotationLine(BaseModel):
    """A single transcribed notation line consisting of multiple bars."""
    line_index: int = Field(description="0-based line index")
    bars: List[Bar] = Field(default_factory=list, description="List of musical bars in this line")
    lyrics: Optional[str] = Field(default=None, description="Accompanying lyrics for this line if present")
    raw_text: Optional[str] = Field(default=None, description="Raw transcription text representation")


class SheetTranscription(BaseModel):
    """Full structured transcription of a swara notation sheet."""
    title: Optional[str] = Field(default="Untitled Composition")
    raga: Optional[str] = Field(default=None)
    taal: Optional[str] = Field(default="Keherwa")
    tempo_bpm: int = Field(default=80)
    tonic: str = Field(default="C")
    lines: List[NotationLine] = Field(default_factory=list)
    explanation_en: Optional[str] = Field(default=None, description="English musicological explanation")
    explanation_si: Optional[str] = Field(default=None, description="Sinhala musicological explanation (for Track 3)")
    metadata: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strict LLM Output Schemas (all core fields required, no open-ended raw_text)
# ---------------------------------------------------------------------------


class LLMLineCropBox(BaseModel):
    """Strict bounding box schema for Gemini layout detection (0-1000 normalized)."""
    line_index: int = Field(description="Sequential 0-based line index")
    line_type: Literal["header", "notation", "lyrics"] = Field(description="Classification of the line")
    ymin: int = Field(description="Top edge (0-1000)")
    xmin: int = Field(description="Left edge (0-1000)")
    ymax: int = Field(description="Bottom edge (0-1000)")
    xmax: int = Field(description="Right edge (0-1000)")


class LLMLayoutResult(BaseModel):
    """Strict layout detection response from Gemini."""
    header: HeaderInfo
    lines: List[LLMLineCropBox]

    def to_layout_result(self) -> LayoutResult:
        """Convert strict LLM layout output to domain LayoutResult."""
        converted_lines = [
            LineCropBox(
                line_index=idx,
                line_type=item.line_type,
                bbox=[item.ymin, item.xmin, item.ymax, item.xmax],
            )
            for idx, item in enumerate(self.lines)
        ]
        return LayoutResult(header=self.header, lines=converted_lines)


class LLMNoteToken(BaseModel):
    """Strict note token schema for Gemini transcription (all core fields required)."""
    raw_symbol: str = Field(description="Exact symbol seen (e.g. 'ස', 'රි', 'ග̲', 'ම්', '-', '+')")
    swara: SwaraType = Field(description="Normalized swara note name or sustain/rest")
    modifier: SwaraModifier = Field(description="Modifier: shuddha, komal, or tivra")
    octave: OctaveType = Field(description="Octave register: mandra, madhya, or taar")
    duration_beats: float = Field(description="Duration in beats (1.0 normal, 0.5 in 2-note slur, etc.)")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0.0-1.0")

    def to_note_token(self) -> NoteToken:
        return NoteToken(
            raw_symbol=self.raw_symbol,
            swara=self.swara,
            modifier=self.modifier,
            octave=self.octave,
            duration_beats=self.duration_beats,
            confidence=self.confidence,
        )


class LLMBar(BaseModel):
    """Strict bar schema for Gemini transcription and repair."""
    bar_index: int = Field(description="0-based bar index within the line")
    notes: List[LLMNoteToken] = Field(description="Ordered sequence of note tokens in this bar")

    def to_bar(self, index_override: Optional[int] = None) -> Bar:
        notes = [n.to_note_token() for n in self.notes]
        return Bar(
            bar_index=self.bar_index if index_override is None else index_override,
            notes=notes,
            total_beats=round(sum(n.duration_beats for n in notes), 3),
        )


class LLMNotationLine(BaseModel):
    """Strict line transcription schema without free-form raw_text field."""
    line_index: int = Field(description="0-based line index")
    lyrics: Optional[str] = Field(default=None, description="Accompanying lyrics if present")
    bars: List[LLMBar] = Field(description="List of musical bars in this line")

    def to_notation_line(self, line_index: Optional[int] = None) -> NotationLine:
        """Convert strict LLM output into domain NotationLine with deterministic raw_text."""
        bars = [
            b.to_bar(index_override=idx)
            for idx, b in enumerate(self.bars)
            if b.notes
        ]
        raw_parts = []
        for bar in bars:
            raw_parts.append(" ".join(n.raw_symbol for n in bar.notes))
        raw_text = ("| " + " | ".join(raw_parts) + " |") if raw_parts else ""
        return NotationLine(
            line_index=self.line_index if line_index is None else line_index,
            bars=bars,
            lyrics=self.lyrics,
            raw_text=raw_text,
        )


class LLMExplanation(BaseModel):
    """Bilingual musicological commentary schema."""
    explanation_en: str = Field(description="English musicological analysis")
    explanation_si: str = Field(description="Authentic Sinhala musicological analysis")


class LLMSheetTranscription(BaseModel):
    """Strict whole-sheet transcription schema for Config A baseline."""
    title: Optional[str] = Field(default="Untitled Composition")
    raga: Optional[str] = Field(default=None)
    taal: Optional[str] = Field(default="Keherwa")
    tempo_bpm: Optional[int] = Field(default=80)
    lines: List[LLMNotationLine]

    def to_sheet_transcription(self, tonic: str = "C") -> SheetTranscription:
        return SheetTranscription(
            title=self.title or "Untitled Composition",
            raga=self.raga,
            taal=self.taal or "Keherwa",
            tempo_bpm=self.tempo_bpm or 80,
            tonic=tonic,
            lines=[line.to_notation_line(line_index=idx) for idx, line in enumerate(self.lines)],
        )
