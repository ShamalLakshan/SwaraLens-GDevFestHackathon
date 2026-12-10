"""Pass 2: Line-level transcription for Swara Lens (Gemini Flash)."""

import logging
from collections import Counter
from typing import List
from PIL import Image

import config
from swaralens.gemini import GeminiService
from swaralens.prompts import LINE_TRANSCRIPTION_PROMPT
from swaralens.schema import Bar, LLMNotationLine, NotationLine, NoteToken

logger = logging.getLogger(__name__)


def transcribe_line(
    line_image: Image.Image,
    line_index: int,
    gemini_service: GeminiService,
    model: str = config.GEMINI_FLASH_MODEL,
    use_cache: bool = True,
    enable_voting: bool = False,
    vote_count: int = config.VOTING_SAMPLE_COUNT,
) -> NotationLine:
    """Transcribe a cropped line of swara notation using Gemini Flash, with optional voting."""
    if not enable_voting or vote_count <= 1:
        return _transcribe_single(
            line_image=line_image,
            line_index=line_index,
            gemini_service=gemini_service,
            model=model,
            use_cache=use_cache,
        )

    samples: List[NotationLine] = []
    for i in range(vote_count):
        sample = _transcribe_single(
            line_image=line_image,
            line_index=line_index,
            gemini_service=gemini_service,
            model=model,
            use_cache=False if i > 0 else use_cache,
        )
        samples.append(sample)

    return _vote_on_lines(samples, line_index)


def _transcribe_single(
    line_image: Image.Image,
    line_index: int,
    gemini_service: GeminiService,
    model: str,
    use_cache: bool,
) -> NotationLine:
    """Single-shot strict line transcription."""
    try:
        llm_line = gemini_service.generate_structured(
            model=model,
            prompt=LINE_TRANSCRIPTION_PROMPT,
            response_schema=LLMNotationLine,
            image=line_image,
            use_cache=use_cache,
            thinking_budget=0,
            max_output_tokens=4096,
        )
        return llm_line.to_notation_line(line_index=line_index)
    except Exception as e:
        logger.error("Failed to transcribe line %d with model %s: %s", line_index, model, e)
        return NotationLine(
            line_index=line_index,
            bars=[],
            raw_text="[Transcription failed]",
        )


def _vote_on_lines(samples: List[NotationLine], line_index: int) -> NotationLine:
    """Perform consensus voting across multiple transcription samples."""
    non_empty = [s for s in samples if s.bars]
    if not non_empty:
        return NotationLine(line_index=line_index, bars=[])

    base = non_empty[0]
    total_samples = len(non_empty)
    min_bars = min(len(s.bars) for s in non_empty)
    voted_bars: List[Bar] = []

    for b_idx in range(min_bars):
        min_notes = min(len(s.bars[b_idx].notes) for s in non_empty)
        voted_notes: List[NoteToken] = []

        for n_idx in range(min_notes):
            tokens = [s.bars[b_idx].notes[n_idx] for s in non_empty]
            swara_votes = Counter((t.swara, t.modifier, t.octave) for t in tokens)
            best_key, count = swara_votes.most_common(1)[0]

            agreement_ratio = count / total_samples
            chosen_token = next(
                t for t in tokens if (t.swara, t.modifier, t.octave) == best_key
            ).model_copy(deep=True)
            chosen_token.confidence = round(agreement_ratio * chosen_token.confidence, 3)
            voted_notes.append(chosen_token)

        voted_bar = Bar(
            bar_index=b_idx,
            notes=voted_notes,
            total_beats=round(sum(n.duration_beats for n in voted_notes), 3),
        )
        voted_bars.append(voted_bar)

    raw_text = "| " + " | ".join(" ".join(n.raw_symbol for n in b.notes) for b in voted_bars) + " |"
    return NotationLine(
        line_index=line_index,
        bars=voted_bars,
        lyrics=base.lyrics,
        raw_text=raw_text,
    )
