"""Evaluation metrics for Swara Lens: Symbol Error Rate (SER), Bar Validity Rate, and Pitch Accuracy."""

from typing import List, Tuple
from rapidfuzz.distance import Levenshtein
from swaralens.schema import SheetTranscription


def extract_token_sequence(sheet: SheetTranscription) -> List[str]:
    """Extract flattened token sequence from sheet transcription."""
    tokens = []
    for line in sheet.lines:
        for bar in line.bars:
            for note in bar.notes:
                # Representation combines swara + modifier + octave
                symbol_rep = f"{note.swara}:{note.modifier}:{note.octave}"
                tokens.append(symbol_rep)
    return tokens


def calculate_symbol_error_rate(reference: SheetTranscription, hypothesis: SheetTranscription) -> float:
    """Calculate Symbol Error Rate (SER) between ground truth and hypothesis using Levenshtein distance."""
    ref_tokens = extract_token_sequence(reference)
    hyp_tokens = extract_token_sequence(hypothesis)

    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0

    edit_dist = Levenshtein.distance(ref_tokens, hyp_tokens)
    return round(float(edit_dist) / max(len(ref_tokens), 1), 4)


def calculate_bar_validity_rate(sheet: SheetTranscription) -> Tuple[float, int, int]:
    """Calculate the ratio of valid bars over total bars in a transcribed sheet."""
    total_bars = 0
    valid_bars = 0

    for line in sheet.lines:
        for bar in line.bars:
            total_bars += 1
            if bar.is_valid:
                valid_bars += 1

    rate = (valid_bars / total_bars) if total_bars > 0 else 1.0
    return round(rate, 4), valid_bars, total_bars


def calculate_note_accuracy(reference: SheetTranscription, hypothesis: SheetTranscription) -> float:
    """Calculate end-to-end Western note name accuracy."""
    ref_notes = [
        note.western_note or ""
        for line in reference.lines
        for bar in line.bars
        for note in bar.notes
    ]
    hyp_notes = [
        note.western_note or ""
        for line in hypothesis.lines
        for bar in line.bars
        for note in bar.notes
    ]

    if not ref_notes:
        return 1.0 if not hyp_notes else 0.0

    matches = sum(1 for r, h in zip(ref_notes, hyp_notes) if r and r == h)
    return round(matches / max(len(ref_notes), len(hyp_notes)), 4)
