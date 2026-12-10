"""Tests for hybrid CV layout box refinement and strict LLM schema converters."""

from PIL import Image, ImageDraw
from swaralens.layout import crop_lines, refine_layout_boxes
from swaralens.schema import (
    HeaderInfo,
    LayoutResult,
    LineCropBox,
    LLMBar,
    LLMLayoutResult,
    LLMLineCropBox,
    LLMNotationLine,
    LLMNoteToken,
)


def _make_dark_sheet_with_two_lines() -> Image.Image:
    """Create a synthetic dark-background sheet image with two notation rows + taar dots + chords."""
    img = Image.new("RGB", (600, 400), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Line 1 core at y=100..130, x=60..480 (plus taar dot at y=92)
    draw.rectangle([60, 100, 480, 130], fill=(255, 255, 255))
    draw.ellipse([120, 90, 128, 96], fill=(255, 255, 255))
    # Yellow chord above Line 1
    draw.rectangle([100, 72, 140, 84], fill=(240, 220, 20))

    # Line 2 core at y=180..210, x=60..520
    draw.rectangle([60, 180, 520, 210], fill=(255, 255, 255))
    return img


def test_refine_layout_drops_empty_splits_overlap_and_expands_width():
    img = _make_dark_sheet_with_two_lines()

    # Raw noisy Gemini boxes:
    # - phantom empty box at y=300..340
    # - overlapping Line 1 and Line 2
    # - Line 2 truncated horizontally at xmax=500 (norm) instead of 867 (520/600)
    raw = LayoutResult(
        header=HeaderInfo(title="Synthetic"),
        lines=[
            LineCropBox(line_index=0, line_type="notation", bbox=[245, 100, 465, 800]),
            LineCropBox(line_index=1, line_type="notation", bbox=[430, 100, 540, 500]),
            LineCropBox(line_index=2, line_type="notation", bbox=[750, 100, 850, 600]),  # Empty space
        ],
    )

    refined = refine_layout_boxes(img, raw)
    notation_boxes = [b for b in refined.lines if b.line_type == "notation"]

    # Phantom box dropped -> exactly 2 notation lines remain
    assert len(notation_boxes) == 2

    b1, b2 = notation_boxes[0].bbox, notation_boxes[1].bbox
    # Non-overlapping vertically
    assert b1[2] < b2[0]
    # Taar dot at y=90/400 = 225 included inside b1
    assert b1[0] <= 228
    # Horizontal truncation on b2 expanded to cover x=520/600 = 867
    assert b2[3] >= 865


def test_refine_layout_splits_merged_tall_box():
    img = Image.new("RGB", (600, 500), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    # 3 lines of equal height (~30px each)
    draw.rectangle([50, 60, 500, 90], fill=(255, 255, 255))
    draw.rectangle([50, 140, 500, 170], fill=(255, 255, 255))
    draw.rectangle([50, 220, 450, 250], fill=(255, 255, 255))
    draw.rectangle([50, 300, 300, 330], fill=(255, 255, 255))

    # Boxes 3 and 4 accidentally merged into one tall box [420..680]
    raw = LayoutResult(
        header=HeaderInfo(title="Merged Test"),
        lines=[
            LineCropBox(line_index=0, line_type="notation", bbox=[115, 80, 185, 840]),
            LineCropBox(line_index=1, line_type="notation", bbox=[275, 80, 345, 840]),
            LineCropBox(line_index=2, line_type="notation", bbox=[430, 80, 670, 840]),
        ],
    )

    refined = refine_layout_boxes(img, raw)
    notation_boxes = [b for b in refined.lines if b.line_type == "notation"]
    assert len(notation_boxes) == 4


def test_clean_line_crop_suppresses_yellow_chords():
    img = _make_dark_sheet_with_two_lines()
    layout = LayoutResult(
        lines=[LineCropBox(line_index=0, line_type="notation", bbox=[170, 90, 340, 820])]
    )
    crops = crop_lines(img, layout)
    assert len(crops) == 1
    _, crop_img = crops[0]
    # Check that yellow chord pixel area (originally y=72..84 -> inside crop y=4..16) was masked to black
    px = crop_img.getpixel((50, 10))
    assert px[0] < 30 and px[1] < 30 and px[2] < 30


def test_strict_llm_schema_converters():
    llm_layout = LLMLayoutResult(
        header=HeaderInfo(title="Test", tonic="Cm", taal="4/4"),
        lines=[
            LLMLineCropBox(line_index=0, line_type="header", ymin=10, xmin=50, ymax=60, xmax=900),
            LLMLineCropBox(line_index=1, line_type="notation", ymin=100, xmin=50, ymax=160, xmax=900),
        ],
    )
    layout = llm_layout.to_layout_result()
    assert layout.lines[1].bbox == [100, 50, 160, 900]

    llm_line = LLMNotationLine(
        line_index=4,
        bars=[
            LLMBar(
                bar_index=1,
                notes=[
                    LLMNoteToken(
                        raw_symbol="+",
                        swara="rest",
                        modifier="shuddha",
                        octave="madhya",
                        duration_beats=1.0,
                        confidence=0.99,
                    ),
                    LLMNoteToken(
                        raw_symbol="ග̲",
                        swara="ga",
                        modifier="komal",
                        octave="madhya",
                        duration_beats=1.0,
                        confidence=0.98,
                    ),
                ],
            )
        ],
    )
    line = llm_line.to_notation_line(line_index=0)
    assert line.line_index == 0
    assert line.bars[0].bar_index == 0
    assert line.raw_text == "| + ග̲ |"
