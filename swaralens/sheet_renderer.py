"""Western Notation Sheet Image Renderer: Generates publication-quality graphic scores from transcribed sheets."""

import io
import logging
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

from swaralens.mapper import strip_octave_number
from swaralens.schema import SheetTranscription

logger = logging.getLogger(__name__)

# Preferred Font Paths
FONT_LATIN_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
FONT_LATIN_REG = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_SINHALA_BOLD = "/usr/share/fonts/noto/NotoSansSinhala-Bold.ttf"
FONT_SINHALA_REG = "/usr/share/fonts/noto/NotoSansSinhala-Regular.ttf"


def _load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    """Safely load a TrueType font or fallback to default."""
    try:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size)
    except Exception as e:
        logger.warning("Could not load font %s: %s", font_path, e)
    return ImageFont.load_default()


def render_western_sheet_image(
    sheet: SheetTranscription,
    output_path: Optional[Path] = None,
    width: int = 1400,
    include_octave: bool = False,
) -> Image.Image:
    """Render a clean, high-resolution Western notation lead sheet image.
    By default, octave numbers are omitted (rendering clean letter notes like C, D, Eb),
    measure bar lines '|' and terminal double bar lines '||' are clearly drawn,
    and sub-beat notes under slurs have visual connective grouping.
    """
    # Typography
    font_title = _load_font(FONT_LATIN_BOLD, 30)
    font_meta = _load_font(FONT_LATIN_REG, 15)
    font_meta_bold = _load_font(FONT_LATIN_BOLD, 15)
    font_western = _load_font(FONT_LATIN_BOLD, 22)
    font_sinhala = _load_font(FONT_SINHALA_REG, 16)
    font_lyrics = _load_font(FONT_SINHALA_BOLD, 17)
    font_label = _load_font(FONT_LATIN_REG, 12)

    # Color Palette: Clean, professional, editorial sheet music
    bg_color = (255, 255, 255)         # Pure white paper
    border_color = (226, 232, 240)     # Slate border
    text_primary = (15, 23, 42)        # Deep slate / near black
    text_secondary = (71, 85, 105)     # Medium slate
    western_color = (30, 58, 138)      # Professional dark navy for Western notes
    sinhala_color = (100, 116, 139)    # Muted slate for Sinhala swaras
    lyrics_color = (15, 23, 42)        # Crisp black for lyrics
    bar_border = (203, 213, 225)       # Bar boundary line
    bar_fill = (248, 250, 252)         # Off-white measure background
    bar_line_color = (100, 116, 139)   # Crisp measure bar line '|'
    slur_color = (59, 130, 246)        # Subtle blue connective slur arc

    # Calculate required image height dynamically
    margin_x = 60
    header_height = 200
    line_spacing = 130
    total_lines = max(len(sheet.lines), 1)
    img_height = header_height + (total_lines * line_spacing) + 100

    img = Image.new("RGB", (width, img_height), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Page Border
    draw.rectangle([20, 20, width - 20, img_height - 20], outline=border_color, width=1)

    # Header: Composition Title
    title_text = sheet.title or "Untitled Composition"
    draw.text((margin_x, 45), title_text, fill=text_primary, font=font_title)

    # Subtitle
    subtitle = "Transcribed from Sinhala Swara Notation (Bhatkhande System) to Western Letter Notes"
    draw.text((margin_x, 90), subtitle, fill=text_secondary, font=font_meta)

    # Metadata Badges
    tonic_str = f"Tonic: Sa = {sheet.tonic}"
    taal_str = f"Meter: {sheet.taal or 'Keherwa'} ({sheet.tempo_bpm} BPM)"
    raga_str = f"Raga: {sheet.raga or 'Standard Scale'}"
    draw.text((margin_x, 125), f"{tonic_str}   |   {taal_str}   |   {raga_str}", fill=text_secondary, font=font_meta_bold)

    # Header Divider Line
    draw.line([margin_x, 160, width - margin_x, 160], fill=border_color, width=2)

    # Render Lines
    y_cursor = 185
    usable_width = width - (2 * margin_x)

    for line in sheet.lines:
        line_num = line.line_index + 1
        num_bars = max(len(line.bars), 1)
        bar_width = usable_width / num_bars

        # Line Label & Lyrics
        lyrics_text = f"  —  {line.lyrics}" if line.lyrics else ""
        draw.text((margin_x, y_cursor), f"LINE {line_num}{lyrics_text}", fill=lyrics_color, font=font_lyrics)

        # Measures (Bars)
        bar_top = y_cursor + 28
        bar_height = 76

        for b_idx, bar in enumerate(line.bars):
            bx = margin_x + int(b_idx * bar_width)
            bw = int(bar_width) - 6  # Crisp measure spacing

            # Measure Box
            draw.rectangle([bx, bar_top, bx + bw, bar_top + bar_height], fill=bar_fill, outline=bar_border, width=1)

            # Left Bar Line '|'
            draw.line([bx, bar_top, bx, bar_top + bar_height], fill=bar_line_color, width=2)

            # Right Bar Line or Double Bar Line '||'
            if b_idx == len(line.bars) - 1:
                # Terminal double bar line: thin line + thick final bar line
                draw.line([bx + bw - 4, bar_top, bx + bw - 4, bar_top + bar_height], fill=bar_line_color, width=2)
                draw.line([bx + bw, bar_top, bx + bw, bar_top + bar_height], fill=(15, 23, 42), width=4)
            else:
                draw.line([bx + bw, bar_top, bx + bw, bar_top + bar_height], fill=bar_line_color, width=2)

            # Bar index tag
            draw.text((bx + 8, bar_top + 4), f"m.{bar.bar_index + 1}", fill=text_secondary, font=font_label)

            # Measure Notes
            num_notes = len(bar.notes)
            if num_notes > 0:
                note_slot_w = (bw - 20) / num_notes
                note_coords = []

                for n_idx, note in enumerate(bar.notes):
                    nx = bx + 12 + int(n_idx * note_slot_w)
                    w_raw = "Rest" if note.swara == "rest" else (note.western_note or "-")
                    w_note = w_raw if include_octave else strip_octave_number(w_raw)
                    s_swara = note.raw_symbol or note.swara or "-"

                    note_coords.append((nx, note))

                    # Draw Western Pitch (Bold, Top Tier)
                    draw.text((nx, bar_top + 22), w_note, fill=western_color, font=font_western)
                    # Draw Sinhala Swara (Subtle, Bottom Tier)
                    draw.text((nx, bar_top + 48), s_swara, fill=sinhala_color, font=font_sinhala)

                # Connective Slur / Sub-Beat Grouping Arc
                sub_group = []
                for n_idx, (nx, note) in enumerate(note_coords):
                    if note.duration_beats < 0.95:
                        sub_group.append((nx, note))
                    else:
                        if len(sub_group) > 1:
                            x_start = sub_group[0][0]
                            x_end = sub_group[-1][0] + 16
                            y_slur = bar_top + 45
                            draw.line([x_start, y_slur, x_end, y_slur], fill=slur_color, width=2)
                            draw.line([x_start, y_slur - 2, x_start, y_slur], fill=slur_color, width=2)
                            draw.line([x_end, y_slur - 2, x_end, y_slur], fill=slur_color, width=2)
                        sub_group = []
                if len(sub_group) > 1:
                    x_start = sub_group[0][0]
                    x_end = sub_group[-1][0] + 16
                    y_slur = bar_top + 45
                    draw.line([x_start, y_slur, x_end, y_slur], fill=slur_color, width=2)
                    draw.line([x_start, y_slur - 2, x_start, y_slur], fill=slur_color, width=2)
                    draw.line([x_end, y_slur - 2, x_end, y_slur], fill=slur_color, width=2)

        y_cursor += line_spacing

    # Footer
    footer_y = img_height - 50
    draw.line([margin_x, footer_y, width - margin_x, footer_y], fill=border_color, width=1)
    draw.text((margin_x, footer_y + 12), "Swara Lens  •  Heritage Notation Digitization & Western Score Export", fill=text_secondary, font=font_label)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(out), format="PNG")
        logger.info("Saved Western notation sheet image to: %s", out)

    return img


def sheet_image_to_bytes(img: Image.Image) -> bytes:
    """Convert PIL image to in-memory PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
