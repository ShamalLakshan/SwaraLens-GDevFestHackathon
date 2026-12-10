"""Pass 1: Layout detection & hybrid CV bounding-box refinement for Swara Lens."""

import logging
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, gaussian_filter1d

import config
from swaralens.gemini import GeminiService
from swaralens.prompts import LAYOUT_PROMPT
from swaralens.schema import HeaderInfo, LayoutResult, LineCropBox, LLMLayoutResult

logger = logging.getLogger(__name__)


def add_coordinate_grid(image: Image.Image) -> Image.Image:
    """Overlay a lightweight 0-1000 coordinate ruler grid onto a copy of the image for Pass 1 layout."""
    im = image.convert("RGBA")
    w, h = im.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    gray = np.array(image.convert("L"))
    is_dark = float(np.median(gray)) < 128

    base_rgb = (0, 225, 255) if is_dark else (210, 0, 130)
    txt_col = (0, 240, 255, 230) if is_dark else (195, 0, 115, 230)
    bg_pill = (0, 0, 0, 175) if is_dark else (255, 255, 255, 195)

    font_size = max(11, min(18, h // 95))
    font = None
    for fpath in ["/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"]:
        try:
            font = ImageFont.truetype(fpath, font_size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    pill_w = max(36, font_size * 3)
    pill_h = font_size + 4

    # Horizontal guide lines every 50 normalized units
    for y_norm in range(50, 1000, 50):
        y = int(y_norm * h / 1000.0)
        alpha = 135 if y_norm % 100 == 0 else 70
        draw.line([(0, y), (w, y)], fill=(*base_rgb, alpha), width=1)
        lbl = str(y_norm)
        y_top = max(0, y - pill_h // 2)
        y_bot = min(h, y_top + pill_h)
        draw.rectangle([2, y_top, 2 + pill_w, y_bot], fill=bg_pill)
        draw.text((4, y_top + 1), lbl, fill=txt_col, font=font)
        draw.rectangle([w - pill_w - 2, y_top, w - 2, y_bot], fill=bg_pill)
        draw.text((w - pill_w, y_top + 1), lbl, fill=txt_col, font=font)

    # Vertical guide lines every 100 normalized units
    for x_norm in range(100, 1000, 100):
        x = int(x_norm * w / 1000.0)
        draw.line([(x, 0), (x, h)], fill=(*base_rgb, 60), width=1)
        draw.rectangle([max(0, x - 16), 2, min(w, x + 20), 2 + pill_h], fill=bg_pill)
        draw.text((max(0, x - 14), 3), str(x_norm), fill=txt_col, font=font)

    return Image.alpha_composite(im, overlay).convert("RGB")


def compute_notation_ink_mask(image: Image.Image) -> np.ndarray:
    """Compute a binary foreground mask emphasizing primary swara ink and suppressing faint watermarks/chords."""
    arr = np.array(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    sigma = max(10.0, min(w, h) * 0.025)
    local_bg = gaussian_filter(gray, sigma=sigma)
    diff = np.abs(gray - local_bg)

    pos = diff[diff > 12.0]
    thresh = max(22.0, float(np.percentile(pos, 55)) if len(pos) > 100 else 30.0)
    mask = diff > thresh

    # On dark-background sheets with neutral white notation & yellow/colored chords,
    # suppress strongly saturated colored chord pixels so they don't pull line bounds upward.
    is_dark = float(np.median(gray)) < 110.0
    if is_dark:
        max_c = np.max(arr, axis=2)
        min_c = np.min(arr, axis=2)
        sat = (max_c - min_c) / np.maximum(max_c, 1.0)
        has_neutral_white = float(np.mean((arr[:, :, 2] > 150) & (sat < 0.35))) > 0.002
        if has_neutral_white:
            colored_chord = (sat > 0.40) & (arr[:, :, 2] < 130.0)
            mask = mask & (~colored_chord)

    return mask


def _to_px_box(bbox: List[int], w: int, h: int) -> List[int]:
    """Convert normalized [ymin, xmin, ymax, xmax] to clamped pixel coordinates [y1, x1, y2, x2]."""
    ymin, xmin, ymax, xmax = bbox
    y1 = int(max(0, min(h - 1, round((ymin / 1000.0) * h))))
    x1 = int(max(0, min(w - 1, round((xmin / 1000.0) * w))))
    y2 = int(max(0, min(h, round((ymax / 1000.0) * h))))
    x2 = int(max(0, min(w, round((xmax / 1000.0) * w))))
    return [y1, x1, y2, x2]


def _to_norm_box(px_box: List[int], w: int, h: int) -> List[int]:
    """Convert pixel [y1, x1, y2, x2] back to clamped normalized [0..1000] coordinates."""
    y1, x1, y2, x2 = px_box
    return [
        int(max(0, min(1000, round((y1 / float(h)) * 1000.0)))),
        int(max(0, min(1000, round((x1 / float(w)) * 1000.0)))),
        int(max(0, min(1000, round((y2 / float(h)) * 1000.0)))),
        int(max(0, min(1000, round((x2 / float(w)) * 1000.0)))),
    ]


def _box_center_y(mask: np.ndarray, px_box: List[int]) -> int:
    """Return ink-weighted vertical centroid inside the pixel box [y1, x1, y2, x2]."""
    y1, x1, y2, x2 = px_box
    if y2 <= y1 or x2 <= x1:
        return y1
    row_weights = mask[y1:y2, x1:x2].sum(axis=1).astype(np.float64)
    total = float(row_weights.sum())
    if total <= 0:
        return (y1 + y2) // 2
    ys = np.arange(y1, y2, dtype=np.float64)
    return int(round(float(np.sum(ys * row_weights) / total)))


def _find_valley_between(row_energy: np.ndarray, y_top: int, y_bot: int) -> int:
    """Find the lowest ink-energy row cleanly separating two vertical peaks."""
    if y_bot <= y_top + 2:
        return (y_top + y_bot) // 2
    span = y_bot - y_top
    lo = y_top + max(1, int(0.20 * span))
    hi = y_bot - max(1, int(0.20 * span))
    if hi <= lo:
        return (y_top + y_bot) // 2
    seg = row_energy[lo:hi]
    min_val = float(np.min(seg))
    # Pick the midpoint of flat zero-valley runs rather than hugging one edge
    min_indices = np.where(seg <= min_val + 1e-3)[0]
    if len(min_indices) > 0:
        mid_idx = int(min_indices[len(min_indices) // 2])
        return lo + mid_idx
    return lo + int(np.argmin(seg))


def _split_tall_merged_boxes(
    boxes: List[List[int]],
    mask: np.ndarray,
    row_energy: np.ndarray,
    w: int,
    h: int,
) -> List[List[int]]:
    """Split boxes that accidentally merged two distinct horizontal notation lines."""
    if len(boxes) < 3:
        return boxes

    heights = [b[2] - b[0] for b in boxes if b[2] > b[0]]
    if not heights:
        return boxes
    median_h = float(np.median(heights))
    min_sep = max(8, int(0.65 * median_h))

    split_boxes: List[List[int]] = []
    for y1, x1, y2, x2 in boxes:
        bh = y2 - y1
        if bh <= 1.60 * median_h:
            split_boxes.append([y1, x1, y2, x2])
            continue

        # Recompute energy restricted to box x-range
        local_energy = gaussian_filter1d(mask[y1:y2, x1:x2].sum(axis=1).astype(np.float32), sigma=1.5)
        if len(local_energy) < min_sep * 2:
            split_boxes.append([y1, x1, y2, x2])
            continue

        # Find top 2 well-separated peaks
        p1 = int(np.argmax(local_energy))
        p1_val = float(local_energy[p1])
        masked = local_energy.copy()
        masked[max(0, p1 - min_sep):min(len(masked), p1 + min_sep)] = 0.0
        p2 = int(np.argmax(masked))
        p2_val = float(masked[p2])

        if p2_val > 0.18 * p1_val and abs(p2 - p1) >= min_sep:
            lo_p, hi_p = min(p1, p2), max(p1, p2)
            valley_rel = lo_p + int(np.argmin(local_energy[lo_p:hi_p + 1]))
            valley_val = float(local_energy[valley_rel])
            if valley_val < 0.25 * min(p1_val, p2_val):
                split_y = y1 + valley_rel
                logger.info("Split merged notation box [%d..%d] at y=%d", y1, y2, split_y)
                split_boxes.append([y1, x1, split_y, x2])
                split_boxes.append([split_y + 1, x1, y2, x2])
                continue

        split_boxes.append([y1, x1, y2, x2])

    return split_boxes


def _expand_horizontal_bounds(
    y1: int,
    x1: int,
    y2: int,
    x2: int,
    mask: np.ndarray,
    w: int,
) -> Tuple[int, int]:
    """Expand/tighten horizontal bounds along the line's vertical ink core so trailing bars are never truncated."""
    bh = max(1, y2 - y1)
    # Use inner 75% core vertically so chords slightly above/below don't pull horizontally
    cy1 = y1 + int(0.12 * bh)
    cy2 = y2 - int(0.12 * bh)
    if cy2 <= cy1:
        cy1, cy2 = y1, y2

    col_active = mask[cy1:cy2, :].sum(axis=0) > 0
    if not np.any(col_active):
        return x1, x2

    # Allow bridging inter-note / inter-bar gaps up to ~6% of page width
    gap_tol = max(30, int(0.06 * w))

    # First locate active pixels inside original [x1, x2]; if empty, keep original
    inside = np.where(col_active[x1:x2])[0]
    if len(inside) == 0:
        return x1, x2

    cur_left = x1 + int(inside[0])
    cur_right = x1 + int(inside[-1])

    # Scan left from cur_left
    x = cur_left - 1
    blank_run = 0
    while x >= 0 and blank_run <= gap_tol:
        if col_active[x]:
            cur_left = x
            blank_run = 0
        else:
            blank_run += 1
        x -= 1

    # Scan right from cur_right
    x = cur_right + 1
    blank_run = 0
    while x < w and blank_run <= gap_tol:
        if col_active[x]:
            cur_right = x
            blank_run = 0
        else:
            blank_run += 1
        x += 1

    pad_x = max(8, int(0.010 * w))
    new_x1 = max(0, cur_left - pad_x)
    new_x2 = min(w, cur_right + 1 + pad_x)
    return new_x1, new_x2


def _snap_vertical_bounds_for_dots_and_slurs(
    y1: int,
    x1: int,
    y2: int,
    x2: int,
    mask: np.ndarray,
    prev_limit: int,
    next_limit: int,
    h: int,
) -> Tuple[int, int]:
    """Expand vertical bounds slightly to capture attached taar/mandra dots and slurs without overlapping neighbors."""
    strip = mask[:, x1:x2]
    row_counts = strip[y1:y2, :].sum(axis=1)
    if len(row_counts) == 0 or int(np.max(row_counts)) == 0:
        return y1, y2

    peak_val = float(np.max(row_counts))
    core_rows = np.where(row_counts >= max(2.0, 0.15 * peak_val))[0]
    if len(core_rows) == 0:
        return y1, y2

    core_top = y1 + int(core_rows[0])
    core_bot = y1 + int(core_rows[-1]) + 1
    core_h = max(12, core_bot - core_top)

    # Max distance a taar/mandra dot or slur arc sits from the main character body
    max_dot_gap = max(5, int(0.16 * core_h))
    max_expand = max(8, int(0.38 * core_h))

    # Scan upward from core_top for taar dots / tivra ticks
    cur_top = core_top
    blank = 0
    y = core_top - 1
    min_allowed = max(prev_limit, core_top - max_expand)
    while y >= min_allowed and blank <= max_dot_gap:
        if strip[y, :].any():
            cur_top = y
            blank = 0
        else:
            blank += 1
        y -= 1

    # Scan downward from core_bot for mandra dots / komal underlines / curved slurs
    cur_bot = core_bot
    blank = 0
    y = core_bot
    max_allowed = min(next_limit, core_bot + max_expand)
    while y < max_allowed and blank <= max_dot_gap:
        if strip[y, :].any():
            cur_bot = y + 1
            blank = 0
        else:
            blank += 1
        y += 1

    pad_y = max(2, int(0.0025 * h))
    final_y1 = max(prev_limit, cur_top - pad_y)
    final_y2 = min(next_limit, cur_bot + pad_y)

    # Guarantee valid positive height
    if final_y2 <= final_y1:
        return max(prev_limit, y1), min(next_limit, max(y1 + 1, y2))
    return final_y1, final_y2


def refine_layout_boxes(image: Image.Image, layout: LayoutResult) -> LayoutResult:
    """Deterministically refine Gemini layout boxes using local ink projection to fix overlaps,
    truncated widths, empty boxes, and clipped taar/mandra dots or slurs.
    """
    if not layout.lines:
        return layout

    w, h = image.size
    if w < 10 or h < 10:
        return layout

    mask = compute_notation_ink_mask(image)
    row_energy = gaussian_filter1d(mask.sum(axis=1).astype(np.float32), sigma=1.5)

    other_lines: List[LineCropBox] = []
    raw_notation_px: List[List[int]] = []

    for line in layout.lines:
        if len(line.bbox) != 4:
            continue
        px = _to_px_box(line.bbox, w, h)
        if px[2] <= px[0] or px[3] <= px[1]:
            continue
        if line.line_type != "notation":
            other_lines.append(
                LineCropBox(
                    line_index=line.line_index,
                    line_type=line.line_type,
                    bbox=_to_norm_box(px, w, h),
                )
            )
            continue

        y1, x1, y2, x2 = px
        ink_count = int(mask[y1:y2, x1:x2].sum())
        if ink_count < 15:
            logger.info("Dropping empty phantom notation box %s (ink=%d)", line.bbox, ink_count)
            continue
        raw_notation_px.append(px)

    if not raw_notation_px:
        all_lines = sorted(other_lines, key=lambda b: (b.bbox[0], b.bbox[1]))
        for idx, item in enumerate(all_lines):
            item.line_index = idx
        return LayoutResult(header=layout.header, lines=all_lines)

    # Sort notation boxes top-to-bottom by vertical ink centroid
    raw_notation_px.sort(key=lambda b: (_box_center_y(mask, b), b[1]))

    # Split accidentally merged tall boxes
    notation_px = _split_tall_merged_boxes(raw_notation_px, mask, row_energy, w, h)

    # Deduplicate near-identical overlapping boxes (same line centroid)
    heights = [b[2] - b[0] for b in notation_px if b[2] > b[0]]
    median_h = float(np.median(heights)) if heights else 30.0
    deduped: List[List[int]] = []
    for box in notation_px:
        if deduped:
            prev = deduped[-1]
            c_prev = _box_center_y(mask, prev)
            c_curr = _box_center_y(mask, box)
            if abs(c_curr - c_prev) < max(6, 0.35 * median_h):
                # Merge horizontally if duplicate detection of same line
                prev[0] = min(prev[0], box[0])
                prev[1] = min(prev[1], box[1])
                prev[2] = max(prev[2], box[2])
                prev[3] = max(prev[3], box[3])
                continue
        deduped.append(box)
    notation_px = deduped

    # Resolve vertical overlaps between consecutive notation boxes at the lowest ink valley
    for i in range(len(notation_px) - 1):
        b1 = notation_px[i]
        b2 = notation_px[i + 1]
        if b1[2] > b2[0]:
            c1 = _box_center_y(mask, b1)
            c2 = _box_center_y(mask, b2)
            valley = _find_valley_between(row_energy, min(c1, c2), max(c1, c2))
            b1[2] = max(b1[0] + 4, valley)
            b2[0] = min(b2[2] - 4, valley + 1)

    # Snap vertical bounds for attached dots/slurs & expand horizontal bounds to catch trailing bars
    header_px_boxes = [_to_px_box(hb.bbox, w, h) for hb in other_lines if hb.line_type == "header"]
    refined_notation: List[LineCropBox] = []
    prev_bot_px = 0
    for i, (y1, x1, y2, x2) in enumerate(notation_px):
        # First expand horizontal bounds using current vertical band
        nx1, nx2 = _expand_horizontal_bounds(y1, x1, y2, x2, mask, w)
        c_cur = _box_center_y(mask, [y1, x1, y2, x2])
        prev_limit = prev_bot_px
        # Avoid creeping upward into standalone section headers sitting above this line
        for hy1, hx1, hy2, hx2 in header_px_boxes:
            if hy2 < c_cur - max(6, int(0.35 * median_h)) and not (hx2 < nx1 or hx1 > nx2):
                prev_limit = max(prev_limit, hy2 + 1)
        # Look ahead for next_limit
        if i + 1 < len(notation_px):
            c_nxt = _box_center_y(mask, notation_px[i + 1])
            next_limit = min(notation_px[i + 1][0], _find_valley_between(row_energy, c_cur, c_nxt))
            next_limit = max(y1 + 6, next_limit)
        else:
            next_limit = h

        cur_y1 = max(prev_limit, y1)
        cur_y2 = min(next_limit, max(cur_y1 + 4, y2))
        ny1, ny2 = _snap_vertical_bounds_for_dots_and_slurs(cur_y1, nx1, cur_y2, nx2, mask, prev_limit, next_limit, h)
        # Re-check horizontal bounds after vertical snap in case the core shifted slightly
        nx1, nx2 = _expand_horizontal_bounds(ny1, nx1, ny2, nx2, mask, w)
        prev_bot_px = ny2 + 1

        refined_notation.append(
            LineCropBox(
                line_index=0,
                line_type="notation",
                bbox=_to_norm_box([ny1, nx1, ny2, nx2], w, h),
            )
        )

    # Combine all boxes in top-to-bottom reading order
    all_lines = sorted(other_lines + refined_notation, key=lambda b: (b.bbox[0], b.bbox[1]))
    for idx, item in enumerate(all_lines):
        item.line_index = idx

    return LayoutResult(header=layout.header, lines=all_lines)


def detect_layout(
    image: Image.Image,
    gemini_service: GeminiService,
    model: str = config.GEMINI_PRO_MODEL,
    use_cache: bool = True,
) -> LayoutResult:
    """Analyze the sheet image using Gemini with a coordinate grid overlay, then refine bounding boxes via CV."""
    try:
        gridded_image = add_coordinate_grid(image)
        llm_result = gemini_service.generate_structured(
            model=model,
            prompt=LAYOUT_PROMPT,
            response_schema=LLMLayoutResult,
            image=gridded_image,
            use_cache=use_cache,
            thinking_budget=1024,
            max_output_tokens=8192,
        )
        raw_layout = llm_result.to_layout_result()
        return refine_layout_boxes(image, raw_layout)
    except Exception as e:
        logger.error("Layout detection failed with model %s: %s. Falling back to heuristic layout.", model, e)
        return create_heuristic_layout(image)


def create_heuristic_layout(image: Image.Image) -> LayoutResult:
    """Heuristic fallback layout when offline or API call fails."""
    lines = [
        LineCropBox(line_index=0, line_type="header", bbox=[20, 50, 150, 950]),
        LineCropBox(line_index=1, line_type="notation", bbox=[180, 50, 360, 950]),
        LineCropBox(line_index=2, line_type="notation", bbox=[380, 50, 560, 950]),
        LineCropBox(line_index=3, line_type="notation", bbox=[580, 50, 760, 950]),
        LineCropBox(line_index=4, line_type="notation", bbox=[780, 50, 960, 950]),
    ]
    return LayoutResult(
        header=HeaderInfo(
            title="Sample Swara Sheet",
            raga="Bilawal",
            taal="Keherwa",
            tempo_bpm=80,
            tonic="C",
        ),
        lines=lines,
    )


def _clean_line_crop(cropped_img: Image.Image) -> Image.Image:
    """Suppress colored chord annotations on dark-bg sheets and upscale tiny crops for sharp dot/slur reading."""
    rgb = cropped_img.convert("RGB")
    arr = np.array(rgb, dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    if float(np.median(gray)) < 110.0:
        max_c = np.max(arr, axis=2)
        min_c = np.min(arr, axis=2)
        sat = (max_c - min_c) / np.maximum(max_c, 1.0)
        neutral_bright = (gray > 140.0) & (sat < 0.35)
        if int(neutral_bright.sum()) >= 25:
            # Replace saturated yellow/red chord fragments (low blue channel) with background color
            bg_rgb = np.median(arr.reshape(-1, 3), axis=0)
            chord_mask = (sat > 0.42) & (arr[:, :, 2] < 135.0) & (gray > 45.0)
            if np.any(chord_mask):
                arr[chord_mask] = bg_rgb
                rgb = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    crop_w, crop_h = rgb.size
    if crop_h < 64:
        scale = 2 if crop_h >= 32 else 3
        rgb = rgb.resize((crop_w * scale, crop_h * scale), Image.Resampling.BICUBIC)
    return rgb


def crop_lines(image: Image.Image, layout: LayoutResult) -> List[Tuple[LineCropBox, Image.Image]]:
    """Crop sub-images corresponding to notation lines based on normalized bounding boxes [ymin, xmin, ymax, xmax]."""
    img_w, img_h = image.size
    crops: List[Tuple[LineCropBox, Image.Image]] = []

    for line_box in layout.lines:
        if line_box.line_type != "notation":
            continue

        ymin, xmin, ymax, xmax = line_box.bbox

        # Denormalize 0-1000 scale to pixel coordinates
        left = int(max(0, min(img_w, (xmin / 1000.0) * img_w)))
        top = int(max(0, min(img_h, (ymin / 1000.0) * img_h)))
        right = int(max(0, min(img_w, (xmax / 1000.0) * img_w)))
        bottom = int(max(0, min(img_h, (ymax / 1000.0) * img_h)))

        # Guard against zero or inverted dimensions
        if right <= left or bottom <= top:
            logger.warning("Skipping degenerate crop box: %s", line_box.bbox)
            continue

        cropped_img = _clean_line_crop(image.crop((left, top, right, bottom)))
        crops.append((line_box, cropped_img))

    return crops
