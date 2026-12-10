"""Utility to generate synthetic swara notation sheet images for dev and test sets."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def create_sheet_image(title: str, raga: str, taal: str, lines_text: list[str], output_path: Path):
    """Draw a clean, realistic swara notation sheet using PIL."""
    width, height = 900, 1100
    img = Image.new("RGB", (width, height), color=(250, 248, 240))
    draw = ImageDraw.Draw(img)

    # Simple default font
    try:
        font_header = ImageFont.load_default(size=24)
        font_sub = ImageFont.load_default(size=18)
        font_notation = ImageFont.load_default(size=22)
    except Exception:
        font_header = font_sub = font_notation = ImageFont.load_default()

    # Draw border
    draw.rectangle([20, 20, width - 20, height - 20], outline=(180, 170, 150), width=2)

    # Draw Header
    draw.text((width // 2 - 120, 50), title, fill=(30, 30, 30), font=font_header)
    draw.text((80, 100), f"Raga: {raga}", fill=(60, 60, 60), font=font_sub)
    draw.text((width - 250, 100), f"Taal: {taal} (8 Beats)", fill=(60, 60, 60), font=font_sub)
    draw.line([60, 130, width - 60, 130], fill=(150, 140, 130), width=2)

    # Draw Notation Lines
    y_cursor = 180
    for idx, (notation_str, lyrics_str) in enumerate(lines_text):
        # Draw background band for notation line
        draw.rectangle([50, y_cursor - 10, width - 50, y_cursor + 70], fill=(245, 242, 232), outline=(220, 215, 200))
        # Draw Swara Notation
        draw.text((70, y_cursor), notation_str, fill=(10, 10, 10), font=font_notation)
        # Draw Lyrics underneath
        draw.text((70, y_cursor + 40), lyrics_str, fill=(80, 80, 90), font=font_sub)
        y_cursor += 120

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    print(f"Generated sample notation image at: {output_path}")


if __name__ == "__main__":
    dev_img = Path("data/dev/sample_geetha_01.png")
    test_img = Path("data/test/sample_geetha_02.png")

    create_sheet_image(
        title="Saraswati Namostute",
        raga="Bilawal",
        taal="Keherwa",
        lines_text=[
            ("| Sa  Re  Ga  Ma | Pa  -  Dha  Ni |", "සරස්වතී නමෝස්තුතේ"),
            ("| ˙Sa  Ni  Dha  Pa | Ma  Ga  Re  Sa |", "විද්‍යාදායිනී මාතා"),
        ],
        output_path=dev_img,
    )

    create_sheet_image(
        title="Kalyani Swara Practice",
        raga="Yaman",
        taal="Keherwa",
        lines_text=[
            ("| .Ni  Re  Ga  Ma' | Pa  Dha  Ni  ˙Sa |", "කල්‍යාණී රාග ප්‍රස්තාරය"),
        ],
        output_path=test_img,
    )
