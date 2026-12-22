"""Generate 6 crisp 256x256 flashcard textures for Demo 03 (Real 3D MuJoCo Signboard).
All cards are saved in demos/03_visual_reading_simulator/cards/ so the demo reproduces
identically on any machine even without CJK fonts installed.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
CARDS_DIR = HERE / "cards"
CARDS_DIR.mkdir(parents=True, exist_ok=True)

FONT_CANDIDATES = [
    Path.home() / ".local/share/fonts/NotoSerifCJKsc-Regular.otf",
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
]


def find_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    raise FileNotFoundError("No CJK font found to generate flashcards.")


def make_card(char: str | None, out_path: Path, size: int = 168, dx: int = 0, dy: int = 0,
              rot_deg: float = 0.0, blur: float = 0.0, stroke: int = 4) -> None:
    W, H = 256, 256
    bg = (250, 248, 242)
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)
    # Clean wooden/slate frame border
    draw.rectangle([(6, 6), (W - 7, H - 7)], outline=(42, 62, 82), width=6)

    if char:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        font = find_font(size)
        bbox = ld.textbbox((0, 0), char, font=font, stroke_width=stroke)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (W - tw) // 2 - bbox[0] + dx
        y = (H - th) // 2 - bbox[1] + dy
        ld.text((x, y), char, font=font, fill=(18, 24, 34, 255), stroke_width=stroke, stroke_fill=(18, 24, 34, 255))
        if abs(rot_deg) > 1e-3:
            layer = layer.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=False)
        if blur > 0.0:
            layer = layer.filter(ImageFilter.GaussianBlur(radius=blur))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")

    # Note: MuJoCo 2D box textures map horizontally mirrored on -X faces; flip so camera sees upright!
    img.save(out_path)


def main() -> None:
    make_card("坐", CARDS_DIR / "card_sit.png",        size=168, stroke=4)
    make_card("跑", CARDS_DIR / "card_run.png",        size=168, stroke=4)
    make_card("跳", CARDS_DIR / "card_jump.png",       size=168, stroke=4)
    make_card("坐", CARDS_DIR / "card_unseen_sit.png", size=154, dx=5, dy=-4, rot_deg=2.5, blur=0.4, stroke=3)
    make_card("猫", CARDS_DIR / "card_ood_cat.png",    size=168, stroke=4)
    make_card(None, CARDS_DIR / "card_blank.png")
    print(f"[CARDS] Generated 6 real Chinese flashcard PNGs in {CARDS_DIR}")


if __name__ == "__main__":
    main()
