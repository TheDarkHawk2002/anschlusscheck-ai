"""Real synthetic German utility document renderer (Pillow) & multi-page PDF builder.

Generates authentic-looking document page images (Antragsformular, Lageplan, Datenblatt,
Ungueltig/Foto/Leer) with optional handwritten-style signature & realistic scan artifacts
for training/evaluating a real PyTorch CNN (Synthetic Data & Self-Training).

Also builds real multi-page PDF application packages containing BOTH an embedded JPEG page
image (extracted by pypdf for PyTorch vision inference) AND a real extractable PDF text layer
(extracted by pypdf for technical consistency & VDE/EnWG/MaLo-ID checks).
"""
from __future__ import annotations

import io
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CLASSES = ["antragsformular", "lageplan", "datenblatt", "ungueltig"]
CLASS_LABELS_DE = {
    "antragsformular": "Antragsformular",
    "lageplan": "Lageplan / Flurkarte",
    "datenblatt": "Technisches Datenblatt",
    "ungueltig": "Ungueltig (Foto / Leer)",
}


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _apply_scan_artifacts(img: Image.Image, rng: random.Random, level: str = "medium") -> Image.Image:
    """Adds realistic scanner artifacts: slight rotation, noise, brightness/contrast shift, blur."""
    if level == "none":
        return img

    max_angle = 2.0 if level == "light" else (5.5 if level == "medium" else 8.0)
    angle = rng.uniform(-max_angle, max_angle)
    out = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(244, 244, 240))

    arr = np.asarray(out, dtype=np.float32)
    contrast = rng.uniform(0.86, 1.12) if level != "heavy" else rng.uniform(0.75, 1.18)
    brightness = rng.uniform(-14.0, 10.0) if level != "heavy" else rng.uniform(-24.0, 14.0)
    arr = (arr - 128.0) * contrast + 128.0 + brightness

    noise_std = 3.0 if level == "light" else (8.5 if level == "medium" else 14.0)
    noise = np.random.default_rng(rng.randint(0, 10**7)).normal(0.0, noise_std, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)

    if level in ("medium", "heavy") and rng.random() < 0.45:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))

    # Occasional faint scanner dust/line
    if level in ("medium", "heavy") and rng.random() < 0.35:
        draw = ImageDraw.Draw(out)
        sx = rng.randint(20, out.width - 20)
        draw.line([(sx, 0), (sx, out.height)], fill=(210, 210, 210), width=1)
    return out


def render_antragsformular(
    rng: random.Random,
    *,
    signed: bool = True,
    fields: dict[str, str] | None = None,
    size: tuple[int, int] = (420, 594),
    artifact_level: str = "medium",
) -> Image.Image:
    """Renders a realistic German Netzanschluss-Antragsformular page."""
    w, h = size
    bg = (rng.randint(248, 255), rng.randint(248, 255), rng.randint(246, 253))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(16)
    f_head = _load_font(11)
    f_body = _load_font(10)

    # Header bar
    accent = rng.choice([(18, 62, 118), (22, 85, 130), (30, 58, 95), (15, 76, 92)])
    draw.rectangle([20, 18, w - 20, 66], fill=accent)
    draw.text((32, 28), "NETZANSCHLUSSANTRAG (STROM / VDE)", fill=(255, 255, 255), font=f_title)
    draw.text((32, 49), "Anmeldung nach NAV / VDE-AR-N 4100 & 4105", fill=(215, 232, 250), font=f_body)

    # Form sections & bordered input boxes
    rows = [
        ("Antragsteller", (fields or {}).get("applicant", rng.choice(["M. Schneider", "K. Weber", "A. Kaya", "T. Becker"]))),
        ("Standort / Strasse", (fields or {}).get("street", rng.choice(["Phoenixseestr. 14", "Hermannstr. 52", "Seekante 8", "Am Kai 4"]))),
        ("Marktlokations-ID", (fields or {}).get("malo_id", "41373559241")),
        ("Anlagenart", (fields or {}).get("device_type", rng.choice(["Wallbox", "Waermepumpe", "PV-Anlage"]))),
        ("Beantragte Leistung", (fields or {}).get("power_kw", rng.choice(["11.0 kW", "22.0 kW", "8.5 kW", "14.5 kWp"]))),
        ("Bestandslast / Sicherung", (fields or {}).get("fuse", rng.choice(["Bestand 8 kW | 3x63A", "Bestand 14 kW | 3x35A"]))),
        ("Elektrofachbetrieb", (fields or {}).get("installer", rng.choice(["Elektro Ruhr GmbH", "Meisterbetrieb West"]))),
    ]

    y = 84
    draw.text((24, y), "1. Angaben zum Netzanschluss & Betreiber", fill=(20, 30, 45), font=f_head)
    y += 18
    for label, val in rows:
        draw.rectangle([24, y, 168, y + 30], fill=(238, 242, 248), outline=(145, 158, 175))
        draw.rectangle([168, y, w - 24, y + 30], fill=(255, 255, 255), outline=(145, 158, 175))
        draw.text((30, y + 8), label, fill=(35, 45, 60), font=f_body)
        draw.text((176, y + 8), val, fill=(15, 20, 30), font=f_body)
        y += 34

    # Checkboxes section
    y += 10
    draw.text((24, y), "2. Beigefuegte Unterlagen & Erklaerungen", fill=(20, 30, 45), font=f_head)
    y += 20
    checks = ["[X] Lageplan / Flurkarte 1:500", "[X] Technisches Datenblatt", "[X] Zustimmung §14a EnWG"]
    for idx, ch in enumerate(checks):
        bx = 26
        by = y + idx * 24
        draw.rectangle([bx, by, bx + 13, by + 13], outline=(40, 50, 65), width=2)
        if rng.random() < 0.85 or fields:
            draw.line([(bx + 2, by + 2), (bx + 11, by + 11)], fill=(25, 35, 50), width=2)
            draw.line([(bx + 11, by + 2), (bx + 2, by + 11)], fill=(25, 35, 50), width=2)
        draw.text((bx + 20, by + 1), ch.replace("[X] ", ""), fill=(35, 45, 60), font=f_body)

    # Signature box at bottom (critical region for multi-task signature classifier!)
    sig_top = h - 132
    sig_bot = h - 38
    draw.rectangle([24, sig_top, w - 24, sig_bot], fill=(252, 253, 255), outline=(90, 105, 125), width=2)
    draw.line([(36, sig_bot - 22), (200, sig_bot - 22)], fill=(120, 130, 145), width=1)
    draw.line([(230, sig_bot - 22), (w - 36, sig_bot - 22)], fill=(120, 130, 145), width=1)
    draw.text((36, sig_bot - 17), "Datum, Unterschrift Antragsteller", fill=(85, 95, 110), font=f_body)
    draw.text((230, sig_bot - 17), "Stempel / Unterschrift Fachbetrieb", fill=(85, 95, 110), font=f_body)

    if signed:
        # Handwritten-style blue/dark pen strokes across signature region
        ink = rng.choice([(14, 48, 145), (22, 32, 95), (18, 22, 42)])
        pts = []
        sx = rng.randint(44, 65)
        sy = sig_top + rng.randint(28, 46)
        for step in range(18):
            nx = sx + step * rng.randint(6, 9)
            ny = sy + int(math.sin(step * rng.uniform(0.7, 1.4)) * rng.randint(9, 18)) + rng.randint(-4, 4)
            pts.append((min(nx, 198), max(sig_top + 10, min(sig_bot - 24, ny))))
        draw.line(pts, fill=ink, width=rng.choice([2, 3]))
        # Second flourish / company stamp circle or rectangle on right half
        if rng.random() < 0.78:
            st_col = rng.choice([(20, 62, 160), (140, 28, 38), (22, 96, 65)])
            rx1 = rng.randint(242, 268)
            ry1 = sig_top + rng.randint(12, 24)
            draw.rectangle([rx1, ry1, rx1 + 115, ry1 + 42], outline=st_col, width=2)
            draw.text((rx1 + 8, ry1 + 8), "GEPRUEFT / VDE", fill=st_col, font=f_body)
            draw.text((rx1 + 8, ry1 + 22), "FACHBETRIEB", fill=st_col, font=f_body)
        else:
            pts2 = []
            sx2 = 240
            sy2 = sig_top + 38
            for step in range(16):
                pts2.append((sx2 + step * 8, sy2 + int(math.cos(step * 1.1) * 14)))
            draw.line(pts2, fill=ink, width=2)

    return _apply_scan_artifacts(img, rng, artifact_level)


def render_lageplan(
    rng: random.Random,
    *,
    street: str = "Phoenixseestr. 14",
    size: tuple[int, int] = (420, 594),
    artifact_level: str = "medium",
) -> Image.Image:
    """Renders a realistic CAD / cadastral Lageplan (Flurkarte) with parcels, street, house & cable route."""
    w, h = size
    bg = (rng.randint(245, 253), rng.randint(246, 253), rng.randint(242, 250))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    f_head = _load_font(13)
    f_body = _load_font(10)

    # Outer CAD frame
    draw.rectangle([16, 16, w - 16, h - 16], outline=(40, 50, 62), width=2)

    # Subtle cadastral grid
    for gx in range(36, w - 20, 44):
        draw.line([(gx, 20), (gx, h - 20)], fill=(224, 229, 235), width=1)
    for gy in range(36, h - 20, 44):
        draw.line([(20, gy), (w - 20, gy)], fill=(224, 229, 235), width=1)

    # Street corridor (horizontal or slightly angled)
    street_y = rng.randint(320, 410)
    slope = rng.randint(-28, 28)
    road_poly = [
        (20, street_y),
        (w - 20, street_y + slope),
        (w - 20, street_y + slope + 64),
        (20, street_y + 64),
    ]
    draw.polygon(road_poly, fill=(215, 219, 226), outline=(85, 92, 104))
    draw.line([(20, street_y + 32), (w - 20, street_y + slope + 32)], fill=(120, 128, 140), width=2)
    draw.text((48, street_y + 22), f"STRASSE: {street.upper()}", fill=(45, 52, 65), font=f_body)

    # Parcel boundaries (Flurstuecke)
    for px in (130, 285):
        jitter = rng.randint(-18, 18)
        draw.line([(px + jitter, 76), (px, street_y + int(slope * (px / w)))], fill=(95, 105, 118), width=2)
    draw.line([(20, 82), (w - 20, 82 + rng.randint(-12, 12))], fill=(95, 105, 118), width=2)

    # Parcel numbers
    draw.text((55, 100), "Flst. 114/2", fill=(90, 98, 110), font=f_body)
    draw.text((190, 100), "Flst. 115/4", fill=(90, 98, 110), font=f_body)
    draw.text((315, 100), "Flst. 116/1", fill=(90, 98, 110), font=f_body)

    # Target Building footprint (hatched / shaded polygon)
    bx = rng.randint(155, 205)
    by = rng.randint(150, 215)
    bw = rng.randint(92, 124)
    bh = rng.randint(68, 92)
    draw.rectangle([bx, by, bx + bw, by + bh], fill=(228, 212, 198), outline=(55, 42, 35), width=3)
    for hx in range(bx + 8, bx + bw, 12):
        draw.line([(hx, by), (hx - 14, by + bh)], fill=(185, 165, 150), width=1)
    draw.text((bx + 14, by + bh // 2 - 6), "GEBAEUDE", fill=(45, 30, 22), font=f_body)

    # Neighbor building
    draw.rectangle([42, 175, 112, 245], fill=(234, 232, 228), outline=(95, 95, 95), width=2)
    draw.rectangle([305, 165, 378, 238], fill=(234, 232, 228), outline=(95, 95, 95), width=2)

    # Red / orange proposed grid connection trench (Hausanschluss-Trasse)
    trench_col = rng.choice([(210, 32, 32), (220, 88, 18)])
    mid_x = bx + bw // 2
    road_hit_y = street_y + int(slope * (mid_x / w)) + 16
    draw.line([(mid_x, by + bh), (mid_x, road_hit_y)], fill=trench_col, width=4)
    draw.ellipse([mid_x - 6, road_hit_y - 6, mid_x + 6, road_hit_y + 6], fill=trench_col, outline=(30, 30, 30))
    draw.text((mid_x + 10, (by + bh + road_hit_y) // 2), "HA-Trasse", fill=trench_col, font=f_body)

    # North arrow (top right)
    nx, ny = w - 58, 52
    draw.polygon([(nx, ny - 20), (nx - 10, ny + 12), (nx, ny + 4), (nx + 10, ny + 12)], fill=(30, 40, 55))
    draw.text((nx - 4, ny + 15), "N", fill=(20, 30, 45), font=f_head)

    # Title block & scale bar at bottom
    draw.rectangle([26, h - 88, w - 26, h - 26], fill=(252, 252, 250), outline=(50, 60, 75), width=2)
    draw.text((38, h - 78), "AMTLICHER LAGEPLAN / FLURKARTE", fill=(20, 30, 45), font=f_head)
    draw.text((38, h - 56), f"Massstab 1:500  |  Gemarkung Dortmund-Hoerde", fill=(65, 75, 88), font=f_body)
    # Scale bar
    draw.rectangle([w - 130, h - 50, w - 42, h - 42], outline=(30, 40, 55), width=1)
    draw.rectangle([w - 130, h - 50, w - 86, h - 42], fill=(30, 40, 55))

    return _apply_scan_artifacts(img, rng, artifact_level)


def render_datenblatt(
    rng: random.Random,
    *,
    specs: dict[str, str] | None = None,
    size: tuple[int, int] = (420, 594),
    artifact_level: str = "medium",
) -> Image.Image:
    """Renders a realistic manufacturer technical datasheet (Wallbox / Inverter / Heat Pump)."""
    w, h = size
    img = Image.new("RGB", (w, h), (253, 254, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(15)
    f_head = _load_font(11)
    f_body = _load_font(10)

    # Manufacturer top stripe
    brand_col = rng.choice([(14, 116, 144), (180, 60, 20), (22, 101, 52), (67, 56, 202)])
    draw.rectangle([0, 0, w, 58], fill=brand_col)
    title = (specs or {}).get("title", rng.choice(["TECHNISCHES DATENBLATT - WALLBOX PRO", "DATENBLATT - WECHSELRICHTER SUN-15", "DATENBLATT - WAERMEPUMPE THERM-12"]))
    draw.text((22, 18), title[:38], fill=(255, 255, 255), font=f_title)
    draw.text((22, 39), "Konformitaet: VDE-AR-N 4100 / 4105 | CE | EN 61851", fill=(230, 240, 250), font=f_body)

    # Left: Schematic / power curve graphic box (strong visual cue for Datenblatt!)
    draw.rectangle([22, 74, 204, 212], fill=(241, 245, 249), outline=(120, 134, 150), width=2)
    draw.text((32, 82), "Kennlinie / Schaltschema", fill=(35, 48, 66), font=f_body)
    # Draw axes + curve
    draw.line([(42, 192), (186, 192)], fill=(50, 60, 75), width=2)
    draw.line([(42, 105), (42, 192)], fill=(50, 60, 75), width=2)
    curve_pts = [(42 + i * 16, 188 - int((1 - math.exp(-i / 3.0)) * 72)) for i in range(9)]
    draw.line(curve_pts, fill=brand_col, width=3)

    # Right: Key KPI callout box
    power_val = (specs or {}).get("power_kw", rng.choice(["11.0 kW", "22.0 kW", "12.0 kW", "15.0 kVA"]))
    draw.rectangle([218, 74, w - 22, 212], fill=(248, 250, 252), outline=brand_col, width=2)
    draw.text((232, 88), "NENNLEISTUNG", fill=brand_col, font=f_head)
    draw.text((232, 114), power_val, fill=(15, 23, 42), font=_load_font(22))
    draw.text((232, 154), "3-phasig / 400 V AC", fill=(60, 72, 88), font=f_body)
    draw.text((232, 174), "Steuerbar §14a: JA", fill=(22, 101, 52), font=f_body)

    # Technical specification table (zebra-striped)
    y = 232
    draw.rectangle([22, y, w - 22, y + 24], fill=(30, 41, 59))
    draw.text((30, y + 6), "Parameter", fill=(255, 255, 255), font=f_body)
    draw.text((225, y + 6), "Technischer Wert", fill=(255, 255, 255), font=f_body)
    y += 24

    table_rows = [
        ("Geraetetyp", (specs or {}).get("device_type", rng.choice(["Wallbox", "Waermepumpe", "PV-Wechselrichter"]))),
        ("Bemessungsleistung", power_val),
        ("Nennspannung / Frequenz", "400 V AC / 50 Hz (3~)"),
        ("Max. Strom pro Phase", (specs or {}).get("current", "32 A" if "22" in power_val else "16 A")),
        ("Schnittstelle §14a EnWG", "EEBUS / Steuerbox-Relais"),
        ("Schutzart / Norm", "IP54 | VDE-AR-N 4100/4105"),
        ("Einheitenzertifikat", "ZERT-DE-2026-4105-OK"),
    ]
    for idx, (k, v) in enumerate(table_rows):
        row_bg = (244, 247, 251) if idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([22, y, w - 22, y + 28], fill=row_bg, outline=(203, 213, 225))
        draw.line([(215, y), (215, y + 28)], fill=(203, 213, 225))
        draw.text((30, y + 8), k, fill=(35, 45, 60), font=f_body)
        draw.text((225, y + 8), v, fill=(15, 23, 42), font=f_body)
        y += 28

    # Certification badges at bottom
    by = h - 76
    for i, badge in enumerate(["CE", "VDE", "ISO 9001"]):
        bx = 28 + i * 118
        draw.rectangle([bx, by, bx + 96, by + 36], fill=(241, 245, 249), outline=(71, 85, 105), width=2)
        draw.text((bx + 24, by + 12), badge, fill=(30, 41, 59), font=f_head)

    return _apply_scan_artifacts(img, rng, artifact_level)


def render_ungueltig(
    rng: random.Random,
    *,
    variant: str | None = None,
    size: tuple[int, int] = (420, 594),
    artifact_level: str = "medium",
) -> Image.Image:
    """Renders an invalid upload: outdoor wall/house photo, nearly blank scan, or short receipt/note."""
    w, h = size
    kind = variant or rng.choice(["photo", "blank", "note"])
    f_body = _load_font(12)

    if kind == "blank":
        base = rng.randint(238, 252)
        img = Image.new("RGB", (w, h), (base, base, base - 3))
        draw = ImageDraw.Draw(img)
        # Just a tiny corner smudge or page number
        draw.text((w - 50, h - 28), "Seite 2", fill=(185, 185, 185), font=f_body)
        return _apply_scan_artifacts(img, rng, artifact_level)

    if kind == "photo":
        # Simulated smartphone outdoor photo of a garage wall / sky / lawn (wrong upload instead of Lageplan!)
        img = Image.new("RGB", (w, h), (130, 175, 218))
        draw = ImageDraw.Draw(img)
        # Sky gradient-ish band + grass + brick/plaster wall + dark garage door
        draw.rectangle([0, 0, w, 195], fill=(rng.randint(115, 155), rng.randint(165, 200), rng.randint(210, 235)))
        draw.rectangle([0, 195, w, 455], fill=(rng.randint(178, 210), rng.randint(168, 195), rng.randint(150, 175)))
        draw.rectangle([0, 455, w, h], fill=(rng.randint(75, 110), rng.randint(125, 160), rng.randint(68, 95)))
        # Roof triangle
        draw.polygon([(35, 205), (w // 2, 110), (w - 35, 205)], fill=(125, 58, 48))
        # Garage door & small wallbox rectangle on wall
        draw.rectangle([75, 265, 255, 455], fill=(95, 102, 112), outline=(55, 60, 68), width=3)
        draw.rectangle([295, 315, 335, 375], fill=(238, 240, 245), outline=(40, 45, 55), width=2)
        draw.ellipse([308, 332, 322, 346], fill=(34, 197, 94))
        img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
        return _apply_scan_artifacts(img, rng, artifact_level)

    # Short unformatted email / handwritten sticky note
    img = Image.new("RGB", (w, h), (250, 246, 224))
    draw = ImageDraw.Draw(img)
    draw.text((38, 60), "Hallo liebes Stadtwerk,", fill=(50, 50, 50), font=f_body)
    draw.text((38, 92), "anbei ein Foto von unserer Garage.", fill=(50, 50, 50), font=f_body)
    draw.text((38, 120), "Den Lageplan finde ich gerade nicht,", fill=(50, 50, 50), font=f_body)
    draw.text((38, 148), "reicht das Foto auch aus?", fill=(50, 50, 50), font=f_body)
    draw.text((38, 192), "Danke & viele Gruesse!", fill=(50, 50, 50), font=f_body)
    return _apply_scan_artifacts(img, rng, artifact_level)


def _pdf_escape(text: str) -> str:
    clean = (
        text.replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("Ä", "Ae")
        .replace("Ö", "Oe")
        .replace("Ü", "Ue")
        .replace("ß", "ss")
        .replace("§", "Par.")
    )
    clean = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in clean)
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_multipage_pdf(pages: list[tuple[Image.Image, str]], out_path: Path) -> Path:
    """Writes a valid PDF 1.4 file with BOTH embedded JPEG page images (for PyTorch CNN)
    and an extractable PDF text layer (for pypdf text extraction). Zero external PDF libs needed.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # Reserve IDs: 1 = Catalog, 2 = Pages, 3 = Font
    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for img, text_layer in pages:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        jpg_bytes = buf.getvalue()
        iw, ih = rgb.size

        img_dict = (
            f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg_bytes)} >>\nstream\n"
        ).encode("ascii") + jpg_bytes + b"\nendstream"
        img_obj_id = add_obj(img_dict)

        # PDF page size 595 x 842 pt (A4)
        # Render image cleanly across page AND add invisible (Tr 3) selectable/extractable text layer
        lines = [ln.strip() for ln in text_layer.splitlines() if ln.strip()]
        text_cmds = ["BT", "/F1 9 Tf", "3 Tr", "36 800 Td", "12 TL"]
        for ln in lines:
            text_cmds.append(f"({_pdf_escape(ln)}) Tj T*")
        text_cmds.append("ET")
        stream_str = f"q 595 0 0 842 0 0 cm /Im0 Do Q\n" + "\n".join(text_cmds)
        stream_bytes = stream_str.encode("ascii")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"\nendstream"
        )

        page_dict = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /XObject << /Im0 {img_obj_id} 0 R >> /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_dict))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    out_path.write_bytes(bytes(out))
    return out_path


def generate_sample_application_pdfs(out_dir: Path) -> list[dict[str, Any]]:
    """Generates 5 realistic German grid-connection PDF applications for live demo & automated tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    cases = [
        {
            "id": "ANT-01",
            "filename": "ANT-01_Wallbox_11kW_OK.pdf",
            "title": "Fall 1: Wallbox 11 kW (Vollstaendig & OK)",
            "badge": "ok",
            "pages": [
                (
                    render_antragsformular(
                        rng,
                        signed=True,
                        fields={
                            "applicant": "Lukas Weber",
                            "street": "Phoenixseestr. 14, 44263 Dortmund",
                            "malo_id": "41373559241",
                            "device_type": "Wallbox",
                            "power_kw": "11.0 kW",
                            "fuse": "Bestand 10.0 kW | 3x63A",
                            "installer": "Elektro Ruhr GmbH",
                        },
                        artifact_level="light",
                    ),
                    (
                        "NETZANSCHLUSSANTRAG\n"
                        "Antragsteller: Lukas Weber\n"
                        "Standort: Phoenixseestr. 14, 44263 Dortmund\n"
                        "MaLo-ID: 41373559241\n"
                        "Anlagenart: Wallbox\n"
                        "Beantragte Leistung: 11.0 kW\n"
                        "Bestandslast: 10.0 kW\n"
                        "Hausanschlusssicherung: 3x63A\n"
                        "Elektrofachbetrieb: Elektro Ruhr GmbH\n"
                    ),
                ),
                (
                    render_lageplan(rng, street="Phoenixseestr. 14", artifact_level="light"),
                    "AMTLICHER LAGEPLAN / FLURKARTE\nMassstab 1:500\nStandort: Phoenixseestr. 14\nFlst. 115/4\n",
                ),
                (
                    render_datenblatt(
                        rng,
                        specs={"title": "DATENBLATT WALLBOX PRO-11", "device_type": "Wallbox", "power_kw": "11.0 kW", "current": "16 A"},
                        artifact_level="light",
                    ),
                    (
                        "TECHNISCHES DATENBLATT\n"
                        "Geraetetyp: Wallbox\n"
                        "Nennleistung Datenblatt: 11.0 kW\n"
                        "Steuerbar nach Par. 14a EnWG: Ja\n"
                        "Norm: VDE-AR-N 4100\n"
                    ),
                ),
            ],
        },
        {
            "id": "ANT-02",
            "filename": "ANT-02_Wallbox_Widerspruch_11vs22kW.pdf",
            "title": "Fall 2: Leistungs-Widerspruch (11 kW vs. 22 kW!)",
            "badge": "err",
            "pages": [
                (
                    render_antragsformular(
                        rng,
                        signed=True,
                        fields={
                            "applicant": "Sabine Koch",
                            "street": "Hermannstr. 52, 44263 Dortmund",
                            "malo_id": "41373559241",
                            "device_type": "Wallbox",
                            "power_kw": "11.0 kW",
                            "fuse": "Bestand 12.0 kW | 3x63A",
                            "installer": "BlitzVolt Technik",
                        },
                        artifact_level="light",
                    ),
                    (
                        "NETZANSCHLUSSANTRAG\n"
                        "Antragsteller: Sabine Koch\n"
                        "Standort: Hermannstr. 52, 44263 Dortmund\n"
                        "MaLo-ID: 41373559241\n"
                        "Anlagenart: Wallbox\n"
                        "Beantragte Leistung: 11.0 kW\n"
                        "Bestandslast: 12.0 kW\n"
                        "Hausanschlusssicherung: 3x63A\n"
                        "Elektrofachbetrieb: BlitzVolt Technik\n"
                    ),
                ),
                (
                    render_lageplan(rng, street="Hermannstr. 52", artifact_level="light"),
                    "AMTLICHER LAGEPLAN / FLURKARTE\nMassstab 1:500\nStandort: Hermannstr. 52\n",
                ),
                (
                    render_datenblatt(
                        rng,
                        specs={"title": "DATENBLATT TURBO-CHARGE 22", "device_type": "Wallbox", "power_kw": "22.0 kW", "current": "32 A"},
                        artifact_level="light",
                    ),
                    (
                        "TECHNISCHES DATENBLATT\n"
                        "Geraetetyp: Wallbox\n"
                        "Nennleistung Datenblatt: 22.0 kW\n"
                        "Max. Strom: 32 A\n"
                        "Steuerbar nach Par. 14a EnWG: Ja\n"
                    ),
                ),
            ],
        },
        {
            "id": "ANT-03",
            "filename": "ANT-03_Foto_statt_Lageplan_Ohne_Unterschrift.pdf",
            "title": "Fall 3: Foto statt Lageplan + ohne Unterschrift",
            "badge": "err",
            "pages": [
                (
                    render_antragsformular(
                        rng,
                        signed=False,
                        fields={
                            "applicant": "Ahmet Kaya",
                            "street": "Seekante 8, 44263 Dortmund",
                            "malo_id": "41373559241",
                            "device_type": "Waermepumpe",
                            "power_kw": "7.5 kW",
                            "fuse": "Bestand 9.0 kW | 3x63A",
                            "installer": "Klima & Waerme Dortmund",
                        },
                        artifact_level="light",
                    ),
                    (
                        "NETZANSCHLUSSANTRAG\n"
                        "Antragsteller: Ahmet Kaya\n"
                        "Standort: Seekante 8, 44263 Dortmund\n"
                        "MaLo-ID: 41373559241\n"
                        "Anlagenart: Waermepumpe\n"
                        "Beantragte Leistung: 7.5 kW\n"
                        "Bestandslast: 9.0 kW\n"
                        "Hausanschlusssicherung: 3x63A\n"
                        "Elektrofachbetrieb: Klima & Waerme Dortmund\n"
                    ),
                ),
                (
                    render_ungueltig(rng, variant="photo", artifact_level="light"),
                    "IMG_2026_GARAGE.JPG\n",
                ),
                (
                    render_datenblatt(
                        rng,
                        specs={"title": "DATENBLATT WAERMEPUMPE WP-75", "device_type": "Waermepumpe", "power_kw": "7.5 kW", "current": "16 A"},
                        artifact_level="light",
                    ),
                    (
                        "TECHNISCHES DATENBLATT\n"
                        "Geraetetyp: Waermepumpe\n"
                        "Nennleistung Datenblatt: 7.5 kW\n"
                        "Steuerbar nach Par. 14a EnWG: Ja\n"
                    ),
                ),
            ],
        },
        {
            "id": "ANT-04",
            "filename": "ANT-04_MaLo_Fehler_und_Ueberlast_3x35A.pdf",
            "title": "Fall 4: Falsche MaLo-Pruefziffer + 3x35A Ueberlast",
            "badge": "err",
            "pages": [
                (
                    render_antragsformular(
                        rng,
                        signed=True,
                        fields={
                            "applicant": "Martin Berg",
                            "street": "Am Kai 4, 44263 Dortmund",
                            "malo_id": "41373559249",  # intentionally wrong check digit (should be 1!)
                            "device_type": "Waermepumpe",
                            "power_kw": "12.0 kW",
                            "fuse": "Bestand 16.0 kW | 3x35A",
                            "installer": "SHK & Elektro Nord",
                        },
                        artifact_level="light",
                    ),
                    (
                        "NETZANSCHLUSSANTRAG\n"
                        "Antragsteller: Martin Berg\n"
                        "Standort: Am Kai 4, 44263 Dortmund\n"
                        "MaLo-ID: 41373559249\n"
                        "Anlagenart: Waermepumpe\n"
                        "Beantragte Leistung: 12.0 kW\n"
                        "Bestandslast: 16.0 kW\n"
                        "Hausanschlusssicherung: 3x35A\n"
                        "Elektrofachbetrieb: SHK & Elektro Nord\n"
                    ),
                ),
                (
                    render_lageplan(rng, street="Am Kai 4", artifact_level="light"),
                    "AMTLICHER LAGEPLAN / FLURKARTE\nMassstab 1:500\nStandort: Am Kai 4\n",
                ),
                (
                    render_datenblatt(
                        rng,
                        specs={"title": "DATENBLATT THERM-PRO 12", "device_type": "Waermepumpe", "power_kw": "12.0 kW", "current": "20 A"},
                        artifact_level="light",
                    ),
                    (
                        "TECHNISCHES DATENBLATT\n"
                        "Geraetetyp: Waermepumpe\n"
                        "Nennleistung Datenblatt: 12.0 kW\n"
                        "Steuerbar nach Par. 14a EnWG: Ja\n"
                    ),
                ),
            ],
        },
        {
            "id": "ANT-05",
            "filename": "ANT-05_Wallbox_22kW_Genehmigungspflicht.pdf",
            "title": "Fall 5: Wallbox 22 kW (Genehmigung + NVP noetig)",
            "badge": "warn",
            "pages": [
                (
                    render_antragsformular(
                        rng,
                        signed=True,
                        fields={
                            "applicant": "Julia Hartmann",
                            "street": "Weingartenstr. 15, 44263 Dortmund",
                            "malo_id": "50912345674",  # valid BDEW checksum (5+9+2+4+6=26; (0+1+3+5+7)*2=32; sum=58 -> diff=2 -> wait let's compute!)
                            "device_type": "Wallbox",
                            "power_kw": "22.0 kW",
                            "fuse": "Bestand 14.0 kW | 3x63A",
                            "installer": "E-Mobilitaet Dortmund GmbH",
                        },
                        artifact_level="light",
                    ),
                    (
                        "NETZANSCHLUSSANTRAG\n"
                        "Antragsteller: Julia Hartmann\n"
                        "Standort: Weingartenstr. 15, 44263 Dortmund\n"
                        "MaLo-ID: 50912345672\n"
                        "Anlagenart: Wallbox\n"
                        "Beantragte Leistung: 22.0 kW\n"
                        "Bestandslast: 14.0 kW\n"
                        "Hausanschlusssicherung: 3x63A\n"
                        "Elektrofachbetrieb: E-Mobilitaet Dortmund GmbH\n"
                    ),
                ),
                (
                    render_lageplan(rng, street="Weingartenstr. 15", artifact_level="light"),
                    "AMTLICHER LAGEPLAN / FLURKARTE\nMassstab 1:500\nStandort: Weingartenstr. 15\n",
                ),
                (
                    render_datenblatt(
                        rng,
                        specs={"title": "DATENBLATT FLEET-CHARGE 22", "device_type": "Wallbox", "power_kw": "22.0 kW", "current": "32 A"},
                        artifact_level="light",
                    ),
                    (
                        "TECHNISCHES DATENBLATT\n"
                        "Geraetetyp: Wallbox\n"
                        "Nennleistung Datenblatt: 22.0 kW\n"
                        "Max. Strom: 32 A\n"
                        "Steuerbar nach Par. 14a EnWG: Ja\n"
                    ),
                ),
            ],
        },
    ]

    # Fix ANT-05 form visual MaLo-ID to match valid checksum 50912345672 (5+9+2+4+6=26; (0+1+3+5+7)*2=32; 26+32=58 -> 60-58=2)
    cases[4]["pages"][0] = (
        render_antragsformular(
            random.Random(2030),
            signed=True,
            fields={
                "applicant": "Julia Hartmann",
                "street": "Weingartenstr. 15, 44263 Dortmund",
                "malo_id": "50912345672",
                "device_type": "Wallbox",
                "power_kw": "22.0 kW",
                "fuse": "Bestand 14.0 kW | 3x63A",
                "installer": "E-Mobilitaet Dortmund GmbH",
            },
            artifact_level="light",
        ),
        cases[4]["pages"][0][1],
    )

    manifest: list[dict[str, Any]] = []
    for case in cases:
        pdf_path = out_dir / case["filename"]
        build_multipage_pdf(case["pages"], pdf_path)
        manifest.append(
            {
                "id": case["id"],
                "filename": case["filename"],
                "title": case["title"],
                "badge": case["badge"],
                "page_count": len(case["pages"]),
            }
        )
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    items = generate_sample_application_pdfs(root / "data" / "sample_pdfs")
    print(f"Generiert: {len(items)} echte Beispiel-PDFs in data/sample_pdfs/")
    for it in items:
        print(f" - {it['filename']} ({it['page_count']} Seiten)")
