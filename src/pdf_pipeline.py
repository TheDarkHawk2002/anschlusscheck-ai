"""End-to-end real PDF & image inspection pipeline for AnschlussCheck-AI.

Reads real PDF files via pypdf (extracting both embedded page images and page text layers),
runs live PyTorch DocVisionNet inference on each page image, extracts technical values from
form vs. datasheet pages, and runs the deterministic VDE / §14a EnWG / BDEW MaLo-ID engine.
"""
from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from pypdf import PdfReader

from .rules_engine import evaluate_application
from .vision_model import DocVisionInference


def _pil_to_data_uri(img: Image.Image, max_w: int = 230) -> str:
    rgb = img.convert("RGB")
    scale = min(1.0, max_w / max(1, rgb.width))
    thumb = rgb.resize((max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_text_fallback_page(text: str) -> Image.Image:
    """Fallback visual thumbnail if an uploaded PDF page contains text only without embedded images."""
    img = Image.new("RGB", (420, 594), (250, 251, 253))
    draw = ImageDraw.Draw(img)
    y = 28
    for line in text.splitlines()[:32]:
        draw.text((24, y), line[:62], fill=(25, 35, 50))
        y += 16
    return img


def _extract_pages_from_pdf(pdf_bytes: bytes) -> list[tuple[Image.Image, str]]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[tuple[Image.Image, str]] = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        pil_img: Image.Image | None = None
        try:
            images = list(page.images)
            if images:
                # Pick largest embedded image on the page
                best = max(images, key=lambda im: len(im.data))
                pil_img = Image.open(io.BytesIO(best.data)).convert("RGB")
        except Exception:
            pil_img = None

        if pil_img is None:
            pil_img = _render_text_fallback_page(text)
        pages.append((pil_img, text))
    return pages


def _extract_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", "."))
    except ValueError:
        return None


def _extract_str(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(1).strip()


def extract_fields_from_pages(pages_with_vision: list[dict[str, Any]]) -> dict[str, Any]:
    """Parses structured fields separately from Antragsformular vs. Datenblatt pages."""
    form_texts = [p["text"] for p in pages_with_vision if p["vision"]["doc_type"] == "antragsformular"]
    ds_texts = [p["text"] for p in pages_with_vision if p["vision"]["doc_type"] == "datenblatt"]
    all_text = "\n".join(p["text"] for p in pages_with_vision)
    form_text = "\n".join(form_texts) if form_texts else all_text
    ds_text = "\n".join(ds_texts)

    applicant = _extract_str(r"Antragsteller\s*:\s*([^\n]+)", form_text)
    street = _extract_str(r"Standort(?:\s*/\s*Strasse)?\s*:\s*([^\n]+)", form_text)
    installer = _extract_str(r"Elektrofachbetrieb\s*:\s*([^\n]+)", form_text)
    malo_id = _extract_str(r"MaLo-?ID\s*:\s*(\d{8,14})", all_text) or _extract_str(r"Marktlokations-?ID\s*:\s*(\d{8,14})", all_text)
    device_type = _extract_str(r"Anlagenart\s*:\s*([^\n]+)", form_text) or _extract_str(r"Geraetetyp\s*:\s*([^\n]+)", ds_text or all_text)
    fuse = _extract_str(r"Hausanschlusssicherung\s*:\s*(3\s*[xX]\s*\d{2,3}\s*A)", all_text) or _extract_str(r"(3\s*[xX]\s*\d{2,3}\s*A)", all_text)

    form_power_kw = _extract_float(r"Beantragte Leistung\s*:\s*(\d+(?:[.,]\d+)?)\s*kW", form_text)
    if form_power_kw is None:
        form_power_kw = _extract_float(r"Leistung\s*:\s*(\d+(?:[.,]\d+)?)\s*kW", form_text)

    ds_power_kw = _extract_float(r"(?:Nennleistung Datenblatt|Bemessungsleistung|Nennleistung)\s*:\s*(\d+(?:[.,]\d+)?)\s*kW", ds_text)
    if ds_power_kw is None and ds_text:
        ds_power_kw = _extract_float(r"(\d+(?:[.,]\d+)?)\s*kW", ds_text)

    existing_load_kw = _extract_float(r"Bestandslast\s*:\s*(\d+(?:[.,]\d+)?)\s*kW", all_text)

    return {
        "applicant": applicant,
        "street": street,
        "installer": installer,
        "malo_id": malo_id,
        "device_type": device_type,
        "fuse": fuse,
        "form_power_kw": form_power_kw,
        "datasheet_power_kw": ds_power_kw,
        "existing_load_kw": existing_load_kw,
    }


def inspect_document_bytes(
    raw_bytes: bytes,
    filename: str,
    vision: DocVisionInference,
) -> dict[str, Any]:
    """Runs real pypdf + real PyTorch DocVisionNet + real German VDE/§14a/BDEW validation."""
    lower = filename.lower()
    if lower.endswith(".pdf") or raw_bytes[:5] == b"%PDF-":
        raw_pages = _extract_pages_from_pdf(raw_bytes)
    else:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        raw_pages = [(img, "")]

    pages_result: list[dict[str, Any]] = []
    total_vision_ms = 0.0
    for idx, (pil_img, text) in enumerate(raw_pages, start=1):
        pred = vision.predict_page(pil_img)
        total_vision_ms += pred["inference_ms"]
        pages_result.append(
            {
                "page_number": idx,
                "vision": pred,
                "text": text,
                "thumbnail": _pil_to_data_uri(pil_img),
            }
        )

    extracted = extract_fields_from_pages(pages_result)
    evaluation = evaluate_application(pages_result, extracted)

    return {
        "filename": filename,
        "page_count": len(pages_result),
        "total_vision_ms": round(total_vision_ms, 2),
        "pages": pages_result,
        "extracted": extracted,
        "evaluation": evaluation,
    }


def inspect_pdf_file(pdf_path: Path, vision: DocVisionInference) -> dict[str, Any]:
    return inspect_document_bytes(pdf_path.read_bytes(), pdf_path.name, vision)
