"""Local HTTP server for AnschlussCheck-AI (Real PyTorch CNN + PDF + VDE/EnWG/BDEW Validator)."""
from __future__ import annotations

import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .pdf_pipeline import inspect_document_bytes, inspect_pdf_file
from .rules_engine import compute_load_balance, validate_malo_id
from .train_vision import PREVIEWS_DIR, RESULTS_PATH, run_vision_experiment
from .vision_model import MODEL_PATH, DocVisionInference

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
SAMPLE_PDF_DIR = ROOT_DIR / "data" / "sample_pdfs"

# Ensure trained PyTorch model + sample PDFs exist on startup
if not MODEL_PATH.exists() or not RESULTS_PATH.exists():
    run_vision_experiment()

VISION = DocVisionInference(MODEL_PATH)


def _load_experiment() -> dict[str, Any]:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


class AnschlussCheckHandler(BaseHTTPRequestHandler):
    def _send_bytes(self, raw: bytes, content_type: str, status: int = 200, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if filename:
            self.send_header("Content-Disposition", f'inline; filename="{filename}"')
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        path = unquote(self.path.split("?", 1)[0])
        if path in ("/", "/index.html"):
            self._send_bytes((WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/experiment":
            self._send_json(_load_experiment())
        elif path == "/api/samples":
            exp = _load_experiment()
            self._send_json({"samples": exp.get("sample_pdfs", [])})
        elif path.startswith("/api/sample-pdf/"):
            fname = Path(path.removeprefix("/api/sample-pdf/")).name
            fpath = SAMPLE_PDF_DIR / fname
            if not fpath.exists() or fpath.suffix.lower() != ".pdf":
                self._send_json({"error": "PDF nicht gefunden."}, status=404)
                return
            self._send_bytes(fpath.read_bytes(), "application/pdf", filename=fname)
        elif path.startswith("/api/preview/"):
            fname = Path(path.removeprefix("/api/preview/")).name
            fpath = PREVIEWS_DIR / fname
            if not fpath.exists() or fpath.suffix.lower() != ".png":
                self._send_json({"error": "Bild nicht gefunden."}, status=404)
                return
            self._send_bytes(fpath.read_bytes(), "image/png")
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 20 * 1024 * 1024:
            self._send_json({"error": "Datei zu gross (max. 20 MB)."}, status=413)
            return
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/inspect-sample":
            fname = Path(str(body.get("filename", ""))).name
            fpath = SAMPLE_PDF_DIR / fname
            if not fpath.exists():
                self._send_json({"error": f"Beispiel-PDF '{fname}' nicht gefunden."}, status=404)
                return
            self._send_json(inspect_pdf_file(fpath, VISION))
            return

        if self.path == "/api/upload":
            fname = Path(str(body.get("filename", "upload.pdf"))).name
            b64_data = str(body.get("content_base64", ""))
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64_data)
                result = inspect_document_bytes(raw_bytes, fname, VISION)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": f"Datei konnte nicht verarbeitet werden: {exc}"}, status=400)
            return

        if self.path == "/api/check-malo":
            self._send_json(validate_malo_id(body.get("malo_id")))
            return

        if self.path == "/api/check-load":
            self._send_json(
                compute_load_balance(
                    body.get("fuse"),
                    body.get("existing_load_kw"),
                    body.get("new_device_kw"),
                    body.get("device_type"),
                )
            )
            return

        self._send_json({"error": "Not found"}, status=404)


def main() -> None:
    host = "127.0.0.1"
    port = int(os.environ.get("PORT", "8001"))
    server = ThreadingHTTPServer((host, port), AnschlussCheckHandler)
    print(f"AnschlussCheck-AI (PyTorch Vision + Lovion CONSUMER) laeuft unter http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer gestoppt.")


if __name__ == "__main__":
    main()
