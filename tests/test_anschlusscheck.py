"""Unit & integration tests for AnschlussCheck-AI (Real PyTorch CNN + PDF + VDE/EnWG/BDEW)."""
from __future__ import annotations

import unittest
from pathlib import Path

from src.pdf_pipeline import inspect_pdf_file
from src.rules_engine import compute_load_balance, compute_malo_check_digit, validate_malo_id
from src.synth_docs import generate_sample_application_pdfs
from src.train_vision import RESULTS_PATH, run_vision_experiment
from src.vision_model import MODEL_PATH, DocVisionInference

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample_pdfs"


class TestAnschlussCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not MODEL_PATH.exists() or not RESULTS_PATH.exists():
            run_vision_experiment()
        if not (SAMPLE_DIR / "ANT-01_Wallbox_11kW_OK.pdf").exists():
            generate_sample_application_pdfs(SAMPLE_DIR)
        cls.vision = DocVisionInference(MODEL_PATH)

    def test_bdew_malo_id_official_checksum(self) -> None:
        # Official BDEW example: stem 4137355924 -> check digit 1
        self.assertEqual(compute_malo_check_digit("4137355924"), 1)
        ok = validate_malo_id("41373559241")
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["expected_check_digit"], 1)

        bad = validate_malo_id("41373559249")
        self.assertFalse(bad["valid"])
        self.assertEqual(bad["expected_check_digit"], 1)
        self.assertEqual(bad["actual_check_digit"], 9)

        # Edge case where total % 10 == 0 -> check digit must be 0
        # 5000000050 -> odd: 5+0+0+0+5=10, even: 0 -> total=10 -> check digit 0
        self.assertEqual(compute_malo_check_digit("5000000050"), 0)
        self.assertTrue(validate_malo_id("50000000500")["valid"])

    def test_three_phase_fuse_load_balance(self) -> None:
        ok = compute_load_balance("3x63A", 10.0, 11.0, "Wallbox")
        self.assertEqual(ok["status"], "OK")
        self.assertAlmostEqual(ok["capacity_kva"], 43.6, places=1)

        overload = compute_load_balance("3x35A", 16.0, 12.0, "Waermepumpe")
        self.assertEqual(overload["status"], "UEBERLAST")
        self.assertGreater(overload["utilization_pct"], 100.0)

    def test_sample_pdf_01_wallbox_11kw_is_approved_with_enwg_14a(self) -> None:
        res = inspect_pdf_file(SAMPLE_DIR / "ANT-01_Wallbox_11kW_OK.pdf", self.vision)
        self.assertEqual(res["page_count"], 3)
        page_types = [p["vision"]["doc_type"] for p in res["pages"]]
        self.assertEqual(page_types, ["antragsformular", "lageplan", "datenblatt"])
        self.assertTrue(res["pages"][0]["vision"]["signature_detected"])
        ev = res["evaluation"]
        self.assertEqual(ev["overall_status"], "FREIGEGEBEN")
        self.assertTrue(ev["enwg_14a_applies"])
        self.assertFalse(ev["requires_nvp"])

    def test_sample_pdf_02_catches_11kw_vs_22kw_contradiction(self) -> None:
        res = inspect_pdf_file(SAMPLE_DIR / "ANT-02_Wallbox_Widerspruch_11vs22kW.pdf", self.vision)
        ev = res["evaluation"]
        self.assertEqual(ev["overall_status"], "NACHFORDERUNG")
        self.assertTrue(any("Widerspruch" in b for b in ev["blockers"]))
        self.assertEqual(res["extracted"]["form_power_kw"], 11.0)
        self.assertEqual(res["extracted"]["datasheet_power_kw"], 22.0)

    def test_sample_pdf_03_catches_photo_instead_of_lageplan_and_missing_signature(self) -> None:
        res = inspect_pdf_file(SAMPLE_DIR / "ANT-03_Foto_statt_Lageplan_Ohne_Unterschrift.pdf", self.vision)
        page_types = [p["vision"]["doc_type"] for p in res["pages"]]
        self.assertEqual(page_types[0], "antragsformular")
        self.assertEqual(page_types[1], "ungueltig")
        self.assertEqual(page_types[2], "datenblatt")
        self.assertFalse(res["pages"][0]["vision"]["signature_detected"])
        ev = res["evaluation"]
        self.assertEqual(ev["overall_status"], "NACHFORDERUNG")
        self.assertTrue(any("Lageplan" in b for b in ev["blockers"]))
        self.assertTrue(any("Unterschrift" in b for b in ev["blockers"]))

    def test_sample_pdf_04_catches_bad_malo_checksum_and_fuse_overload(self) -> None:
        res = inspect_pdf_file(SAMPLE_DIR / "ANT-04_MaLo_Fehler_und_Ueberlast_3x35A.pdf", self.vision)
        ev = res["evaluation"]
        self.assertEqual(ev["overall_status"], "NACHFORDERUNG")
        self.assertFalse(ev["malo_validation"]["valid"])
        self.assertEqual(ev["load_balance"]["status"], "UEBERLAST")

    def test_sample_pdf_05_routes_22kw_wallbox_to_grid_nvp(self) -> None:
        res = inspect_pdf_file(SAMPLE_DIR / "ANT-05_Wallbox_22kW_Genehmigungspflicht.pdf", self.vision)
        ev = res["evaluation"]
        self.assertEqual(ev["overall_status"], "NETZPRUEFUNG_NOETIG")
        self.assertTrue(ev["requires_nvp"])
        self.assertTrue(ev["enwg_14a_applies"])
        self.assertEqual(ev["blockers"], [])


if __name__ == "__main__":
    unittest.main()
