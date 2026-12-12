"""Real German utility grid-connection compliance engine (Lovion CONSUMER domain).

Implements deterministic, auditable engineering & regulatory checks:
  1. Official BDEW 11-digit Marktlokations-ID (MaLo-ID) checksum validation
  2. Document completeness & signature checks driven by real PyTorch CNN predictions
  3. Cross-document consistency (Application Form vs. Technical Datasheet kW mismatch)
  4. §14a EnWG controllability check (> 4.2 kW for Wallbox / Waermepumpe / Speicher)
  5. NAV §19 / VDE-AR-N 4100 Wallbox approval threshold (> 11.0 kW -> NVP required)
  6. Three-phase house connection fuse load balance (P_max = sqrt(3) * 400 V * I)
  7. Structured BIS/Lovion CONSUMER JSON payload + automated customer/installer letter draft
"""
from __future__ import annotations

import math
import re
from typing import Any

CONFIDENCE_REVIEW_THRESHOLD = 0.75
ENWG_14A_THRESHOLD_KW = 4.2
WALLBOX_APPROVAL_THRESHOLD_KW = 11.0


def compute_malo_check_digit(base10: str) -> int:
    """Official BDEW 'Lok-und-Waggon' checksum for the 10-digit MaLo-ID stem."""
    if not re.fullmatch(r"\d{10}", base10):
        raise ValueError("Basis der MaLo-ID muss genau 10 Ziffern enthalten.")
    digits = [int(ch) for ch in base10]
    sum_odd = sum(digits[0::2])        # Positions 1, 3, 5, 7, 9
    sum_even = sum(digits[1::2]) * 2   # Positions 2, 4, 6, 8, 10 multiplied by 2
    total = sum_odd + sum_even
    return (10 - (total % 10)) % 10


def validate_malo_id(malo_id: str | None) -> dict[str, Any]:
    """Validates an 11-digit German Marktlokations-ID (MaLo-ID) and returns full checksum details."""
    raw = (malo_id or "").strip().replace(" ", "")
    if not raw:
        return {
            "provided": None,
            "valid": False,
            "reason": "Keine 11-stellige Marktlokations-ID (MaLo-ID) im Antrag gefunden.",
        }
    if not re.fullmatch(r"\d{11}", raw):
        return {
            "provided": raw,
            "valid": False,
            "reason": f"Ungueltiges Format '{raw}': MaLo-ID muss exakt 11 Ziffern haben.",
        }

    digits = [int(ch) for ch in raw[:10]]
    sum_odd = sum(digits[0::2])
    sum_even_raw = sum(digits[1::2])
    sum_even = sum_even_raw * 2
    total = sum_odd + sum_even
    expected = (10 - (total % 10)) % 10
    actual = int(raw[10])
    valid = actual == expected

    issuer = "DVGW (Gas/Wasser)" if raw[0] in "123" else ("BDEW (Strom)" if raw[0] in "456789" else "Unbekannt")
    return {
        "provided": raw,
        "valid": valid,
        "issuer": issuer,
        "sum_odd": sum_odd,
        "sum_even_x2": sum_even,
        "total": total,
        "expected_check_digit": expected,
        "actual_check_digit": actual,
        "reason": (
            f"MaLo-ID {raw} ({issuer}) gueltig (Pruefziffer {actual} korrekt)."
            if valid
            else f"Zahlendreher in MaLo-ID {raw}: Pruefziffer ist {actual}, rechnerisch erwartet wird {expected} (Summe {total})."
        ),
    }


def compute_load_balance(
    fuse_str: str | None,
    existing_load_kw: float | None,
    new_device_kw: float | None,
    device_type: str | None = None,
) -> dict[str, Any]:
    """Calculates 3-phase house connection apparent power capacity (400 V) vs. combined load."""
    amps = 63
    if fuse_str:
        m = re.search(r"(?:3\s*[xX*]\s*)?(\d{2,3})\s*A", fuse_str)
        if m:
            amps = int(m.group(1))

    capacity_kva = round(math.sqrt(3.0) * 400.0 * amps / 1000.0, 1)
    existing = float(existing_load_kw or 0.0)
    added = float(new_device_kw or 0.0)
    # PV injects power rather than adding pure consumption load
    is_generator = (device_type or "").lower().startswith("pv")
    effective_total_kw = round(max(existing, added) if is_generator else (existing + added), 1)
    utilization_pct = round((effective_total_kw / capacity_kva) * 100.0, 1) if capacity_kva > 0 else 0.0

    if utilization_pct > 100.0:
        status = "UEBERLAST"
        note = (
            f"Gesamtlast ({effective_total_kw:.1f} kW) ueberschreitet Hausanschlusssicherung 3x{amps}A "
            f"({capacity_kva:.1f} kVA -> {utilization_pct:.0f} %). Hausanschluss-Verstaerkung / NVP noetig."
        )
    elif utilization_pct > 85.0:
        status = "GRENZWERTIG"
        note = (
            f"Auslastung hoch: {effective_total_kw:.1f} kW von {capacity_kva:.1f} kVA (3x{amps}A, {utilization_pct:.0f} %). "
            "Lastmanagement oder §14a-Steuerung empfohlen."
        )
    else:
        status = "OK"
        note = f"Leistungsbilanz OK: {effective_total_kw:.1f} kW von {capacity_kva:.1f} kVA (3x{amps}A, {utilization_pct:.0f} %)."

    return {
        "fuse_label": f"3x{amps}A",
        "fuse_amps": amps,
        "capacity_kva": capacity_kva,
        "existing_load_kw": round(existing, 1),
        "new_device_kw": round(added, 1),
        "effective_total_kw": effective_total_kw,
        "utilization_pct": utilization_pct,
        "status": status,
        "note": note,
    }


def evaluate_application(
    pages_vision: list[dict[str, Any]],
    extracted: dict[str, Any],
) -> dict[str, Any]:
    """Runs complete Lovion CONSUMER document + regulatory + engineering validation."""
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    warnings: list[str] = []
    requires_nvp = False

    # 1. Document completeness via REAL PyTorch CNN results
    found_types = [p["vision"]["doc_type"] for p in pages_vision]
    has_form = "antragsformular" in found_types
    has_lageplan = "lageplan" in found_types
    has_datenblatt = "datenblatt" in found_types
    invalid_pages = [p["page_number"] for p in pages_vision if p["vision"]["doc_type"] == "ungueltig"]
    low_conf_pages = [
        p["page_number"] for p in pages_vision if float(p["vision"]["confidence"]) < CONFIDENCE_REVIEW_THRESHOLD
    ]

    if has_form:
        checks.append({"code": "DOC_FORM", "label": "Antragsformular vorhanden", "status": "OK", "detail": "Per PyTorch-CNN sicher als Antragsformular erkannt."})
    else:
        msg = "Kein gueltiges Antragsformular im PDF-Paket erkannt."
        blockers.append(msg)
        checks.append({"code": "DOC_FORM", "label": "Antragsformular fehlt", "status": "FEHLER", "detail": msg})

    if has_lageplan:
        checks.append({"code": "DOC_LAGEPLAN", "label": "Lageplan / Flurkarte vorhanden", "status": "OK", "detail": "Per PyTorch-CNN als Lageplan/Flurkarte verifiziert."})
    else:
        extra = f" (Seite {', '.join(map(str, invalid_pages))} als ungueltig/Foto erkannt!)" if invalid_pages else ""
        msg = f"Pflichtdokument 'Amtlicher Lageplan / Flurkarte' fehlt{extra}."
        blockers.append(msg)
        checks.append({"code": "DOC_LAGEPLAN", "label": "Lageplan fehlt", "status": "FEHLER", "detail": msg})

    if has_datenblatt:
        checks.append({"code": "DOC_DATENBLATT", "label": "Technisches Datenblatt vorhanden", "status": "OK", "detail": "Hersteller-Datenblatt per PyTorch-CNN erkannt."})
    else:
        msg = "Technisches Datenblatt (Einheitenzertifikat / Leistungsdaten) fehlt."
        blockers.append(msg)
        checks.append({"code": "DOC_DATENBLATT", "label": "Datenblatt fehlt", "status": "FEHLER", "detail": msg})

    # 2. Signature check on Antragsformular pages via REAL PyTorch Signature-ROI Head
    form_pages = [p for p in pages_vision if p["vision"]["doc_type"] == "antragsformular"]
    if form_pages:
        best_sig = max(form_pages, key=lambda p: p["vision"]["signature_prob"])
        sig_ok = bool(best_sig["vision"]["signature_detected"])
        sig_pct = round(best_sig["vision"]["signature_prob"] * 100.0, 1)
        if sig_ok:
            checks.append({
                "code": "DOC_SIGNATURE",
                "label": "Unterschrift / Fachbetrieb-Stempel",
                "status": "OK",
                "detail": f"Unterschrift/Stempel im Signaturfeld auf Seite {best_sig['page_number']} erkannt ({sig_pct} %).",
            })
        else:
            msg = f"Keine Unterschrift bzw. kein Stempel im Signaturfeld von Seite {best_sig['page_number']} erkannt (Konfidenz: {sig_pct} %)."
            blockers.append(msg)
            checks.append({"code": "DOC_SIGNATURE", "label": "Unterschrift fehlt", "status": "FEHLER", "detail": msg})

    if low_conf_pages:
        msg = f"Niedrige Vision-Konfidenz (< 75 %) auf Seite {', '.join(map(str, low_conf_pages))} -> manuelle Sichtpruefung."
        warnings.append(msg)
        checks.append({"code": "VISION_CONF", "label": "Vision-Konfidenz", "status": "WARNUNG", "detail": msg})

    # 3. Official BDEW MaLo-ID Checksum
    malo_res = validate_malo_id(extracted.get("malo_id"))
    if malo_res["valid"]:
        checks.append({"code": "BDEW_MALO", "label": "MaLo-ID Pruefziffer (BDEW)", "status": "OK", "detail": malo_res["reason"]})
    else:
        blockers.append(malo_res["reason"])
        checks.append({"code": "BDEW_MALO", "label": "MaLo-ID ungueltig", "status": "FEHLER", "detail": malo_res["reason"]})

    # 4. Cross-Document Consistency: Form Power (kW) vs. Datasheet Power (kW)
    form_kw = extracted.get("form_power_kw")
    ds_kw = extracted.get("datasheet_power_kw")
    if form_kw is not None and ds_kw is not None:
        if abs(form_kw - ds_kw) > 0.5:
            msg = f"Widerspruch zwischen Dokumenten: Im Antrag stehen {form_kw:.1f} kW, im Datenblatt jedoch {ds_kw:.1f} kW!"
            blockers.append(msg)
            checks.append({"code": "POWER_CONSISTENCY", "label": "Konsistenz Antrag vs. Datenblatt", "status": "FEHLER", "detail": msg})
        else:
            checks.append({
                "code": "POWER_CONSISTENCY",
                "label": "Konsistenz Antrag vs. Datenblatt",
                "status": "OK",
                "detail": f"Leistungsangaben stimmen ueberein ({form_kw:.1f} kW in Antrag & Datenblatt).",
            })
    elif form_kw is not None:
        checks.append({
            "code": "POWER_CONSISTENCY",
            "label": "Leistungsangabe (nur Antrag)",
            "status": "WARNUNG",
            "detail": f"Leistung {form_kw:.1f} kW aus Antrag gelesen, kein Vergleichswert im Datenblatt gefunden.",
        })

    # Use conservative max of form/datasheet for electrical safety checks
    effective_kw = max([v for v in (form_kw, ds_kw) if v is not None], default=0.0)
    device_type = extracted.get("device_type") or "Unbekannt"

    # 5. §14a EnWG Controllable Device Check (> 4.2 kW)
    is_controllable_type = any(k in device_type.lower() for k in ("wallbox", "lade", "waermepumpe", "speicher"))
    enwg_14a_applies = is_controllable_type and effective_kw > ENWG_14A_THRESHOLD_KW
    if enwg_14a_applies:
        checks.append({
            "code": "ENWG_14A",
            "label": "§14a EnWG Steuerbarkeit",
            "status": "INFO",
            "detail": f"{device_type} mit {effective_kw:.1f} kW (> 4,2 kW) ist steuerbare Verbrauchseinrichtung nach §14a EnWG (Dimmbarkeit / Netzentgelt-Reduzierung).",
        })

    # 6. NAV §19 / VDE-AR-N 4100 Wallbox Approval Threshold (> 11 kW)
    if "wallbox" in device_type.lower() or "lade" in device_type.lower():
        if effective_kw > WALLBOX_APPROVAL_THRESHOLD_KW:
            requires_nvp = True
            msg = f"Wallbox mit {effective_kw:.1f} kW (> 11 kW): Genehmigungspflicht nach NAV §19 -> Netzvertraeglichkeitspruefung (NVP) erforderlich."
            warnings.append(msg)
            checks.append({"code": "NAV_19", "label": "NAV §19 / VDE-AR-N 4100", "status": "WARNUNG", "detail": msg})
        else:
            checks.append({
                "code": "NAV_19",
                "label": "NAV §19 / VDE-AR-N 4100",
                "status": "OK",
                "detail": f"Wallbox <= 11 kW ({effective_kw:.1f} kW): reine Meldepflicht (keine gesonderte Genehmigung noetig).",
            })

    # 7. House connection 3-phase fuse load balance
    load_res = compute_load_balance(
        extracted.get("fuse"),
        extracted.get("existing_load_kw"),
        effective_kw,
        device_type=device_type,
    )
    if load_res["status"] == "UEBERLAST":
        requires_nvp = True
        warnings.append(load_res["note"])
        checks.append({"code": "FUSE_LOAD", "label": "Hausanschluss-Leistungsbilanz", "status": "FEHLER", "detail": load_res["note"]})
    elif load_res["status"] == "GRENZWERTIG":
        warnings.append(load_res["note"])
        checks.append({"code": "FUSE_LOAD", "label": "Hausanschluss-Leistungsbilanz", "status": "WARNUNG", "detail": load_res["note"]})
    else:
        checks.append({"code": "FUSE_LOAD", "label": "Hausanschluss-Leistungsbilanz", "status": "OK", "detail": load_res["note"]})

    # Final routing decision (mirrors Lovion CONSUMER workflow branches)
    if blockers:
        overall = "NACHFORDERUNG"
        routing = "Zurueck an Antragsteller / Elektrofachbetrieb (Unterlagen oder Angaben unvollstaendig/widerspruechlich)"
    elif requires_nvp:
        overall = "NETZPRUEFUNG_NOETIG"
        routing = "Weiterleiten an Netzplanung / Lovion BUILD (NVP / Hausanschluss-Pruefung)"
    else:
        overall = "FREIGEGEBEN"
        routing = "Automatische Einspeisung in Lovion CONSUMER / BIS + Freigabebescheid"

    # Automated German email / letter draft
    applicant = extracted.get("applicant") or "Antragsteller/in"
    street = extracted.get("street") or "angegebener Standort"
    if overall == "FREIGEGEBEN":
        extra_14a = (
            "\nHinweis zu §14a EnWG: Da die Leistung ueber 4,2 kW liegt, wird die Anlage als steuerbare "
            "Verbrauchseinrichtung gefuehrt (Reduziertes Netzentgelt nach Modul 1/2)."
            if enwg_14a_applies
            else ""
        )
        draft = (
            f"Betreff: Freigabe Ihres Netzanschlussantrags ({device_type}, {effective_kw:.1f} kW) - {street}\n\n"
            f"Guten Tag {applicant},\n"
            "vielen Dank fuer Ihre vollstaendigen Unterlagen. Ihr Antrag wurde geprueft (Dokumente, "
            f"Unterschrift, BDEW MaLo-ID {malo_res['provided']} und Leistungsbilanz {load_res['fuse_label']} sind in Ordnung) "
            f"und kann umgesetzt werden.{extra_14a}\n\n"
            "Mit freundlichen Gruessen\nNetzanschluss-Service"
        )
    elif overall == "NETZPRUEFUNG_NOETIG":
        reasons = "\n".join(f"- {w}" for w in warnings)
        draft = (
            f"Betreff: Eingangsbestaetigung & Netzvertraeglichkeitspruefung ({device_type}, {effective_kw:.1f} kW) - {street}\n\n"
            f"Guten Tag {applicant},\n"
            "Ihre Unterlagen sind vollstaendig eingegangen. Aufgrund folgender technischer Punkte wird Ihr Antrag "
            f"nun an unsere Netzplanung zur Netzvertraeglichkeitspruefung (NVP) weitergeleitet:\n{reasons}\n\n"
            "Sie erhalten eine Rueckmeldung, sobald die Netzberechnung abgeschlossen ist.\n"
            "Mit freundlichen Gruessen\nNetzanschluss-Service"
        )
    else:
        all_pts = blockers + [w for w in warnings if w not in blockers]
        reasons = "\n".join(f"- {b}" for b in all_pts)
        draft = (
            f"Betreff: Nachforderung zu Ihrem Netzanschlussantrag ({device_type}) - {street}\n\n"
            f"Guten Tag {applicant},\n"
            "bei der Vorpruefung Ihrer eingereichten Unterlagen sind folgende Punkte aufgefallen, die vor der "
            f"Freigabe geklaert bzw. nachgereicht werden muessen:\n{reasons}\n\n"
            "Bitte reichen Sie die korrigierten Unterlagen ueber das Kundenportal nach.\n"
            "Mit freundlichen Gruessen\nNetzanschluss-Service"
        )

    bis_ticket = {
        "module": "Lovion CONSUMER (Prototype)",
        "decision": overall,
        "routing_target": routing,
        "applicant": applicant,
        "street": street,
        "malo_id": malo_res["provided"],
        "malo_valid": malo_res["valid"],
        "device_type": device_type,
        "effective_power_kw": effective_kw,
        "enwg_14a_controllable": enwg_14a_applies,
        "requires_nvp": requires_nvp,
        "fuse_utilization_pct": load_res["utilization_pct"],
        "blocker_count": len(blockers),
        "warning_count": len(warnings),
    }

    return {
        "overall_status": overall,
        "routing": routing,
        "checks": checks,
        "blockers": blockers,
        "warnings": warnings,
        "malo_validation": malo_res,
        "load_balance": load_res,
        "enwg_14a_applies": enwg_14a_applies,
        "requires_nvp": requires_nvp,
        "draft_message": draft,
        "bis_ticket": bis_ticket,
    }
