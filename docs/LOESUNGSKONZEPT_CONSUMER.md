# Lösungskonzept & Demo-Leitfaden: AnschlussCheck-AI (Lovion CONSUMER Use Case)

**Autor:** Okan Yakin (B.Sc. Informatik, TU Dortmund)  
**Reale ITS-/Lovion-Aufgabe:** Automatisierte KI-Vorprüfung eingehender Netzanschlussanträge (Wallbox, Wärmepumpe, PV-Anlage) für Verteilnetzbetreiber

---

## 1. Warum genau diese Aufgabe für die ITS Gruppe?

Auf der Produktseite von **Lovion** beschreibt die ITS Gruppe für das Modul **Lovion CONSUMER** genau dieses reale Alltagsproblem deutscher Stadtwerke:
- Eingehende Netzanschlussanträge müssen auf Vollständigkeit (z. B. fehlt der Lageplan oder wurde etwas Falsches hochgeladen?), Unterschrift und widerspruchsfreie Leistungsangaben geprüft werden.
- Durch die Energiewende (Wallboxen, Wärmepumpen, PV-Anlagen, §14a EnWG) ist das Antragsvolumen bei Netzbetreibern stark gestiegen.
- **Unterschied zu einer reinen Demo:** In `AnschlussCheck-AI` ist keine KI-Stufe gemockt. Es werden **echte PDF-Dateien** eingelesen (`pypdf`), durch ein **echtes, lokal in PyTorch trainiertes Dual-Branch-CNN** gejagt (`models/doc_vision_net.pt`, ~117k Parameter) und anschließend von **echten deutschen Branchenregeln** (BDEW MaLo-ID-Prüfziffer, VDE-AR-N 4100 / NAV §19, §14a EnWG, 3-phasige Leistungsbilanz) geprüft.

---

## 2. Technische Architektur & Forschungstransfer

### A) Dual-Branch Computer Vision (`src/vision_model.py`)
Ein einfaches globales Resizing (`96x96`) reicht für die Dokumentklasse (Antrag vs. Lageplan vs. Datenblatt vs. Foto), quetscht aber dünne handschriftliche Unterschriften am unteren Seitenrand stark zusammen.  
Deshalb trennt `DocVisionNet` die Aufgabe in zwei Zweige:
1. **Global-Branch (`96x96` RGB):** Klassifiziert den Dokumenttyp über 3 Conv-BN-ReLU-MaxPool-Blöcke mit `AdaptiveAvgPool2d((3,3))` (erhält Kopf-, Mittel- und Fußbereich).
2. **Signatur-ROI-Branch (untere 28 % der Seite -> `48x96` RGB):** Prüft gezielt das Unterschrifts- und Stempelfeld mit höherer vertikaler Auflösung.

### B) Transfer meiner Bachelorarbeit: Synthetic Data & Self-Training (`src/train_vision.py`)
Auf einem strikt getrennten Test-Set aus **120 ungesehenen Heavy-Scans** (starkes Rauschen, +/-8° Rotation, Kontrastverlust):
- **Stufe 1 (24 saubere Seiten, 55 Epochen voll auskonvergiert):** `90,8 %` Doc-Accuracy (`76,7 %` Recall auf Formularen -> 7 echte Anträge fälschlich als ungültig abgelehnt!), `93,3 %` Signatur-Accuracy.
- **Stufe 2 (+ 240 synthetische Scans):** `100,0 %` Doc-Accuracy, aber `86,7 %` Signatur-Accuracy auf stark verrauschten Scans (feine Striche leiden unter Domain-Shift).
- **Stufe 3 (+ Self-Training auf 240 ungelabelten Heavy-Scans, Pseudo-Label-Schwelle >= 0,85):** **`100,0 %` Doc-Accuracy** UND **`100,0 %` Signatur-Accuracy**!

### C) Deterministischer Fach-Guardrail (`src/rules_engine.py`)
Kein neuronales Netz trifft stille Freigaben über Grenzwerte:
- **Offizielle BDEW MaLo-ID-Prüfziffer** (Lok-und-Waggon-Algorithmus auf Stellen 1-10 -> Ziffer 11).
- **Dokument-Konsistenz:** Vergleicht die extrahierte Leistung aus dem `Antragsformular` getrennt gegen die Leistung aus dem `Datenblatt` (deckt `11 kW` vs. `22 kW` sofort auf).
- **Regulatorik:** §14a EnWG (`> 4,2 kW` steuerbar), NAV §19 (`Wallbox > 11 kW` -> Genehmigung + NVP), 3-phasige Hausanschluss-Sicherung (`S = sqrt(3) * 400 V * I`).

---

## 3. 3-Minuten-Live-Demo (für dein Gespräch)

Starte `python -m src.server` und öffne `http://127.0.0.1:8001`:
1. **Start auf Fall 3 (`Foto statt Lageplan + ohne Unterschrift`):** Zeige die 3 echten PDF-Seiten. Das echte PyTorch-CNN erkennt auf Seite 2 sofort das Garagenfoto als `Ungültig` (rot) und auf Seite 1 im Signatur-ROI, dass die Unterschrift fehlt -> fertige Nachforderung steht bereit.
2. **Klick auf Fall 2 (`11 kW vs. 22 kW`):** Zeige, wie alle 3 Dokumente ok sind, aber die Fachlogik den Widerspruch zwischen Antragsformular (`11,0 kW`) und Hersteller-Datenblatt (`22,0 kW`) abfängt. Optional kurz auf `Original-PDF öffnen` klicken, damit man sieht, dass es eine echte PDF-Datei ist!
3. **Klick auf Fall 4 (`MaLo-Fehler + 3x35A Überlast`) & Fall 1 (`Alles OK`):** Zeige die echte BDEW-Prüfziffer-Prüfung, den roten Leistungsbilanz-Balken (`115,7 %`) und den grünen Freigabebescheid inkl. §14a-EnWG-Hinweis.
4. **Tab 2 (`Echtes PyTorch-ML-Labor`):** Zeige die echte 3-Stufen-Tabelle (`90,8 % -> 100 %`, Signatur `86,7 % -> 100 %` durch Self-Training), die Confusion Matrix und die echten verrauschten Test-Scans (CPU-Inferenz `< 2 ms/Seite`, 0 Cloud-Calls).
5. **Tab 3 (`MaLo-ID, Lastrechner & BIS`):** Einmal auf `Zahlendreher testen` klicken und das generierte Lovion-CONSUMER-BIS-JSON zeigen.
