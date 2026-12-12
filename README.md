# AnschlussCheck-AI: Echte KI-Pruefung eingehender Netzanschlussantraege (Lovion CONSUMER Use Case)

Eine lokal lauffaehige, **nicht simulierte** KI-Anwendung fuer eine konkrete Kernaufgabe bei Energie- und Netzbetreibern (**Pruefung eingehender PDF-Netzanschlussantraege** fuer Wallbox, Waermepumpe und PV-Anlagen, analog zu *Lovion CONSUMER* / *WORKFLOW* bei der ITS Gruppe).

Das Projekt kombiniert ein **echtes, lokal in PyTorch trainiertes Dual-Branch CNN** (`117.269` Parameter, On-Premise CPU-Inferenz in ~1-3 ms/Seite, keine Cloud-API) mit echter **PDF-Extraktion (`pypdf`)** und **deterministischer deutscher Energiewirtschafts-Fachlogik** (offizielle BDEW MaLo-ID-Pruefziffer, §14a EnWG, NAV §19 / VDE-AR-N 4100, 3-phasige Hausanschluss-Leistungsbilanz).

Ausfuehrliches Loesungskonzept inkl. 3-Minuten-Demo-Leitfaden: **[docs/LOESUNGSKONZEPT_CONSUMER.md](docs/LOESUNGSKONZEPT_CONSUMER.md)**.

![AnschlussCheck-AI Live PDF-Antragspruefer (PyTorch CNN + VDE/§14a/BDEW)](docs/screenshot_consumer.png)

---

## Auf einen Blick: Die 3 Kernfragen

1. **Aufgabe & Normalablauf (heute):** Kunden und Elektrofachbetriebe reichen taeglich PDF-Pakete (Antragsformular, Lageplan, Hersteller-Datenblatt) fuer Wallboxen, Waermepumpen und PV-Anlagen ein. Sachbearbeiter pruefen jede Seite von Hand: Ist wirklich ein Lageplan dabei (oder nur ein Handyfoto)? Ist unterschrieben? Stimmt die MaLo-ID? Passen kW-Angaben in Antrag und Datenblatt zusammen? Reicht die Hausanschlusssicherung?
2. **Was wir hier echt implementieren:**
   - **Echtes PyTorch Dual-Branch CNN (`src/vision_model.py`):** Branch 1 (96x96 Global) klassifiziert jede echte PDF-Seite (`Antragsformular`, `Lageplan`, `Datenblatt`, `Ungueltig/Foto/Leer`). Branch 2 (dedizierte 48x96 Signatur-ROI der unteren Seitenhaelfte) erkennt handschriftliche Unterschriften und Fachbetriebs-Stempel.
   - **Bachelorarbeit-Transfer (`src/train_vision.py`):** Reproduzierbares 3-Stufen-Experiment (*Few-Shot Baseline* -> *+ Synthetic Data Augmentation* -> *+ Self-Training mit Pseudo-Labels*) auf 120 ungesehenen, stark verrauschten/gedrehten Test-Scans.
   - **Echte deutsche Netzbetreiber-Regeln (`src/rules_engine.py`):** Offizielle 11-stellige **BDEW MaLo-ID-Pruefziffer** (Lok-und-Waggon-Verfahren), Dokument-Konsistenzpruefung (z. B. `11 kW` im Antrag vs. `22 kW` im Datenblatt), **§14a EnWG** (`> 4,2 kW`), **NAV §19** (`Wallbox > 11 kW` -> NVP), 3-phasige **Hausanschluss-Leistungsbilanz** (`3x35A / 3x50A / 3x63A`), automatischer Bescheid/Nachforderung und BIS-Ticket-JSON.
   - **Live PDF- & Bild-Upload (`src/server.py`, `web/index.html`):** 5 echte generierte Beispiel-PDFs (`data/sample_pdfs/`, direkt im Browser oeffenbar) plus Drag-&-Drop fuer eigene PDFs/PNGs.
3. **Was die echten Messwerte zeigen:** Selbst ein voll auskonvergiertes Few-Shot-Modell (24 saubere Seiten, 55 Epochen) verfehlt auf verrauschten Scans fast 10 % der Seiten (`90,8 %` Accuracy, `76,7 %` Recall auf Formularen). Erst **Synthetic Data + Self-Training mit Pseudo-Labels** heben Dokument- und Signatur-Erkennung auf **100,0 %** (bei `< 2 ms` CPU-Inferenz pro Seite).

---

## Empirische PyTorch-Ergebnisse (120 ungesehene Heavy-Scans)

| Trainingsstufe (`DocVisionNet`, 117.269 Parameter, CPU) | Train-Seiten | Pseudo-Labels | Doc-Accuracy | Macro-F1 | Signatur-ROI Acc | Train-Zeit (CPU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stufe 1: Few-Shot Baseline (24 saubere Seiten, 55 Epochen) | 24 | 0 | 90,8 % | 91,1 % | 93,3 % | 4,5 s |
| Stufe 2: + Synthetic Data Augmentation | 264 | 0 | 100,0 % | 100,0 % | 86,7 % | 10,9 s |
| **Stufe 3: + Self-Training mit Pseudo-Labels (>= 0,85)** | **504** | **240** | **100,0 %** | **100,0 %** | **100,0 %** | **17,5 s** |

---

## Die 5 echten Beispiel-PDFs (`data/sample_pdfs/`)

1. `ANT-01_Wallbox_11kW_OK.pdf` -> Alle 3 Dokumente + Unterschrift + gueltige MaLo-ID `41373559241` -> **`FREIGEGEBEN`** (inkl. §14a-EnWG-Hinweis)
2. `ANT-02_Wallbox_Widerspruch_11vs22kW.pdf` -> Antrag sagt `11,0 kW`, Datenblatt sagt `22,0 kW` -> **`NACHFORDERUNG`** (Dokument-Widerspruch erkannt)
3. `ANT-03_Foto_statt_Lageplan_Ohne_Unterschrift.pdf` -> PyTorch-CNN erkennt Garagenfoto auf Seite 2 als `ungueltig` + fehlende Unterschrift auf Seite 1 -> **`NACHFORDERUNG`**
4. `ANT-04_MaLo_Fehler_und_Ueberlast_3x35A.pdf` -> BDEW-Pruefziffer falsch (`41373559249` statt `...1`) + Ueberlast an `3x35A` (`28 kW > 24,2 kVA`) -> **`NACHFORDERUNG`**
5. `ANT-05_Wallbox_22kW_Genehmigungspflicht.pdf` -> Unterlagen vollstaendig, aber `22 kW > 11 kW` (NAV §19) -> automatisches Routing **`NETZPRUEFUNG_NOETIG`** (Netzplanung / NVP)

---

## Schnellstart (lokal auf CPU)

```powershell
# 1. Echtes PyTorch 3-Stufen-Experiment + 5 Beispiel-PDFs erzeugen (ca. 35 Sek. auf CPU)
python -m src.train_vision

# 2. Alle 7 Unit- & Integrations-Tests ausfuehren (prueft echte PDFs + PyTorch + BDEW + VDE)
python -m unittest discover -s tests -v

# 3. Lokale Web-App starten -> http://127.0.0.1:8001
python -m src.server
```
