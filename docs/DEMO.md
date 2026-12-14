# Live-Demo (Vorgabe 3.3)

Ziel: eine Vorhersage über den Service und die Ausgabe des Drift-Checks zeigen. Dauer rund 4 Minuten,
alles lokal, ohne Internet (Daten und Modell vorher mit `uv run python src/download.py` und `uv run dvc repro`
erzeugen, am Vortag einmal komplett durchspielen). Alle Befehle in PowerShell im Repo-Ordner.

Beispiel ist ein echtes Inserat: **Mercedes-Benz C 300 T-Modell**, Erstzulassung 2018, 89 222 km, 190 kW, Benzin,
Automatik, Kombi (`EstateCar`), alle 30 Ausstattungsmerkmale, Angebotspreis 26 888 €. Die Anfrage liegt in
[`demo_c300.json`](demo_c300.json).

## 1. Service starten (Terminal 1)

```powershell
uv run uvicorn app:app --app-dir src
```

Erwartet: `Uvicorn running on http://127.0.0.1:8000`. Alternativ `docker compose up --build` (Image vorher bauen).

## 2. Health-Check (Terminal 2)

```powershell
curl.exe http://localhost:8000/health
```

Erwartet: `{"status":"ok"}`

## 3. Vorhersage über das Formular

Browser: http://localhost:8000/ — Marke `Mercedes-Benz`, Modell `C 300`, 2018, 89222 km, 190 kW, Benzin,
Automatik, EstateCar, alle Ausstattungen anhaken, Angebotspreis 26888, „Preis schätzen“.

Erwartet:

```text
Schätzung: 26.197,51 €
Preisband (nominal 80%): 24.065,69–26.893,39 €
Angebot: im_preisband, 2.64% gegenüber der Schätzung.
Einflussreiche Merkmale: Leistung erhöht, Marke erhöht, Modell senkt den Modellpreis
```

Dazu sagen: Hinweis „KI-gestützte Schätzung“ oben (Art. 50 EU AI Act), Preisband ist Orientierung
(Testabdeckung 69,94 % statt nominal 80 %).

## 4. Dieselbe Vorhersage per API

```powershell
curl.exe -s -X POST http://localhost:8000/estimate -H "Content-Type: application/json" --data-binary "@docs/demo_c300.json"
```

Erwartet: `"estimated_price_eur":26197.51`, `"status":"im_preisband"`, also derselbe Wert wie im Formular.
Die Anfrage steht danach in `logs/requests.jsonl` (Grundlage für den Residual-Drift im Betrieb).

## 5. Drift-Check

```powershell
uv run python src/drift_check.py
```

Erwartet (Kontrolle: Testsplit gegen Train, Exit-Code 0):

```text
Eingaben: kein Drift (alle Merkmale PSI <= 0.2)
Preise (10999 Zeilen mit Preis): MAE 3135 EUR, MAPE 14.9 % (Test: 14.9 %), mittlere Abweichung +0.4 %
Preise: kein Residual-Drift (MAPE ist das 1.00-Fache des Testfehlers, Schwelle 1.5; ...)
```

```powershell
uv run python src/drift_check.py --szenario elektro --out reports/drift_elektro.json
```

Erwartet (simuliert, nur Elektroautos, Exit-Code 1):

```text
fuel_type                   10.431  DRIFT
Eingaben: DRIFT bei 7 von 7 Merkmalen (Schwelle PSI > 0.2): ...
Preise (588 Zeilen mit Preis): MAE 4239 EUR, MAPE 12.2 % (Test: 14.9 %), mittlere Abweichung -0.8 %
Preise: kein Residual-Drift ...
```

Botschaft: Eingabe-Drift ist ein Frühwarnsignal, kein Beweis für schlechtere Preise.

Optional, nur wenn `data/raw/autoscout24_dataset_20251108.csv` (Plan-B-Datensatz, 548 MB) auf dem Demo-Laptop liegt:

```powershell
uv run python src/drift_check.py --extern --out reports/drift_extern.json
```

Erwartet laut `reports/drift_extern.json`: Drift bei 7 von 7 Merkmalen (`make` PSI 5,08), MAPE 16,1 %, mittlere
Abweichung +9,6 %, Preisstatus „beobachten“ (knapp unter der Schwelle von 10 %). Liegt die Datei nicht vor,
stattdessen `reports/drift_extern.json` zeigen.

## Fallback

Fällt die Live-Demo aus, den abgegebenen Screencast `G2_Demo.mp4` (höchstens 2 Minuten) abspielen; er zeigt
Schritte 3 bis 5. Die Datei lokal auf dem Demo-Laptop und auf einem USB-Stick bereithalten, nicht nur in Teams.

## Checkliste vor dem Termin

- Laptop am Beamer getestet, Service läuft, Browser-Tab mit http://localhost:8000/ offen.
- Zwei Terminals vorbereitet, Schriftgröße groß.
- Exit-Codes erklären können: 0 kein Drift, 1 Drift, 2 zu wenig Daten.
