# Gebrauchtwagen-Preisradar

Capstone Projekt WINF23, **Gruppe 2:** Kenan Kusu, Jakob Czolbe, Artur Hein, Dominik Mioska.

**Problem:** Wer einen Gebrauchtwagen kauft oder als kleiner Händler ankauft, kann schwer einschätzen, ob ein
Inseratspreis fair ist; Vergleichsrecherche kostet Zeit und bleibt subjektiv. Der Preisradar schätzt aus den
Fahrzeugmerkmalen eines deutschen Inserats (Marke, Modell, Baujahr, km, Leistung, Ausstattung) den Marktpreis mit
einem LightGBM-Modell, trainiert auf 51 251 bereinigten Inseraten (Oktober 2026). Heraus kommen ein Schätzpreis mit
Preisband (10./90.-Quantil) und, wenn ein Angebotspreis angegeben ist, die Einordnung als unterbewertet, im Preisband
oder überbewertet.
Ein Drift-Check meldet, wenn sich Eingaben oder Preisfehler gegenüber dem Training verschieben.

Stand: **finale Abgabe** (versionierte Daten, reproduzierbare DVC-Pipeline, Baseline und ML-Modelle, FastAPI-Service,
Drift-Check, SHAP, Fairness-Analyse, Model Card und EU-AI-Act-Einordnung).

## Start (höchstens 3 Befehle)

Mit Docker (baut Daten und Modell reproduzierbar im Container, erster Build dauert einige Minuten):

```powershell
docker compose up --build
```

Ohne Docker (Voraussetzung: [uv](https://docs.astral.sh/uv/); `uv run` legt die Umgebung aus `uv.lock` selbst an):

```powershell
uv run python src/download.py
uv run dvc repro
uv run uvicorn app:app --app-dir src
```

Danach: Formular unter http://localhost:8000/, API-Doku unter http://localhost:8000/docs,
Drift-Check mit `uv run python src/drift_check.py`. Ablauf der Live-Demo: [`docs/DEMO.md`](docs/DEMO.md).

## Ordnerstruktur

| Ordner | Inhalt |
|--------|--------|
| `src/` | Pipeline-Stufen (`prepare.py` bis `train_lgbm.py`), Service (`app.py`, `service.py`, `index.html`), `drift_check.py`, `explain.py`, `fairness.py` |
| `tests/` | pytest-Tests für Pipeline, Service und Drift-Check |
| `data/` | nur DVC-Zeiger in Git; Rohdaten per `src/download.py`, Zwischenstände erzeugt `dvc repro` |
| `models/` | trainierte Modelle (DVC-Outputs, nicht in Git) |
| `reports/` | Metriken, Drift-, SHAP- und Fairness-Ergebnisse der Läufe |
| `docs/` | Model Card (PDF/DOCX und Build-Skripte), EU-AI-Act-Prüfung, Demo-Ablauf |
| `notebooks/` | EDA (`00_eda.ipynb`) |

## Daten und Lizenz

- **Quelle:** [European Used Car Market Dataset (100k Listings)](https://www.kaggle.com/datasets/automarketapicom/european-used-car-market-dataset-100k-listings)
  von **AUTOMARKETAPI.COM**, Snapshot Oktober 2026, Inserate von mobile.de und AutoScout24.
- **Lizenz:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Namensnennung: AUTOMARKETAPI.COM.
  Nur nicht-kommerzielle Nutzung, Weitergabe abgeleiteter Daten unter gleicher Lizenz. Wir verändern die Daten (Filter, Bereinigung).
- Geprüft: 100 000 Zeilen, 23 Spalten, 12 030 222 Bytes. Alle erwarteten Spaltennamen stimmen, keine Umbenennung nötig
  (Zuordnung steht in `params.yaml` unter `columns`).
- Rohdaten liegen **nie in Git**, nur im DVC-Remote.

## Reproduktion

Voraussetzung: [uv](https://docs.astral.sh/uv/). Alle Befehle im Repo-Ordner.

```powershell
uv sync
```

**Standardweg (ohne Konto, für Team und Dozent):** Rohdaten öffentlich von Kaggle laden, dann alles neu berechnen.
DVC prüft dabei den Hash der Rohdaten gegen `data/raw/*.dvc`, alle arbeiten also mit exakt derselben Datei.
Der feste Seed und die versionierte DVC-Pipeline machen die Berechnung reproduzierbar; die erzeugten Metriken
werden in `reports/` abgelegt.

```powershell
uv run python src/download.py
```

```powershell
uv run dvc repro
```

Ein `uv run dvc pull` funktioniert nur auf dem Rechner, auf dem das lokale DVC-Remote liegt (Ordner `dvc-remote`
zwei Ebenen über `.dvc/`). Ein gemeinsames Remote gibt es nicht, deshalb ist der Download-Weg der Standard.
Meldet `dvc repro`, dass sich `data/raw` geändert hat, hat Kaggle die Datei verändert, dann bitte melden.

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"; uv run mlflow ui --backend-store-uri ./mlruns
```

```powershell
uv run pytest
```

**Schnellstart (Docker baut reproduzierbar Daten und Modell; erster Build dauert einige Minuten):**

```powershell
docker compose up --build -d
```

```powershell
curl.exe http://localhost:8000/health
```

```powershell
curl.exe --fail --silent --show-error --% -X POST http://localhost:8000/estimate -H "Content-Type: application/json" -d "{\"make\":\"BMW\",\"model\":\"320\",\"first_registration_year\":2018,\"mileage_km\":80000,\"asking_price_eur\":10000}"
```

Die Beispielanfrage liefert auch ohne `asking_price_eur` eine Preisschätzung; dann ist `valuation` null. Mit Angebotspreis
enthält `valuation` Abweichung und Einordnung zum Preisband. `/options` liefert Trainingswerte, `/` stellt ein einfaches
Formular bereit, `/docs` die interaktive API-Dokumentation. Anfrage-Eingaben, HTTP-Status und Laufzeit werden als
JSON-Zeilen unter `logs/requests.jsonl` protokolliert. `.env.example` dokumentiert die konfigurierbare Log-Datei;
eine lokale `.env` wird nicht eingecheckt.

Stoppen:

```powershell
docker compose down
```

```powershell
uv run dvc metrics show
```

Hinweise: Der Download und die vollständige Pipeline brauchen je nach Rechner einige Minuten.
`mlruns/` ist lokal; nach eigenem `dvc repro` entstehen eigene Run-IDs.
Auf **Windows on ARM** gibt es nicht für alle Pakete native Wheels, dort x64-Python verwenden:
`uv sync --python cpython-3.12-windows-x86_64-none`.

## Pipeline (`dvc.yaml`)

| # | Stage | Inhalt | Output |
|---|-------|--------|--------|
| 1 | `prepare` | DE-Filter, Plausibilität, Textreparatur, `equipment` vereinheitlichen | `data/prepared` (**nicht** gecacht und nicht im Remote) |
| 2 | `dedup` | exakte Dubletten, `group_id`, Verkäuferdaten löschen | `data/dedup`, `reports/dedup_report.json` |
| 3 | `split` | `GroupShuffleSplit` nach `group_id`, 70/15/15 | `data/split` |
| 4 | `features` | abgeleitete Merkmale, Top-30-Ausstattungen (nur aus Train) | `data/features` |
| 5 | `train_baseline` | Mittelwert je (Marke, Modell, Baujahr), Fallback | `reports/baseline` |
| 6 | `train_lgbm` | LightGBM mit Early Stopping und 10./90.-Quantilmodellen | `reports/lgbm`, `models/lgbm_quantiles.joblib` |
| 7 | `train_rf` | Random Forest zum Vergleich | `reports/rf` |
| 8 | `leak_check` | LightGBM auf zeilenweisem Split ohne Dedup | `reports/leak_check.json` |

Alle Grenzen, Spaltennamen, Anteile und Hyperparameter stehen in `params.yaml`, Seed 42.
EDA: [`notebooks/00_eda.ipynb`](notebooks/00_eda.ipynb).

## Bereinigungsregeln

- Nur `seller_country == "DE"`.
- Preis 500 bis 200 000 €, Baujahr 1996 bis 2026, Kilometerstand 0 bis 500 000.
- `power_kw` unter 10 gilt als fehlend.
- Texte mit `ftfy` repariert (inkl. HTML-Entities), `SEAT` → `Seat`.
- `fuel_type` (Klartext, Sortennamen, AutoScout24-Codes) auf wenige Klassen abgebildet (`prepare.fuel_rules`).
- `equipment`: beide Portalformate (Liste bzw. `{Kategorie: Liste}`) zu einer Liste; wenige Synonyme vereinheitlicht;
  Scraping-Fehler (Tabellen-Labels und Händlertext statt Ausstattung) als leer markiert.

## Datenschutz (DSGVO, Datenminimierung)

`seller_name`, `seller_zip`, `seller_city`, `id`, `main_image_url` und `version` (Verkäufer-Freitext) werden in der Stage
`dedup` gelöscht, direkt nachdem die PLZ für Schlüssel und `group_id` genutzt wurde. Ab `data/dedup` gibt es sie nicht mehr.

Einschränkung: Die **Rohdatei** (und lokal `data/prepared`) enthält diese Spalten weiterhin. Das lokale DVC-Remote enthält
die Rohdatei, es darf deshalb nicht öffentlich geteilt werden.

## Ergebnisse

Die Werte stammen aus dem DVC-Lauf vom 10.12.2026 nach Einführung der 10./90.-Quantilmodelle.

Zielgröße `price_eur`. Modellwahl und Early Stopping nur über Train und Kalibrierung; Test je Lauf einmal ausgewertet.

| Modell | Test MAE (€) | Test MAPE (%) | Test MedAE (€) | Kalib. MAE (€) | MLflow-Run-ID |
|--------|-------------:|--------------:|---------------:|---------------:|---------------|
| Baseline | 5 026,78 | 30,18 | 2 630,50 | 4 863,37 | `0881cf98c21240cb89d48cde550d5f68` |
| Random Forest | 3 856,77 | 17,89 | 1 813,77 | 3 713,98 | `19b91d38ef73486e9ed1e54aba149a8a` |
| LightGBM | **3 134,91** | **14,95** | **1 596,21** | 3 045,31 | `16b3b72cf31b448d9d431a7931fde81e` |

LightGBM senkt die MAE gegenüber der Baseline um rund 37 %. Fehler je Marke und Karosserieform:
`reports/<modell>/mae_make.csv` und `mae_body_type.csv`.

| Datenstand | Zeilen |
|------------|-------:|
| roh | 100 000 |
| nur DE | 76 972 |
| nach Plausibilität | 75 155 |
| nach Dedup (Quote 2,41 %) | 73 347 |
| Train / Kalibrierung / Test | 51 251 / 11 097 / 10 999 |

### Leak-Check

| LightGBM | Test MAE (€) | MAPE (%) |
|----------|-------------:|---------:|
| mit Leck (zeilenweiser Split, ohne Dedup) | 2 914,97 | 13,95 |
| sauber (Dedup + gruppierter Split) | 3 134,91 | 14,95 |

Der undichte Aufbau sieht um 219,94 € (rund 7 %) besser aus, als er ist. Dort haben 10,3 % der Testzeilen einen Zwilling
(gleicher Gruppenschlüssel) im Training. Es ist **ein** Seed und die Testmengen unterscheiden sich, die Differenz ist also eine
Größenordnung, kein exakter Wert.

Das Preisband wird durch das 10. und 90. Preisquantil gebildet und ist damit nominal ein zentrales 80-%-Intervall.
Im zurückgehaltenen Test deckt es 69,94 % der Zeilen bzw. 69,08 % der vollständigen Gruppen ab; die mittlere
Breite beträgt 8 319,28 €. Die empirische Abdeckung liegt also unter dem nominalen Wert. Das Preisband ist deshalb
eine Orientierung, keine Garantie. Die Messwerte stehen in `reports/lgbm/metrics.json`.

**Restrisiko im sauberen Split:** Bei 8,4 % der Testzeilen liegt ein Inserat mit gleicher Marke, Modell, km und Baujahr, aber
anderer bzw. fehlender PLZ im Training. mobile.de-Zeilen haben zu 98,8 % keine PLZ, portalübergreifende Zwillinge werden über
den PLZ-Schlüssel daher nicht erkannt. Ein Teil davon sind echte verschiedene Fahrzeuge (z. B. Neuwagen).

## Entscheidungen

- **Baujahr ab 1996:** Der Medianpreis erreicht bei 2001–2005 sein Minimum und steigt davor wieder (Liebhaber-/Oldtimermarkt).
  1996 entspricht höchstens 30 Jahren Alter.
- **km bis 500 000:** nur 43 DE-Inserate liegen darüber, vermutlich meist Tippfehler.
- **Dedup-Schlüssel wie vorgegeben**, auch bei leerer PLZ. Von 1 808 entfernten Zeilen hatten 1 171 keine PLZ; darunter können
  baugleiche, aber verschiedene Händlerfahrzeuge sein. Wir nehmen das lieber in Kauf als Leakage.
- **Baseline je (Marke, Modell, Baujahr)** statt nur Modellname, weil z. B. „Andere“ bei vielen Marken vorkommt.
  Fallback: Modell → Marke → global.
- **Zielgröße logarithmiert** (LightGBM und RF): Preise sind stark rechtsschief, Abweichungen wirken relativ. Vorab festgelegt, nicht auf Test verglichen.
- **Leistung als `power_kw`**; `power_hp` ist redundant.
- **`price_evaluation` ist nie Feature** (aus dem Preis abgeleitet), bleibt als Vergleichsmaßstab neben den Features erhalten.
- **Top-30-Ausstattungen** nur auf Train bestimmt, dazu `equipment_known` (Ausstattung überhaupt angegeben).
  Im allgemeinen Feature-Transform werden unbekannte Werte zu „fehlend“; der Service weist nicht trainierte
  Marke-/Modell-Kombinationen ausdrücklich zurück.
- **Synonymliste für `equipment`:** Die Portale benennen Gleiches verschieden; sonst würden die One-Hots vor allem das Portal kodieren.
- **Random Forest:** 150 Bäume, `max_samples` 0,8, 4 Kerne; Kategorien ordinal kodiert.
- **`data/prepared` mit `cache: false`**, damit die Verkäuferspalten nicht in DVC-Cache und Remote landen (`dvc repro` erzeugt es neu).
- **MLflow-Datei-Store `./mlruns`** wie gewünscht; MLflow 3 verlangt dafür `MLFLOW_ALLOW_FILE_STORE=true` (setzt der Code selbst).
- **Python 3.12** (erfüllt 3.11+), Versionen über `uv.lock` fixiert.
- **Keine Stichprobe nötig:** alles läuft auf den vollen Daten.
- **Zu den „kaputten Umlauten“:** Echte Zeichenfehler sind selten (v. a. `version`, dazu `&amp;` in `equipment`).
  Die auffälligen `ä` sind normale JSON-Escapes.

## Deployment

`src/app.py` stellt die FastAPI-Anwendung als ASGI-Einstieg bereit; die Service-Logik liegt in `src/service.py`.
Der Service lädt das trainierte LightGBM-Modell, die Feature-Spezifikation und die beiden Quantilmodelle. Das
10./90.-Quantilband wird im zurückgehaltenen Test evaluiert; dieser Testsplit wird weder fürs Training noch für
Early Stopping verwendet. Die API weist den nominalen Intervallanteil aus; die gemessene Testabdeckung ist niedriger
und wird oben offengelegt. Die Grenzen werden zur Laufzeit bei Bedarf sortiert, falls sich die Quantilvorhersagen
kreuzen. `/options` stellt Trainingswerte für die Formularauswahl bereit. Ungültige Eingaben und unbekannte
Marken-/Modellkombinationen werden mit HTTP 422 abgewiesen. Unbekannte optionale Kategorien werden als fehlend
behandelt und im Antwortfeld `warnings` genannt; Ausstattung außerhalb der Top-30 wird ebenfalls ausgewiesen.
Der Angebotspreis ist optional. Jede Anfrage wird ohne Verkäuferdaten für Monitoring protokolliert. Die API-Tests
liegen in `tests/test_service.py` und laufen mit `uv run pytest`.

Die Live-Demo sollte echte Inserate mit explizit eingegebenem Angebotspreis vergleichen. Sie ist eine
Entscheidungshilfe, keine Kaufempfehlung oder Garantie.

## Explainability (SHAP)

Nach `uv run dvc repro` erzeugt `uv run python src/explain.py` mit `shap.TreeExplainer` eine globale SHAP-Summary auf einer reproduzierbaren Stichprobe des Testsets und Waterfall-Erklaerungen fuer zwei Testfahrzeuge mit Modellpreisen nahe 18.000 und 10.000 Euro. Die Grafiken und Beispieldaten liegen unter `reports/shap_summary.png`, `reports/shap_importance_bar.png`, `reports/shap_example_1.png`, `reports/shap_example_2.png`, `reports/shap_importance.csv` und `reports/shap_examples.json`. Die globale Uebersicht verwendet standardmaessig 2.000 Testzeilen; `--sample-size` und `--seed` steuern die Auswahl.

Das Modell wurde auf `log(price_eur)` trainiert. SHAP-Beitraege addieren sich daher auf der Log-Preisskala; einzelne Beitraege sind keine Euro-Betraege. Die Importance-Grafik zeigt den mittleren absoluten Beitrag pro Merkmal, die vollstaendige Rangliste steht in der CSV.

Erstzulassungsjahr und Fahrzeugalter sind korreliert; SHAP verteilt Wichtigkeit daher auf beide Merkmale.

## Fairness-Fehleranalyse

Nach `uv run dvc repro` erzeugt `uv run python src/fairness.py` Fehlerkennzahlen des finalen LightGBM-Modells auf dem zurueckgehaltenen Testsplit, gruppiert nach Marke, Kraftstoff, Karosserie, Portal und tatsaechlichem Preissegment. `reports/fairness/lgbm_group_metrics.csv` enthaelt Fallzahl, MAE, MedAE, 90.-Perzentil des absoluten Fehlers, MAPE und mittlere vorzeichenbehaftete Abweichung. Positive Abweichung bedeutet Ueberschaetzung. `reports/fairness/summary.json` fasst Gruppen mit mindestens 30 Testfaellen zusammen; kleinere Gruppen bleiben in der CSV und werden markiert.

`reports/fairness/lgbm_portal_by_price_segment.csv` vergleicht die Portale innerhalb derselben Preisbereiche. Die Grafiken `reports/fairness/mae_by_group.png` und `reports/fairness/mape_by_group.png` zeigen den Gesamtfehler als Referenzlinie und die Fallzahl je Gruppe. Gruppen mit weniger als 30 Testfaellen sind in den Grafiken ausgeblendet.

Die Analyse beschreibt Fehlerunterschiede zwischen Fahrzeuggruppen, keine Personen-Fairness. Das Portal dient nur der Auswertung und ist kein Modellmerkmal. Die Stichprobe ist je Marke begrenzt und nicht marktrepraesentativ. MAPE daher zusammen mit MAE und Fallzahl interpretieren.

## Monitoring (Drift-Check)

Das Modell kennt den Markt vom Oktober 2026. Verschieben sich die Eingaben oder das Preisniveau, werden die
Schätzungen unzuverlässiger, ohne dass es auffällt. `src/drift_check.py` prüft deshalb zwei Dinge und meldet Drift.
Voraussetzung: `uv run dvc repro` ist gelaufen.

```powershell
uv run python src/drift_check.py
```

```powershell
uv run python src/drift_check.py --szenario elektro
```

```powershell
uv run python src/drift_check.py --extern --out reports/drift_extern.json
```

**1. Eingabe-Drift (PSI).** Je Merkmal wird die Verteilung der aktuellen Daten mit den Trainingsdaten verglichen:
Summe über alle Klassen von `(a - e) * ln(a / e)` mit den Anteilen `e` (Train) und `a` (aktuell). Zahlenmerkmale
(`mileage_km`, `first_registration_year`, `power_kw`) in 10 Klassen nach den Quantilen der Trainingsdaten, Kategorien
(`make`, `fuel_type`, `transmission`, `body_type`) nach Ausprägung; seltene Ausprägungen werden „Sonstige“, fehlende
Werte sind eine eigene Klasse. **Schwelle:** PSI > 0,2 = Drift, 0,1 bis 0,2 = beobachten (übliche Faustregel aus dem
Kreditrisiko-Monitoring, kein statistischer Test). Die Kontrolle liegt bei höchstens 0,002, die Schwelle also rund
hundertfach über dem Rauschen.

**2. Residual-Drift (Preisfehler).** Liegt zu den aktuellen Daten ein Preis vor, wird das Modell angewendet und der
Fehler mit dem Testfehler verglichen. Im Betrieb ist das bei jeder Anfrage mit `asking_price_eur` der Fall: Der Nutzer
gibt den Inseratspreis ein, das Label liegt also sofort vor und wird mitgeloggt (`--log logs/requests.jsonl`).
**Schwellen:** Alarm, wenn der MAPE über dem 1,5-Fachen des Test-MAPE liegt oder wenn das Modell im Mittel
(Median der prozentualen Abweichung) mehr als 10 % danebenliegt; ab 5 % gilt „beobachten“.
- 10 %: Bei rund 12 % Bruttoertrag je Gebrauchtwagen ist eine Schätzung, die systematisch 10 % danebenliegt, für
  einen Händler nicht mehr brauchbar. Im Test liegt die mittlere Abweichung bei +0,4 %.
- Faktor 1,5 statt knapp über 1: Geprüft werden eher auffällige Inserate (Selektions-Bias), deren Angebotspreis
  stärker vom Marktpreis abweicht als im Testsplit. Die Streuung der Anfragen ist deshalb auch ohne Drift höher.
  Der Median reagiert auf einzelne Ausreißer-Inserate kaum. Kalibrierung und Test unterscheiden sich nur um
  den Faktor 1,04 (14,39 % zu 14,95 %).

**Ausgabe:** Tabelle im Terminal und JSON (`reports/drift.json`, mit `--out` anderer Pfad). Exit-Code 0 = kein Drift,
1 = Drift (Eingaben oder Preise), 2 = zu wenig aktuelle Daten für ein Urteil (unter 200 Zeilen).

| Vergleich gegen Train | Zeilen | Eingaben (PSI) | Preise |
|-----------------------|-------:|----------------|--------|
| `kontrolle` (Testsplit) | 10 999 | kein Drift, höchstens 0,002 | MAPE 14,9 %, Abweichung +0,4 %: kein Drift |
| `elektro` (simuliert: nur Elektroautos) | 588 | Drift bei 7 von 7 (`fuel_type` 10,43) | MAPE 12,2 %, Abweichung −0,8 %: kein Drift |
| `autoscout24` (simuliert: nur ein Portal) | 3 936 | Drift bei 3 von 7 (`body_type` 5,29) | MAPE 13,5 %, Abweichung 0,0 %: kein Drift |
| `--extern` (echt: Plan-B-Datensatz, 08.11.2025) | 44 701 | Drift bei 7 von 7 (`make` 5,08) | MAPE 16,1 %, Abweichung +9,6 %: **beobachten**, knapp unter der Schwelle |

**Echter Drift-Test (`--extern`).** Der Plan-B-Datensatz aus dem Antrag („AutoScout24 Car Listings“, Celik, MIT,
Snapshot 08.11.2025, 45 611 deutsche Inserate) stammt aus einer anderen Marktphase, rund ein Jahr vor unseren
Trainingsdaten. Er liegt nicht im Repo (548 MB); nach `data/raw/autoscout24_dataset_20251108.csv` legen, das Ergebnis
unseres Laufs steht in `reports/drift_extern.json`. Spalten, Kraftstoff, Getriebe, Karosserie und die englischen
Ausstattungsnamen werden auf unsere abgebildet (`params.yaml`, Block `drift.external`; alle 30 Ausstattungsmerkmale
des Modells haben ein Gegenstück). Nach unseren Filtern (DE, keine Neuwagen, Preis, Baujahr, km) bleiben 44 701 Zeilen.

Ergebnis: Die Eingaben sind bei allen 7 Merkmalen verschoben (vor allem Markenmix und Baujahr). Das Modell schätzt
im Mittel 9,6 % zu niedrig, der MAPE steigt von 14,9 % auf 16,1 % (MAE 8 246 € bei einem deutlich teureren
Fahrzeugmix, Medianpreis rund 43 000 € statt 21 000 €). Das liegt knapp unter der Alarm-Schwelle von 10 %: Status
„beobachten“. Der Check endet wegen der Eingabe-Drift trotzdem mit Exit-Code 1.

| Vergleich (Zusatzrechnung vom 13.12.2026) | MAPE | Mittlere Abweichung |
|-------------------------------------------|-----:|--------------------:|
| Testsplit | 14,9 % | +0,4 % |
| Plan B mit übersetzter Ausstattung (Ergebnis des Skripts) | 16,1 % | +9,6 % |
| Plan B, zusätzlich Baujahr um 1 erhöht (Alter wie beim Inserat 2025) | 14,1 % | +3,5 % |
| Plan B ohne Ausstattung | 18,3 % | +13,0 % |

- **Zeitversatz (rund 6 Punkte):** Das Modell rechnet das Fahrzeugalter fest gegen `reference_year` 2026. Die Fahrzeuge
  waren beim Inserat 2025 ein Jahr jünger und entsprechend teurer. Das ist echter Drift über die Zeit und träfe das
  Modell genauso, wenn es 2027 unverändert weiterliefe. Gegenmittel: neu trainieren oder das Alter gegen das
  Anfragedatum rechnen.
- **Rest (rund 3,5 Punkte):** Preisniveau und Markenmix (vor allem Premium).
- **Ausstattung zählt:** Ohne die Übersetzung läge die Abweichung bei 13,0 % und der Alarm würde auslösen. Fehlen
  im Betrieb Ausstattungsangaben, verschlechtert das die Schätzung um mehrere Punkte.

Fazit: Der Markt selbst hat sich zwischen den beiden Zeitpunkten wenig bewegt. Stimmen Alter und Ausstattung, ist
das Modell auf den fremden Daten mit 14,1 % MAPE so genau wie auf dem eigenen Testsplit (14,9 %). Der größte Teil der
gemessenen Abweichung ist die feste Altersrechnung gegen 2026, nicht das Preisniveau. Die Zeile mit erhöhtem Baujahr
ist eine Diagnose und nicht das Ergebnis des Tests: Unverändert angewendet liegt das Modell 9,6 % zu niedrig.

Die simulierten Szenarien zeigen dagegen nur Eingabe-Drift: Bei `elektro` verschieben sich alle Merkmale, der
Preisfehler bleibt aber unauffällig. Eingabe-Drift ist ein Frühwarnsignal, kein Beweis für schlechtere Preise.
Die beiden Szenarien überlappen: 98,3 % der Elektroautos im Testsplit stammen von AutoScout24. Der `body_type`-Alarm
im Szenario `elektro` kommt deshalb vom Portal (dort fehlt `body_type` vollständig), nicht vom Antrieb.

**Grenzen:** Der Weg über das Request-Log ist nur mit künstlichen Anfragen getestet. Angebotspreise sind Wunschpreise,
keine Verkaufspreise. Bei Drift: Ursache prüfen (Markt oder Datenfehler), neuen Snapshot beschaffen und neu trainieren.
Die Tests liegen in `tests/test_drift.py`.

## Model Card und EU AI Act

Die ausgefüllte [Model Card als PDF](docs/ModelCard.pdf) und als [bearbeitbare DOCX](docs/ModelCard.docx) dokumentiert Zweck, Daten, Metriken, XAI, Fairness, Grenzen und die Prüfung nach der Verordnung (EU) 2024/1689. Die ausführlichere [EU-AI-Act-Prüfung](docs/EU_AI_Act.md) begründet die Risikoeinstufung und Art.-50-Transparenzpflicht. Der Hinweis auf die KI-gestützte Preisschätzung wird in der Demo-Oberfläche angezeigt.

Der auffällige X3-M-Fehlerfall liegt mit [SHAP-Waterfall](reports/shap_x3m_error.png) und [Falldaten](reports/shap_x3m_error.json) vor. Er stammt aus Testzeile 139: Angebot 4.990 €, Modellschätzung 50.082,08 €. Die ungewöhnliche Inseratsangabe ist nicht verifiziert.

Die Model Card lässt sich mit `powershell -ExecutionPolicy Bypass -File docs/export_model_card.ps1` aus der mitgelieferten Vorlage `docs/AKE_Vorlage_ModelCard.docx` neu erzeugen. Das Skript setzt Microsoft Edge für den PDF-Export voraus.

## Offene Punkte

- Portalübergreifende Zwillinge (siehe Restrisiko), z. B. zusätzlich ohne PLZ gruppieren und die Wirkung messen.
- Synonymliste unvollständig; `body_type` fehlt bei AutoScout24 vollständig.
- Marken-/Modellnamen noch uneinheitlich (z. B. „Andere“, „Sonstige“, „Land“).
- Vergleich gegen `price_evaluation` als Benchmark steht aus.
- Die Stichprobe ist je Marke gedeckelt (viele Marken mit exakt 4 300 oder 800 Zeilen), also **nicht marktrepräsentativ**.
- Referenzhardware (4 Kerne, 8 GB) nicht real getestet; `n_jobs` ist auf 4 begrenzt.
- DVC-Remote ist nur lokal (DagsHub-Registrierung ging nicht). Standard ist daher Download + `dvc repro`;
  ein gemeinsames Remote (z. B. Teams/OneDrive-Ordner) wäre für das Team bequemer.

## Rollen

Laut Beitragsmatrix: genau eine hauptverantwortliche Person (H) je Bereich, dazu Mitarbeit (M).

| Bereich | H | M |
|---------|---|---|
| Daten | Kenan Kusu | |
| Modell | Kenan Kusu | Dominik Mioska |
| Deployment | Dominik Mioska | Kenan Kusu |
| Monitoring | Artur Hein | Jakob Czolbe |
| Verantwortung | Jakob Czolbe | |
| Business Case | Artur Hein | |
