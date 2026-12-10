# Gebrauchtwagen-Preisradar

Capstone Projekt WINF23, **Gruppe 2:** Kenan Kusu, Jakob Czolbe, Artur Hein, Dominik Mioska.

**Ziel:** Den Marktpreis deutscher Gebrauchtwagen-Inserate schätzen und die Über- bzw. Unterbewertung melden
(„Ist dieses Angebot fair?“). Stand: **Checkpoint 1** (versionierte Daten, reproduzierbare Pipeline, Baseline,
erstes ML-Modell, Experimente in MLflow, Deduplizierung vor dem Split).
Noch nicht enthalten: Preisspanne (Quantilregression), FastAPI, Docker, Drift, SHAP.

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
Weil der Seed fest ist, kommen dieselben Modelle und Metriken heraus (am 9.12.2026 in einem frischen Klon geprüft:
Hash und alle Metriken identisch).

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

```powershell
uv run dvc metrics show
```

Hinweise: Im frischen Klon dauerten `uv sync` etwa 15 s, der Download etwa 25 s und `dvc repro` etwa 4,5 Minuten
(davon der größte Teil Random Forest und LightGBM). `mlruns/` ist lokal; nach eigenem `dvc repro` entstehen eigene Run-IDs.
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
| 6 | `train_lgbm` | LightGBM, Early Stopping auf Kalibrierung | `reports/lgbm` |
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

## Ergebnisse (Checkpoint 1)

Zielgröße `price_eur`. Modellwahl und Early Stopping nur über Train und Kalibrierung; Test je Lauf einmal ausgewertet.

| Modell | Test MAE (€) | Test MAPE (%) | Test MedAE (€) | Kalib. MAE (€) | MLflow-Run-ID |
|--------|-------------:|--------------:|---------------:|---------------:|---------------|
| Baseline | 5 026,78 | 30,18 | 2 630,50 | 4 863,37 | `03340da6708643228210420918ab488f` |
| Random Forest | 3 856,77 | 17,89 | 1 813,77 | 3 713,98 | `0880a5d9c09d4a7caee610a954e0770d` |
| LightGBM | **3 134,91** | **14,95** | **1 596,21** | 3 045,31 | `cacf2c8d35e34f7e94b38105e61c1a22` |

LightGBM senkt die MAE gegenüber der Baseline um rund 38 %. Fehler je Marke und Karosserieform:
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
  Unbekannte Marken/Modelle werden zu „fehlend“.
- **Synonymliste für `equipment`:** Die Portale benennen Gleiches verschieden; sonst würden die One-Hots vor allem das Portal kodieren.
- **Random Forest:** 150 Bäume, `max_samples` 0,8, 4 Kerne; Kategorien ordinal kodiert.
- **`data/prepared` mit `cache: false`**, damit die Verkäuferspalten nicht in DVC-Cache und Remote landen (`dvc repro` erzeugt es neu).
- **MLflow-Datei-Store `./mlruns`** wie gewünscht; MLflow 3 verlangt dafür `MLFLOW_ALLOW_FILE_STORE=true` (setzt der Code selbst).
- **Python 3.12** (erfüllt 3.11+), Versionen über `uv.lock` fixiert.
- **Keine Stichprobe nötig:** alles läuft auf den vollen Daten.
- **Zu den „kaputten Umlauten“:** Echte Zeichenfehler sind selten (v. a. `version`, dazu `&amp;` in `equipment`).
  Die auffälligen `ä` sind normale JSON-Escapes.

## Offene Punkte

- Portalübergreifende Zwillinge (siehe Restrisiko), z. B. zusätzlich ohne PLZ gruppieren und die Wirkung messen.
- Die Kalibrierungsdaten dienen schon dem Early Stopping. Für die spätere Preisspanne eigene Kalibrierungsdaten einplanen.
- Synonymliste unvollständig; `body_type` fehlt bei AutoScout24 vollständig.
- Marken-/Modellnamen noch uneinheitlich (z. B. „Andere“, „Sonstige“, „Land“).
- Vergleich gegen `price_evaluation` als Benchmark steht aus.
- Die Stichprobe ist je Marke gedeckelt (viele Marken mit exakt 4 300 oder 800 Zeilen), also **nicht marktrepräsentativ**.
- Referenzhardware (4 Kerne, 8 GB) nicht real getestet; `n_jobs` ist auf 4 begrenzt.
- DVC-Remote ist nur lokal (DagsHub-Registrierung ging nicht). Standard ist daher Download + `dvc repro`;
  ein gemeinsames Remote (z. B. Teams/OneDrive-Ordner) wäre für das Team bequemer.

## Rollen

Hauptverantwortlich (H) laut Beitragsmatrix:

| Bereich | H |
|---------|---|
| Daten | Kenan Kusu |
| Modell | Kenan Kusu, Dominik Mioska |
| Deployment | Dominik Mioska, Kenan Kusu |
| Monitoring | Artur Hein, Jakob Czolbe |
| Verantwortung | Jakob Czolbe |
| Business Case | Artur Hein |
