import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs" / "AKE_Vorlage_ModelCard.docx"
OUTPUT = ROOT / "docs" / "ModelCard.docx"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
ET.register_namespace("w", NS["w"])


def set_cell(cell, value):
    paragraphs = cell.findall(".//w:p", NS)
    if not paragraphs:
        return
    target = paragraphs[0]
    nodes = target.findall(".//w:t", NS)
    if nodes:
        nodes[0].text = value
        for node in nodes[1:]:
            node.text = ""
    else:
        run = ET.SubElement(target, f"{{{NS['w']}}}r")
        ET.SubElement(run, f"{{{NS['w']}}}t").text = value
    for paragraph in paragraphs[1:]:
        for node in paragraph.findall(".//w:t", NS):
            node.text = ""


def set_paragraph(paragraph, value):
    nodes = paragraph.findall(".//w:t", NS)
    if nodes:
        nodes[0].text = value
        for node in nodes[1:]:
            node.text = ""


def main():
    if not TEMPLATE.exists():
        raise FileNotFoundError(f"Model-Card-Vorlage fehlt: {TEMPLATE}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TEMPLATE) as source:
        files = {name: source.read(name) for name in source.namelist()}
    root = ET.fromstring(files["word/document.xml"])
    tables = root.findall(".//w:tbl", NS)

    overview = {
        "[Projekttitel] · Gruppe [Nr] · AKE Capstone WS 2026/27": "",
        "[Projekttitel]": "Gebrauchtwagen-Preisradar",
        "[Nr]": "2",
        "[G<Nr>]": "G2",
        "[TT.MM.2026]": "13.12.2026",
        "[Titel]": "Gebrauchtwagen-Preisradar",
        "[z. B. 1.0, Git-Tag abgabe]": "1.0, Git-Tag abgabe",
        "[Name laut Beitragsmatrix]": "Jakob Czolbe (H Verantwortung, Model Card). Weitere H laut Beitragsmatrix: Kenan Kusu (Daten, Modell), Dominik Mioska (Deployment), Artur Hein (Monitoring, Business Case)",
        "[Link]": "https://github.com/kenankusu/gebrauchtwagen-preisradar",
        "[z. B. ResNet-18, feinjustiert; Gradient Boosting; MiniLM + logistische Regression]": "Gradient-Boosted Decision Trees (LightGBM, Regression auf log(price_eur)); zusätzlich separate 10%- und 90%-Quantilmodelle.",
        "[z. B. ImageNet-Gewichte, Hugging-Face-Modell-ID, Lizenz]": "Kein Basismodell; trainiert auf Projektmerkmalen aus Gebrauchtwageninseraten.",
        "[z. B. 11,2 M Parameter, 44 MB]": "1.332 Bäume, 41 Features; models/lgbm.joblib: 9.429.337 Bytes (Joblib-Artefakt).",
        "[z. B. RGB-Bild 224 × 224 → Klasse „defekt/i. O.“ mit Score 0–1]": "Fahrzeugmerkmale (Marke/Modell, Jahr, km, kW, Kraftstoff, Getriebe, Karosserie, Ausstattung) → geschätzter Marktpreis in Euro und 10.–90.-Quantil-Preisband.",
        "[Datum, Git-Tag / DVC-Version]": "Training und Metriken 10.12.2026 (dvc.lock); Version 1.0, Git-Tag abgabe.",
        "[z. B. CPU 4 Kerne, Trainingszeit 12 Min., Latenz 35 ms/Bild]": "Hardware, Trainingsdauer und Inferenzlatenz: nicht gemessen.",
        "[z. B. MIT; Einschränkungen durch Basismodell oder Daten]": "LightGBM unter MIT. Trainingsdaten CC BY-NC-SA 4.0 mit Namensnennung AUTOMARKETAPI.COM und nicht-kommerzieller Nutzung; kommerzielle Nutzung der Datenbasis ist dadurch eingeschränkt.",
        "[Wofür genau wird das Modell eingesetzt? Entscheidungsunterstützung oder automatische Entscheidung?]": "Orientierende Schätzung eines Angebotspreises für ein eingegebenes deutsches Gebrauchtwageninserat; mit menschlicher Prüfung, keine automatische Kauf-, Verkaufs-, Kredit- oder Vertragsentscheidung.",
        "[Wer nutzt die Ausgabe, mit welchem Vorwissen?]": "Privatkäufer und kleine Händler; Ergebnisse erfordern Markt- und Fahrzeugprüfung.",
        "[Wer ist von den Entscheidungen betroffen, ohne das System zu nutzen?]": "Käufer und Verkäufer des bewerteten Fahrzeugs können mittelbar durch Preisverhandlungen betroffen sein.",
        "[Ausdrücklich ausgeschlossene Einsätze, z. B. andere Produktgruppen, Einsatz ohne menschliche Prüfung]": "Keine Kreditwürdigkeits-, Versicherungs-, Beschäftigungs- oder Anspruchsprüfung; keine automatische Preisfestsetzung oder verbindliche Kaufempfehlung; keine anderen Länder/Produktgruppen ohne neue Prüfung.",
        "[Name, URL, Lizenz, Abrufdatum]": "AUTOMARKETAPI.COM, European Used Car Market Dataset (100k Listings), Kaggle, Snapshot Oktober 2026; CC BY-NC-SA 4.0. Abruf-/Versionsstand: Oktober 2026; Lizenz verlangt Attribution, verbietet kommerzielle Nutzung und verlangt ShareAlike für Adaptationen.",
        "[z. B. 3 000 Datensätze; Train 70 % / Val 15 % / Test 15 %; Aufteilungsverfahren (zufällig, zeitlich, gruppiert)]": "73.347 Inserate nach DE- und Plausibilitätsfilter sowie Deduplizierung. Train 51.251 / Kalibrierung 11.097 / Test 10.999 (70/15/15), gruppierter GroupShuffleSplit (Seed 42).",
        "[z. B. 92 % i. O. / 8 % defekt]": "Regression auf Preis in Euro (500–200.000 €); keine Klassen. Preise sind rechtsschief; LightGBM trainiert auf log(price_eur).",
        "[Bereinigung, Normalisierung, Augmentierung, Feature-Engineering]": "Nur Verkäuferland DE; Preis/Jahr/km plausibilisiert; Text- und Kraftstoffwerte bereinigt; exakte Dubletten entfernt; Verkäufer-/ID-Spalten nach Deduplizierung gelöscht. Merkmale: Fahrzeugalter, km/Jahr, kW, Kategorien und Top-30-Ausstattungen (nur aus Train ermittelt).",
        "[Fehlende Werte, Label-Noise, Duplikate, Data-Leakage-Prüfung – mit Ergebnis]": "4.961 Zeilen ohne Ausstattung vor Split. Deduplizierung entfernte 1.808/75.155 (2,41 %). Group-Split reduziert Leakage; Leck-Check: undichter Test MAE 2.914,97 €, sauber 3.134,91 € (Differenz 219,94 €); 8,36 % sauberer Testzeilen teilen Fahrzeugmerkmale ohne PLZ mit Train. Inseratspreise können fehlerhaft sein.",
        "[Welche Gruppen, Situationen oder Bedingungen sind unter- oder überrepräsentiert?]": "Portal-/Markenstichprobe ist nicht repräsentativ; Fahrzeuggruppen und Premium-/Sondermodelle sind unterschiedlich häufig. AutoScout24-Karosserie fehlt teils; Ausstattung häufig unvollständig. Gruppenmetriken beruhen auf Test-Snapshot.",
        "[Enthält der Datensatz personenbezogene Daten? Falls ja: Rechtsgrundlage, Pseudonymisierung]": "Rohquelle enthält Verkäufername, PLZ, Stadt und Freitext; diese Felder werden nach der Deduplizierung aus dem Modellierungsdatensatz gelöscht und sind keine Modellmerkmale. Die Rohdatei bleibt lokal/DVC und darf nicht öffentlich geteilt werden. Eine Rechtsgrundlage für Weiterverarbeitung der Rohdaten ist in den Projektunterlagen nicht dokumentiert; DSGVO-Konformität nicht abschließend geprüft.",
        "[Hauptmetrik und Begründung in 2–3 Sätzen]": "Hauptmetrik ist MAE in Euro: Sie zeigt den typischen absoluten Preisfehler in verständlicher Einheit und ist weniger ausreißerempfindlich als RMSE. MAPE ergänzt den relativen Fehler, gewichtet aber günstige Fahrzeuge stärker. Testsplit wurde für den abschließenden Vergleich zurückgehalten.",
        "[Typische Fehlerfälle mit 1–2 konkreten Beispielen: Wann irrt das Modell und warum vermutlich?]": "BMW X3 M (2021, 78.000 km, 375 kW): Inserat 4.990 €, Modell 50.082,08 €, Fehler +45.092,08 €. Die hohe Leistung treibt die Schätzung plausibel nach oben; der Inseratspreis wirkt fehlerhaft, ist aber nicht verifiziert. Gruppenfehler sind bei Bentley/Porsche und SportsCars erhöht.",
        "[z. B. Mehrheitsklasse, lineares Modell]": "Baseline: Mittelwert je Marke/Modell/Baujahr mit Fallback.",
        "[optional: weitere Variante]": "Random Forest",
        "[Welche Merkmale/Bildregionen treiben die Vorhersagen insgesamt? Abbildung einfügen.]": "SHAP TreeExplainer: Erstzulassungsjahr, Leistung (kW), Kilometerstand, Modell und Marke sind global am wichtigsten. Abbildungen: reports/shap_summary.png und reports/shap_importance_bar.png.",
        "[1–2 Einzelfälle, mindestens ein Fehlerfall, mit Abbildung]": "BMW X3 M (2021, 78.000 km, 375 kW): Angebot 4.990 €, Modell 50.082,08 €, Fehler +45.092,08 €. Die hohe Leistung treibt die Modellvorhersage stark nach oben; der extrem niedrige Inseratspreis ist vermutlich fehlerhaft, aber nicht verifiziert. Waterfall: reports/shap_x3m_error.png. Weitere Fälle: reports/shap_example_1.png und shap_example_2.png.",
        "[Sind die Erklärungen fachlich plausibel? Hinweise auf Shortcut-Learning oder Scheinzusammenhänge?]": "Beiträge addieren sich zur Modellvorhersage auf der Log-Preisskala; SHAP-Werte sind keine Euro-Beträge und keine Kausalbeweise. Jahr und Fahrzeugalter korrelieren. kW ist im X3-M-Fehlerfall plausibel, kann aber Sondermodelle nicht von fehlerhaften Preisen unterscheiden.",
        "[Welche Gruppen könnten benachteiligt werden? Oder Begründung, warum Fairness im engeren Sinn nicht anwendbar ist]": "Keine sensible Personenentscheidung; Gruppenanalyse bezieht sich auf Fahrzeuge (Marke, Kraftstoff, Karosserie, Preisbereich, Portal), nicht auf geschützte Personengruppen. Käufer/Verkäufer können mittelbar betroffen sein.",
        "[z. B. Demographic Parity Difference, Equal Opportunity Difference – mit Definition in einem Satz]": "MAE = mittlerer absoluter Preisfehler in Euro; MAPE = mittlerer absoluter Fehler relativ zum Inseratspreis. Differenzen zum Gesamtwert zeigen Fahrzeuggruppen-Fehler, keine statistische Fairnessgarantie.",
        "[Werte und Bewertung, z. B. Equal Opportunity Difference = 0,08 zwischen Gruppe A und B]": "Gesamt MAE 3.134,91 €. Bentley: 14.070,20 € (n=123); Porsche: 10.820,40 € (n=119); Karosserie SportsCar: 7.813,07 € (n=204). Unter 5.000 €: MAPE 40,69 % (n=993). MAE/MAPE-Plots und Gruppen-CSV unter reports/fairness/.",
        "[Ergriffene oder empfohlene Bias-Mitigation, z. B. Reweighting, Schwellwertanpassung]": "Implementiert: gruppierte Auswertung, Fallzahlen und Mindestgruppengröße 30, Portal×Preissegment-Schnitt. Keine Bias-Mitigation trainiert. Empfohlen: Auffällige Inserate/kleine Gruppen prüfen, Datensatz verbreitern und Kennzahlen je Snapshot überwachen.",
        "[verboten / hohes Risiko / Transparenzpflicht / minimales Risiko]": "Kein Hochrisiko nach geprüfter Zweckbestimmung; Transparenzpflicht nach Art. 50 Abs. 1 bei direkter KI-Interaktion.",
        "[Anbieter (Art. 3 Nr. 3) oder Betreiber (Art. 3 Nr. 4)?]": "Projektteam ist bei Bereitstellung unter eigenem Namen voraussichtlich Anbieter; Team/Organisation, die Demo betreibt, zusätzlich Betreiber. Rechtliche Rolle hängt von tatsächlicher Bereitstellung ab.",
        "[z. B. bei hohem Risiko: Risikomanagement (Art. 9), Daten-Governance (Art. 10), technische Dokumentation (Art. 11), Protokollierung (Art. 12), Transparenz (Art. 13), menschliche Aufsicht (Art. 14), Genauigkeit/Robustheit (Art. 15) – jeweils: Was bedeutet das konkret für Ihr System?]": "Art. 4 KI-Kompetenz gilt für Anbieter/Betreiber. Art. 50 Abs. 1: Betroffene informieren, dass sie mit KI interagieren; Abs. 2 zu synthetischen Inhalten ist hier nicht einschlägig. Keine Hochrisiko-Pflichten aus Art. 9–15. DSGVO, Verbraucherschutz und Datenlizenz bleiben separat zu beachten.",
        "[Welche dieser Pflichten erfüllt Ihr Prototyp bereits, welche nicht?]": "UI kennzeichnet Schätzung nun als KI-gestützt. Art. 50(1)-Hinweis vorhanden; Zuständigkeit/AI-literacy-Schulung nicht dokumentiert. Kein synthetischer Inhalt. Vor öffentlichem/kommerziellem Einsatz sind Rollen, Lizenz und Datenschutz rechtlich zu prüfen.",
        "[Wo funktioniert das Modell nicht zuverlässig? z. B. außerhalb des Trainingsbereichs]": "Test MAE 3.134,91 €, MAPE 14,95 %, MedAE 1.596,21 €. 80%-Preisband deckt im Test nur 69,94 % der Zeilen ab (mittlere Breite 8.319,28 €). Premium-, Sport- und seltene Fahrzeuge sowie günstige Inserate sind unsicher; nicht marktrepräsentativer deutscher Snapshot.",
        "[Folgen von Fehlentscheidungen (falsch positiv / falsch negativ) für Betroffene]": "Zu hohe Schätzung kann Käufer zu überhöhtem Angebot verleiten; zu niedrige Schätzung kann Verkäufer benachteiligen. BMW-X3-M-Beispiel zeigt, dass auffälliger Inseratspreis und Fahrzeugmerkmale große Fehlbeträge verursachen können.",
        "[Welche Größe wird überwacht, mit welchem Schwellwert, was passiert bei Überschreitung? → Verweis auf Repository]": "Drift-Check src/drift_check.py: PSI je Eingabemerkmal gegen Train, Schwelle 0,2 (ab 0,1 beobachten); Residual-Drift mit Alarm bei MAPE > 1,5 × Test-MAPE oder Median-Abweichung > ±10 % (ab 5 % beobachten). Externer Test mit Plan-B-Datensatz (AutoScout24, 08.11.2025, 44.701 Zeilen): Eingabe-Drift bei 7 von 7 Merkmalen, MAPE 16,1 %, Abweichung +9,6 %, Status „beobachten“. Ergebnisse: reports/drift.json, reports/drift_extern.json. Anfragen werden ohne Verkäuferdaten protokolliert.",
        "[Bedingungen für einen Einsatz, z. B. menschliche Prüfung, Re-Training-Intervall]": "Nur als Orientierung mit unabhängiger Prüfung von Zustand, Ausstattung, Historie und Vergleichsinseraten nutzen. Keine Finanzierungs-/Kreditentscheidung. Vor öffentlichem Einsatz Datensatzlizenz und DSGVO klären, Art.-50-Hinweis beibehalten, repräsentativere Daten und Monitoring ergänzen.",
    }

    for paragraph in root.findall(".//w:p", NS):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", NS))
        updated = text
        for placeholder, replacement in overview.items():
            updated = updated.replace(placeholder, replacement)
        if updated != text:
            set_paragraph(paragraph, updated)

    tables = root.findall(".//w:tbl", NS)
    data_rows = {
        1: [
            ["Modelltyp / Architektur", "LightGBM Gradient Boosting, log-Preis; separate 10./90.-Quantilmodelle"],
            ["Basismodell und Gewichte", "Kein Basismodell; tabellarisches Modell auf Projektmerkmalen"],
            ["Parameterzahl / Modellgröße", "1.332 Bäume / 41 Merkmale; Joblib 9.429.337 Bytes"],
            ["Eingabe → Ausgabe", "Fahrzeugmerkmale → Preisschätzung (€) + 10.–90.-Quantilband"],
            ["Trainingsdatum, Version", "Training 10.12.2026 (dvc.lock); Version 1.0, Git-Tag abgabe"],
            ["Hardware Training / Inferenz", "Nicht gemessen"],
            ["Lizenz des Modells", "LightGBM MIT; Daten CC BY-NC-SA 4.0, nicht-kommerziell"],
        ],
        2: [
            ["Vorgesehene Nutzung", "Orientierende Gebrauchtwagenpreis-Schätzung; menschliche Prüfung, keine Automatikentscheidung"],
            ["Nutzergruppe", "Privatkäufer und kleine Händler"],
            ["Betroffene Personen", "Käufer und Verkäufer können mittelbar bei Preisverhandlungen betroffen sein"],
            ["Nicht vorgesehene Nutzung", "Keine Kredit-/Versicherungsbewertung, automatische Preisfestsetzung oder andere Länder/Produkte"],
        ],
        3: [
            ["Datenquelle und Lizenz", "AUTOMARKETAPI.COM, Kaggle, Snapshot Okt. 2026, CC BY-NC-SA 4.0"],
            ["Umfang und Aufteilung", "73.347; Train 51.251 / Kalibrierung 11.097 / Test 10.999; gruppiert 70/15/15"],
            ["Klassen- bzw. Zielverteilung", "Regression 500–200.000 €; log(price_eur), rechtsschief"],
            ["Vorverarbeitung", "DE-/Plausibilitätsfilter, Bereinigung, Deduplizierung, Feature-Engineering; Sellerfelder gelöscht"],
            ["Datenqualität", "1.808 Dubletten entfernt; sauberer MAE 3.134,91 € vs. undichter 2.914,97 €; 8,36 % Fahrzeugzwillinge ohne PLZ"],
            ["Bekannte Verzerrungen", "Nicht repräsentativer Portal-Snapshot; Gruppen/Marken verschieden groß, Ausstattung/Bodytype fehlend"],
            ["Personenbezug / DSGVO", "Rohdaten enthalten Verkäuferfelder; nach Dedup gelöscht. Rechtsgrundlage nicht dokumentiert; nicht abschließend geprüft"],
        ],
        6: [
            ["Methode", "SHAP TreeExplainer für LightGBM"],
            ["Globale Erklärung", "Jahr, kW, km, Modell, Marke; Summary-Plot in der Anlage, weitere unter reports/shap_*.png"],
            ["Lokale Erklärung", "BMW X3 M: Inserat 4.990 €, Modell 50.082,08 €; Waterfall reports/shap_x3m_error.png"],
            ["Interpretation", "Beiträge auf Log-Preisskala, nicht kausal/in Euro; X3-M-kW plausibel, Inseratspreis möglicher Fehler"],
        ],
        7: [
            ["Relevante Gruppen", "Fahrzeuggruppen, nicht Personen: Marke, Kraftstoff, Karosserie, Preisbereich, Portal"],
            ["Metrik(en)", "MAE in €, MAPE in %; Differenz je Gruppe zum Gesamtergebnis"],
            ["Ergebnis", "Gesamt MAE 3.134,91 €; Bentley 14.070,20 (n=123), Porsche 10.820,40 (n=119), SportsCar 7.813,07 (n=204)"],
            ["Maßnahmen", "Gruppenberichte/Mindest-n=30 implementiert; keine Mitigation trainiert; Datenabdeckung ausbauen"],
        ],
        9: [
            ["Ergebnis: Risikoklasse", "Kein Hochrisiko; Art. 50(1)-Transparenzpflicht bei direkter KI-Interaktion"],
            ["Rolle Ihrer Organisation", "Projektteam voraussichtlich Anbieter bei Bereitstellung; Betreiber durch Servicebetrieb"],
            ["Daraus folgende Pflichten", "Art. 4 KI-Kompetenz; Art. 50(1) Hinweis. Art. 50(2) synthetische Inhalte nicht einschlägig. Keine Art. 9–15 Hochrisiko-Pflichten."],
            ["Umsetzungsstand im Projekt", "UI sagt KI-gestützte Schätzung; Hinweis implementiert. Schulung/Rollen und DSGVO/Lizenz für öffentlichen Einsatz nicht dokumentiert."],
        ],
        10: [
            ["Bekannte Grenzen", "MAE 3.134,91 €, MAPE 14,95 %; Preisband Testabdeckung 69,94 % statt 80 %; seltene/Premiumautos unsicher"],
            ["Risiken im Einsatz", "Fehlschätzung kann Käufer oder Verkäufer bei Preisverhandlung benachteiligen"],
            ["Monitoring", "Drift-Check (src/drift_check.py): PSI je Merkmal, Schwelle 0,2; Residual-Drift: Alarm bei MAPE > 1,5 × Test-MAPE oder Abweichung > ±10 %. Externer Test (Plan-B-Datensatz): MAPE 16,1 %, Abweichung +9,6 %, Status „beobachten“ (reports/drift_extern.json)"],
            ["Empfehlungen", "Nur Orientierung, menschliche Prüfung; Lizenz/DSGVO vor öffentlichem Einsatz klären"],
        ],
    }

    for table_index, rows in data_rows.items():
        for row, values in zip(tables[table_index].findall("./w:tr", NS), rows):
            cells = row.findall("./w:tc", NS)
            if len(cells) >= 2:
                set_cell(cells[0], values[0])
                set_cell(cells[1], values[1])

    metric_table = tables[4]
    metric_values = [
        ["Modell", "MAE (€)", "MAPE (%)", "MedAE (€)", "Latenz"],
        ["Baseline", "5.026,78", "30,18", "2.630,50", "nicht gemessen"],
        ["LightGBM", "3.134,91", "14,95", "1.596,21", "nicht gemessen"],
        ["Random Forest", "3.856,77", "17,89", "1.813,77", "nicht gemessen"],
    ]
    for row, values in zip(metric_table.findall("./w:tr", NS), metric_values):
        for cell, value in zip(row.findall("./w:tc", NS), values):
            set_cell(cell, value)

    subgroup_table = tables[5]
    subgroup_values = [
        ["Subgruppe", "Anteil Testdaten", "MAE (€)", "MAPE (%)", "Abw. MAE"],
        ["Bentley (n=123)", "1,12 %", "14.070,20", "16,59", "+10.935,28"],
        ["Porsche (n=119)", "1,08 %", "10.820,40", "17,53", "+7.685,48"],
        ["SportsCar (n=204)", "1,85 %", "7.813,07", "21,45", "+4.678,16"],
    ]
    for row, values in zip(subgroup_table.findall("./w:tr", NS), subgroup_values):
        for cell, value in zip(row.findall("./w:tc", NS), values):
            set_cell(cell, value)

    ai_table = tables[8]
    ai_rows = [
        ["Prüfschritt", "Ja / Nein", "Begründung mit Fundstelle"],
        ["1 Verbotene Praxis? (Art. 5)", "Nein", "Gebrauchtwagen-Preisschätzung; kein verbotener Zweck aus Art. 5."],
        ["2 Sicherheitsbauteil? (Art. 6(1), Anhang I)", "Nein", "Kein Sicherheitsbauteil eines regulierten Produkts."],
        ["3 Anhang III? (Art. 6(2))", "Nein", "Keine dort gelistete Verwendung; keine Kreditwürdigkeit oder Zugang zu wesentlichen Diensten (Anhang III Nr. 5(b))."],
        ["4 Ausnahme Art. 6(3)?", "Nicht einschlägig", "Mangels Einstufung nach Anhang III keine Ausnahmeprüfung erforderlich."],
        ["5 Transparenz Art. 50?", "Ja, Abs. 1", "Webformular interagiert direkt mit natürlichen Personen; Hinweis auf KI ist ab 02.08.2026 erforderlich. Abs. 2 betrifft generierte Medieninhalte und greift nicht."],
        ["6 GPAI (Art. 51 ff.)?", "Nein", "Aufgabenspezifisches LightGBM-Regressionsmodell, kein GPAI-Modell."],
    ]
    for row, values in zip(ai_table.findall("./w:tr", NS), ai_rows):
        for cell, value in zip(row.findall("./w:tc", NS), values):
            set_cell(cell, value)

    for paragraph in root.findall(".//w:p", NS):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", NS))
        if "[Datensatz, Basismodell, verwendete Bibliotheken und Literatur]" in text:
            set_paragraph(paragraph, "Quellen: AUTOMARKETAPI.COM, European Used Car Market Dataset (100k Listings), Kaggle, CC BY-NC-SA 4.0; LightGBM (MIT); SHAP TreeExplainer; Regulation (EU) 2024/1689, konsolidierte Fassung 27.07.2026, Art. 4–6, 50, Anhang III. Repo-Dateien: reports/lgbm/metrics.json, reports/fairness/, reports/shap_*.png, README.md. Ausführliche EU-AI-Act-Prüfung: docs/EU_AI_Act.md im Repository.")

    files["word/document.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as target:
        for name, payload in files.items():
            target.writestr(name, payload)
    print(OUTPUT)


if __name__ == "__main__":
    main()
