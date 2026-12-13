# EU AI Act: Gebrauchtwagen-Preisradar

**Prüfstand: 13.12.2026.** Diese projektbezogene Einordnung folgt der konsolidierten Verordnung (EU) 2024/1689 vom 27.07.2026 und der derzeit beschriebenen Nutzung: Preisorientierung für Privatkäufer und kleine Händler in Deutschland. Sie ersetzt keine Rechtsberatung. Eine Zweckänderung, insbesondere Kredit-, Versicherungs- oder Anspruchsentscheidungen, erfordert eine neue Prüfung.

## Zweckbestimmung

Das LightGBM-Modell schätzt anhand von Inseratsmerkmalen einen Orientierungswert für den Angebotspreis eines deutschen Gebrauchtwagens. Eine Person prüft das Ergebnis und trifft die Kauf- oder Verkaufsentscheidung selbst. Das System nimmt keine automatische Entscheidung über Zugang zu Finanzierung, Versicherung, Beschäftigung, öffentlichen Leistungen oder anderen wesentlichen Diensten.

## Einstufung der Reihe nach

| Prüfschritt | Ergebnis | Begründung |
|---|---|---|
| Verbotene Praxis, Art. 5 | Nein | Die Zweckbestimmung ist eine Fahrzeugpreis-Schätzung; die in Art. 5 beschriebenen verbotenen Praktiken sind nicht vorgesehen. |
| Sicherheitsbauteil eines Produkts, Art. 6(1), Anhang I | Nein | Das Modell ist kein Sicherheitsbauteil eines in Anhang I geregelten Produkts. |
| Hochrisikobereich, Art. 6(2), Anhang III | Nein | Die bestimmungsgemäße Fahrzeugbewertung fällt in keinen der gelisteten Bereiche. Insbesondere wird keine Kreditwürdigkeit natürlicher Personen bewertet (Anhang III Nr. 5(b)); ein Fahrzeugpreis ist nicht selbst eine Entscheidung über Zugang zu einem wesentlichen Dienst. |
| Ausnahme, Art. 6(3) | Nicht einschlägig | Die Ausnahme betrifft bestimmte Systeme, die grundsätzlich unter Anhang III fallen. Nach der beschriebenen Zweckbestimmung wird das System dort nicht gelistet. |
| Transparenz, Art. 50 | Ja, Absatz 1 prüfen und umsetzen | Das Webformular nimmt Eingaben von Menschen entgegen und gibt eine KI-gestützte Schätzung aus. Die Interaktion sollte klar als KI-gestützt erkennbar sein. Der Hinweis wurde in der Oberfläche ergänzt. Absatz 2 zu maschinenlesbarer Kennzeichnung synthetischer Audio-, Bild-, Video- oder Textinhalte greift bei dieser numerischen Preisschätzung nicht. |
| GPAI-Modell, Art. 51 ff. | Nein | LightGBM ist ein auf einen spezifischen Zweck trainiertes Regressionsmodell und wird nicht als Modell mit allgemeinem Verwendungszweck eingesetzt. |

**Ergebnis:** kein Hochrisiko-KI-System für die festgelegte Zweckbestimmung. Es bestehen Transparenzpflichten nach Art. 50(1), soweit das System direkt mit natürlichen Personen interagiert. Art. 50 gilt ab 02.08.2026. Der Hinweis in der Oberfläche lautet jetzt: „KI-gestützte Schätzung als Orientierung, keine Kaufempfehlung oder Preisgarantie.“

## Rollen und Pflichten

Wer ein KI-System entwickelt oder entwickeln lässt und unter eigenem Namen in Verkehr bringt oder in Betrieb nimmt, kann nach Art. 3 Nr. 3 Anbieter sein. Wer das System unter eigener Verantwortung nutzt, ist Betreiber nach Art. 3 Nr. 4. Für eine Kursdemo ist die genaue rechtliche Rolle abhängig davon, wer das System tatsächlich bereitstellt und betreibt; diese Rollenverteilung ist im Projekt nicht formal dokumentiert.

Art. 4 verlangt von Anbietern und Betreibern Maßnahmen, damit das mit Betrieb und Nutzung befasste Personal über ein ausreichendes Maß an KI-Kompetenz verfügt. Die angepasste Oberfläche setzt den geplanten Art.-50(1)-Hinweis um. Schulungsnachweise, eine formale Rollenfestlegung und ein Verfahren zur laufenden Überprüfung sind im Repository nicht belegt. Da das System nach der Zweckbestimmung kein Hochrisikosystem ist, gelten die besonderen Pflichten der Art. 9–15 für Hochrisikosysteme hier nicht aufgrund dieser Einstufung.

## Projektgrenzen, die getrennt vom AI Act zu beachten sind

- Die Datenquelle steht unter CC BY-NC-SA 4.0. Der Datensatz ist daher nicht als Grundlage für eine kommerzielle Bereitstellung freigegeben; eine solche Nutzung benötigt eine kompatible Datenlizenz.
- Verkäuferangaben sind in der Rohquelle enthalten. Der Modellierungsdatensatz entfernt diese Felder nach der Deduplizierung; eine dokumentierte Rechtsgrundlage für die Rohdatenverarbeitung und eine vollständige DSGVO-Prüfung liegen nicht vor.
- Die Erklärung ist keine Garantie für Marktwert, Fahrzeugzustand oder Verkehrswert. Die Testabdeckung des nominalen 80-%-Preisintervalls beträgt 69,94 %.
- Zweckänderungen können die Einordnung verändern. Eine Bewertung der Kreditwürdigkeit oder des Zugangs zu Finanzdienstleistungen muss insbesondere mit Anhang III Nr. 5(b) neu beurteilt werden.

## Rechtsquellen

- [Verordnung (EU) 2024/1689, konsolidierte Fassung vom 27.07.2026](https://eur-lex.europa.eu/eli/reg/2024/1689)
- [Artikel 50, Transparenzpflichten](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02024R1689-20260727)
- [Europäische Kommission: Transparenzpflichten nach Artikel 50 und Anwendungsbeginn](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act)
- [Anhang III, Hochrisikobereiche](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02024R1689-20260727)
