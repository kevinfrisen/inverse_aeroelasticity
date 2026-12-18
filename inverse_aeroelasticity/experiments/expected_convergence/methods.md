# Einzelne Methoden der Konvergenzstudie

Für den [vollständigen Vergleich](README.md) startet `run.jl` alle drei
Verfahren mit der festen Konfiguration aus [study_design.toml](study_design.toml).
Mit `run_method.jl` kannst du eine einzelne Methode und ihre Einstellungen
wählen. Die folgenden Befehle gelten ab `inverse_aeroelasticity`.

| Erster Parameter | Aufgabe | Budget der Einzelaufrufe ohne weitere Optionen |
|---|---|---|
| `case1` | BO mit dem Abstand der mittleren Verformung und einer gemeinsamen, geschätzten Rauschvarianz | 25 Sobol-Punkte und 100 BO-Schritte |
| `case2` | BO mit dem Abstand der ersten Posterior-Stichprobe und der Varianz der zehn Stichprobenabstände | 25 Sobol-Punkte und 100 BO-Schritte |
| `random_search` | Gleichverteilte Kandidaten im gleichen Materialbereich, Bewertung wie in Case 1 | 100 Kandidaten insgesamt |
| `reference` | Gemeinsame Referenzverformung berechnen oder prüfen | Ein Referenznetz |

## Aufrufe

```powershell
julia --project=. experiments/expected_convergence/run_method.jl case1 --help
julia --project=. experiments/expected_convergence/run_method.jl case2 --help
julia --project=. experiments/expected_convergence/run_method.jl random_search --help
julia --project=. experiments/expected_convergence/run_method.jl reference --help
```

Der Einzelaufruf verwendet standardmäßig `low`, 20 Seeds ab Masterseed 2026,
einen Worker und einen BLAS-Thread. Für die feste Studie mit 50 Seeds und
125 Auswertungen je Methode übernimmt `plan` die passenden Einstellungen.
So lässt sich in Julia nur Random Search für das erste Netz starten.

```julia
include("experiments/expected_convergence/run.jl")
study = ExpectedConvergence
jobs = study.plan(density = :very_low, n_runs = 50, n_workers = 1)
study.prepare_inputs(jobs)
result = study.run_experiment(:random_search; jobs.random_search...)
```

`jobs.case1` und `jobs.case2` funktionieren entsprechend. Mit
`selected_seed=2013798839` oder `--seed 2013798839` lässt sich ein einzelner
Seed aus der Liste der gewünschten Läufe wählen. `--runs` legt die Gesamtlänge
der Liste fest. Ein höherer Wert ergänzt die Liste am Ende.

## Einstellungen und Vergleichbarkeit

- Die [gemeinsamen Solver-Einstellungen](../shared/forward_model.jl) umfassen
  die Netze `very_low`, `low`, `low_mid`, `medium`, `high_mid` und `high`.
  Die feste Studie vergleicht die ersten vier. Die Platte hat 4 × 8 Elemente,
  die Referenz 20 × 40. Das gemeinsame Beobachtungsraster hat 11 × 21 Punkte.
- Der Solver verwendet zehn Zeitschritte zu 0,01 s. Die Grenzen liegen bei
  30 kausalen Iterationen und 15 gemeinsamen Iterationen für die Kandidaten,
  bei der Referenz bei 50 gemeinsamen Iterationen. Die Toleranzen sind
  `--newton-dec-tol 1e-5` und `--mean-change-tol 1e-4`.
- Die Standardabweichungen der Gleichungsresiduen sind
  `--candidate-aero-sigma 0.3`, `--candidate-kinematic-sigma 1` und
  `--candidate-dynamic-sigma 1`. Die gemeinsame Likelihood gewichtet mit
  `1 / sigma²`. Referenz und kausale Initialisierung behalten Sigma 1.
  Die Matérn-Parameter für Kandidaten und Referenz sind getrennt konfigurierbar.
- Beide BO-Fälle erhalten für denselben Seed dieselben zufällig verschobenen
  Sobol-Punkte. Sie verwenden einen ARD-RBF-GP und passen die Hyperparameter
  mit BOBYQA alle zehn BO-Schritte an. In der festen Studie gelten
  `--wide-gp-hyperparameters true --gp-starts 25 --gp-maxeval 5000`.
  Die [Einzelaufrufe](src/configuration.jl) verwenden standardmäßig einen
  Start und 100 Auswertungen pro Fit.
- Bei Random Search zählt `--n-iterations` alle Kandidaten.
  `--n-iterations 125` entspricht dem BO-Budget von 25 + 100. Unterschiedliche
  Iterationszahlen erfordern separate Ergebnisordner mit identischer Referenz.

## Ergebnisdateien und Wiederaufnahme

Unter `<output>/<Methode>/<Netz>/` liegen pro Seed eine CSV-Datei, ein
Protokoll und nach erfolgreichem Abschluss eine `.done.bin` mit Prüfsumme.
Beim Einzelaufruf ist `<output>` standardmäßig `results/expected_convergence/mesh_study`.
Die kombinierte Studie setzt eigene Ordner für BO und Random Search.

Wiederhole denselben Aufruf, um abgeschlossene Seeds zu überspringen.
Angefangene Seeds mit einer `.partial.csv` beginnen beim nächsten Start von
vorn. Falls nach einem Abbruch eine Sperre verbleibt, prüfe zuerst anhand
von `owner.txt`, ob der Prozess noch läuft.

Das [Studienmanifest](src/provenance.jl) prüft Einstellungen, Quellcode,
Netze und Softwareversionen. Workerzahl, BLAS-Threads und die Anzahl der
Läufe dürfen sich bei der Wiederaufnahme ändern. Eine Änderung am
Rechenmodell oder am Julia-Code erfordert einen neuen Ausgabeordner.
Eine kompatible `reference_deformation.bin` lässt sich weiterverwenden.

Mit `--save-gp true` erhalten BO-Läufe zusätzlich `<Methode>_<Seed>_final_gp.bin`
und den Ordner `<Methode>_<Seed>_gp_export` mit `metadata.toml` und
`training.csv`. Ein vorhandener Snapshot lässt sich separat exportieren.

```powershell
julia --project=. experiments/expected_convergence/analysis/export_saved_gp.jl FINAL_GP.bin OUTPUT_DIRECTORY
```

## CSV-Spalten

Der vergleichbare Abstand ist
`sum(abs.(deformation-reference)) / sum(abs.(reference))` über alle
Beobachtungspunkte und Zeiten. Für die Konvergenzkurve zählt das bisherige
Minimum dieses Abstands je Seed und Auswertungsindex.

| Spalten | Bedeutung |
|---|---|
| `master_seed, seed, evaluation` | Gemeinsame Seed-Liste, Lauf und Auswertungsindex ab 1 |
| `E, nu, h, rho` | Elastizitätsmodul in Pa, Querkontraktionszahl, Dicke in m und Materialdichte in kg/m³ |
| `distance, best_distance` | Beobachteter Zielfunktionswert und bisheriges Minimum. Bei Random Search ist dies die Vergleichsgröße. |
| `mean_distance, best_mean_distance` | Abstand der mittleren Verformung und sein bisheriges Minimum bei BO. Letzteres ist die Vergleichsgröße für beide BO-Verfahren. |
| `incumbent_*` | Materialparameter beim bisher kleinsten beobachteten Zielfunktionswert, bei BO auch dessen Mean-Abstand |
| `parameter_error_unit` | Euklidischer Abstand zum Referenzmaterial in normierten Koordinaten |
| `phase, bo_iteration` | BO-Phase und Iteration, während der Initialisierung 0 |
| `distance_variance, n_distance_samples` | Varianz der Beobachtung und Anzahl verwendeter Stichproben bei BO |
| `log_acquisition, log_ei, gp_noise_variance` | Logarithmische Akquisition, reines Log-EI und GP-Rauschvarianz vor dem Update, bei Initialpunkten `NaN` |
| `normal_*, unit_*` | Normalverteilte Ziehungen und Einheitskoordinaten von Random Search |
| `evaluation_seconds, iteration_seconds, elapsed_seconds` | Dauer der Zielauswertung, der gesamten Iteration und des bisherigen Laufs ohne Solveraufbau |

Die gesonderte [Auswertung](analysis/summarize.py) prüft für den Vergleich
alle drei Methoden auf vollständige Läufe, übereinstimmende Seeds und dieselbe Referenz.
