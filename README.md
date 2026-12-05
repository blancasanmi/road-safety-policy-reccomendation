# Road safety in Île-de-France: where to act first?

Project for the public policy class. It uses the French national road-accident database
(**BAAC**, *Bulletins d'Analyse des Accidents Corporels*) to find the communes of
Île-de-France that have a **recurrent** road-safety problem, using two rules:

| Rule | Metric | Definition |
|---|---|---|
| **Severity** | `severe_per_100_accidents` | Killed + hospitalised people per 100 accidents |
| **Vulnerability** | `pct_vulnerable_accidents` | % of accidents involving at least one vulnerable user (pedestrian, cyclist or personal mobility device user) |

The analysis covers **2022 to 2025** and the 8 departments of Île-de-France
(75, 77, 78, 91, 92, 93, 94, 95).

## Data

- **BAAC accident files**, downloaded automatically from
  [data.gouv.fr](https://www.data.gouv.fr/fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025/).
  Each year has five tables, linked by the accident id `Num_Acc`:

  | Table | Content |
  |---|---|
  | `Caract` | One row per accident: date, time, location (`dep`, `com`, lat/long), light, weather |
  | `Lieux` | The road: category, surface, layout |
  | `Vehicules` | Vehicles involved, with their category (`catv`) |
  | `Usagers` | People involved: role (`catu`) and injury severity (`grav`) |
  | `Vehicules immatriculés` | Registration data such as vehicle age (optional) |

- **Official list of communes** from [geo.api.gouv.fr](https://geo.api.gouv.fr), used so that
  communes with 0 accidents still appear in the tables.

Nothing needs to be downloaded by hand: the raw CSVs are fetched on the first run and kept in
`cache/` for later runs.

![BAAC 2025 table schemas](baac_2025_schemas.png)

## Method

1. **Load and clean** each year separately (`baac.py`). The loader handles the differences
   between years: file names, separators, encodings, renamed columns (`Accident_Id`,
   `Id_accident`). It also checks that every table really belongs to the requested year.
2. **Filter** to Île-de-France and attach the commune code (`com`) to every table.
3. **Aggregate by commune** (`commune_analysis.py`): accidents, vehicles, users, killed,
   hospitalised, slightly injured, pedestrians, cyclists, personal mobility device users.
4. **Rank** the communes for each rule (`commune_rankings.py`). Only communes with at least
   **30 accidents** in the year are ranked, because a rate computed on 2 or 3 accidents is
   too unstable. Ties are broken by the number of accidents.
5. **Check stability across years** (`commune_stability.py`). A commune is a priority only
   if it stays high from one year to the next. For each pair of years the script reports
   the overlap of the top 10 (compared with what pure chance would give), the rank
   correlation, a z-test on every change in rate, and a verdict for each commune:
   `KEEP` (recurrent), `REVIEW` (borderline or volatile) or `DROP` (one-off). It also
   re-ranks the communes on the two years pooled together.

## Repository structure

```
├── baac.py                  # Loading, cleaning and filtering of the BAAC tables
├── commune_analysis.py      # Île-de-France filter and aggregation by commune
├── commune_rankings.py      # Top-N communes per rule, saved as CSV and PNG tables
├── commune_stability.py     # Year-to-year comparison of the rankings
├── vehicle_categories.py    # Check of vehicle categories (are e-scooters identifiable?)
├── BAAC.ipynb               # Main notebook: full pipeline for every year
├── BAAC_exploration.ipynb   # Descriptive exploration of the data
├── baac_2025_schemas.png    # Schema of the 2025 tables
├── data/                    # Outputs (not tracked by git)
└── cache/                   # Raw CSV downloads (not tracked by git)
```

## Getting started

Requires Python 3.10 or later.

```bash
pip install pandas numpy matplotlib seaborn requests jupyter
```

### With the notebooks

- **`BAAC.ipynb`**: the main analysis. Change the settings in the first cell (`YEARS`,
  `MIN_ACCIDENTS`, `TOP_N`) and run all cells. For each year it saves the commune table and
  the top-10 rankings in `data/`, then runs the stability comparison between years.
- **`BAAC_exploration.ipynb`**: descriptive statistics (accidents per year, by month, day
  and hour, severity, conditions, who is involved, concentration of accidents across
  communes). Figures are saved in `data/exploration/`.

### From the command line

```bash
# Aggregates by commune for one year, exported to output_communes/
python commune_analysis.py --year 2025 --out output_communes

# Top 10 communes for each rule, saved to data/
python commune_rankings.py --year 2025 --min-accidents 30 --top-n 10 --out data
```

### As a library

```python
from baac import BAACDataset, DataGouvLoader
from commune_analysis import CommuneAggregator, build_idf_dataset, fetch_idf_communes
from commune_rankings import CommuneRanker

ds = BAACDataset.from_data_gouv(2025, loader=DataGouvLoader(cache_dir="cache"))
idf = build_idf_dataset(ds)
by_commune = CommuneAggregator(idf, reference_communes=fetch_idf_communes()).by_commune()
CommuneRanker(by_commune, year=2025).save("data")
```

## Outputs

Running the main notebook produces, in `data/`:

| File | Content |
|---|---|
| `top10_severity_<year>.csv` / `.png` | Top 10 communes by severity |
| `top10_vulnerability_<year>.csv` / `.png` | Top 10 communes by vulnerability |
| `by_commune_2022-2025.csv` | All indicators, one row per (year, commune) |
| `baac_<year>_schemas.png` | Columns and types of each table, per year |
| `exploration/` | Figures and tables from the exploration notebook |

## Limitations

- Communes are identified by their INSEE code (`com`) as stored in the files. Some codes may
  not match the current official list (merged communes, Paris coded by arrondissement).
- The vehicle category codes (`catv`) follow the BAAC nomenclature in use since 2019. They
  should be checked against the official data dictionary of each year.
- The BAAC only records accidents with at least one injured person that were reported to the
  police. Accidents with material damage only are not included.
- The z-tests use a normal approximation, which is rough for communes with few accidents.
