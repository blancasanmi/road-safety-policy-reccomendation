# Road safety in Île-de-France: which communes should be assessed first?

Code for the public policy class project (Project 6, *Prioritising communes for road-safety
assessment*). The guiding question is:

> If accident statistics and citizens' reported experiences identify different priorities,
> which should guide road-safety decisions, and who should decide?

The project combines two sources:

1. **Recorded accidents** from the French national road-accident database (**BAAC**,
   *Bulletins d'Analyse des Accidents Corporels*). They are used to rank the communes of
   Île-de-France with two priority rules.
2. **Cyclists' comments** from the 2025 FUB cycling survey (*Baromètre des villes
   cyclables*). They are read for one commune each rule selected and one it excluded, to see
   whether citizens' experience agrees with the statistics.

This README explains what each file does, which data versions were used, and how to
reproduce every result of the report.

---

## Contents

- [Scope and decisions](#scope-and-decisions)
- [Repository structure](#repository-structure)
- [Environment](#environment)
- [Data and versions](#data-and-versions)
- [How to reproduce the results](#how-to-reproduce-the-results)
- [Where each result of the report comes from](#where-each-result-of-the-report-comes-from)
- [Method details](#method-details)
- [Use of AI tools](#use-of-ai-tools)
- [Known limitations](#known-limitations)

---

## Scope and decisions

| Item | Choice |
|---|---|
| Region | Île-de-France, departments 75, 77, 78, 91, 92, 93, 94, 95. Paris is analysed by arrondissement (75101–75120). |
| Years in the report | **2023, 2024 and 2025.** The code also loads 2022 (see the note below), but the report's results use 2023–2025 only. |
| Rule 1: severity | `severe_per_100_accidents` = (killed + hospitalised people) / accidents × 100 |
| Rule 2: vulnerability | `pct_vulnerable_accidents` = % of accidents involving at least one pedestrian, cyclist or personal mobility device (PMD) user |
| Eligibility | Only communes with **at least 30 accidents** in a year are ranked. Ties are broken by the number of accidents, then by commune code. |
| Selection | Communes in the **top 10 of a rule in both 2024 and 2025**. 2023 is used for the stability checks. No year is used as an untouched test. |
| Severity selection (4) | 77186 Fontainebleau, 77284 Meaux, 78551 Saint-Germain-en-Laye, 95018 Argenteuil |
| Vulnerability selection (9) | Paris 1er, 2e, 3e, 4e, 5e, 6e, 9e, 10e, 11e |
| FUB case communes | Severity: 78551 Saint-Germain-en-Laye (selected) vs 92019 Châtenay-Malabry (excluded). Vulnerability: 75110 Paris 10e (selected) vs 75112 Paris 12e (excluded). |

**About 2022.** `BAAC.ipynb` and `BAAC_exploration.ipynb` were first run on 2022–2025, so
some intermediate files still include 2022 (`by_commune_2022-2025.csv`,
`top10_*_2022.csv`). The severity comments notebook also counts the years a commune was in
the top 10, including 2022, to break a tie between two candidate communes. The tables of the
report's evaluation section (`rule_evaluation.py`) use 2023–2025 only.

---

## Repository structure

```
roadsafety_policy/
├── baac.py                     # Loads, cleans and filters the BAAC tables of one year
├── commune_analysis.py         # Île-de-France filter + aggregation by commune (both rules)
├── commune_rankings.py         # Top-N communes per rule, saved as CSV and PNG tables
├── commune_stability.py        # Year-to-year stability checks of the rankings
├── vehicle_categories.py       # Vehicle categories (catv): are e-scooters identifiable?
├── rule_evaluation.py          # Evaluation of the two rules (coverage, overlap, sensitivity)
├── selected_communes_map.py    # Map of the selected and excluded communes
├── BAAC.ipynb                  # Main pipeline: loads every year, ranks, checks stability
├── BAAC_exploration.ipynb      # Descriptive statistics and figures
├── FUB_notebooks/
│   ├── severity_comments_analysis_Final.ipynb   # FUB comments: Saint-Germain-en-Laye vs Châtenay-Malabry
│   └── vulnerability_comments_analysis.ipynb    # FUB comments: Paris 10e vs Paris 12e
├── baac_2025_schemas.png       # Columns and types of the 2025 BAAC tables
├── cache/                      # Raw downloads (not tracked by git)
└── data/                       # All outputs (not tracked by git)
```

`cache/` and `data/` are in `.gitignore`. They are recreated when you run the code. The FUB
input files are not in the repository (see [FUB comments](#3-fub-comments-2025-survey)).

---

## Environment

The results were produced with **Python 3.14.2** in a conda environment (`ml_env`) with
these package versions:

| Package | Version | Used by |
|---|---|---|
| pandas | 3.0.6 | everything |
| numpy | (pandas dependency) | everything |
| requests | 2.34.2 | downloads from data.gouv.fr and geo.api.gouv.fr |
| matplotlib | 3.10.7 | figures |
| seaborn | 0.13.2 | `BAAC_exploration.ipynb` |
| geopandas | 1.2.0 | `selected_communes_map.py` |
| shapely | 2.2.0 | `vulnerability_comments_analysis.ipynb` |
| scipy | 1.16.3 | Fisher exact tests in both FUB notebooks |
| scikit-learn | 1.8.0 | TF-IDF and Cohen's kappa in the severity FUB notebook |
| jupyter / ipykernel | any | to run the notebooks |

To recreate it:

```bash
conda create -n roadsafety python=3.14
conda activate roadsafety
pip install pandas==3.0.6 requests==2.34.2 matplotlib==3.10.7 seaborn==0.13.2 \
            geopandas==1.2.0 shapely==2.2.0 scipy==1.16.3 scikit-learn==1.8.0 jupyter
```

All commands below are run from the repository root, except the FUB notebooks (see
[step 5](#step-5-analyse-the-fub-comments)).

---

## Data and versions

### 1. BAAC accident records (data.gouv.fr)

Dataset: [*Bases de données annuelles des accidents corporels de la circulation routière,
années de 2005 à 2025*](https://www.data.gouv.fr/fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025/)
(slug set in `baac.py`, `DEFAULT_SLUG`).

Nothing needs to be downloaded by hand. `DataGouvLoader` (in `baac.py`) asks the
data.gouv.fr API for the files of a year, downloads them and keeps a copy in `cache/`. Each
cached file is named `<resource id>_<last-modified date>.csv`. If the publisher replaces a
file, the new version is downloaded instead of the old one.

Each year has four core tables, linked by the accident id `Num_Acc`, plus an optional
registration table:

| Table | Content | Used for |
|---|---|---|
| `Caract` | One row per accident: date, time, department, commune code (`com`), GPS, light, weather | Île-de-France filter, commune of each accident, counts of accidents |
| `Lieux` | The road: category, surface, layout | Descriptive analysis only |
| `Usagers` | One row per person: role (`catu`), injury severity (`grav`), year of birth | Severity rule (killed, hospitalised), pedestrians, age groups |
| `Vehicules` | One row per vehicle: category (`catv`) | Cyclists and PMD users (vulnerability rule), road-user groups |
| `vehicules-immatricules-baac` | Registration data, such as vehicle age | Optional, not used in the rankings |

**Versions used** (the date is the file's last-modified date on data.gouv.fr):

| Year | Caract | Lieux | Usagers | Vehicules |
|---|---|---|---|---|
| 2023 | `caract-2023.csv` (2024-10-28) | `lieux-2023.csv` (2024-10-23) | `usagers-2023.csv` (2024-10-23) | `vehicules-2023.csv` (2024-10-23) |
| 2024 | `Caract_2024.csv` (2025-10-21) | `Lieux_2024.csv` (2025-10-21) | `Usagers_2024.csv` (2025-10-21) | `Vehicules_2024.csv` (2025-12-29) |
| 2025 | `Caract_2025.csv` (2026-10-30) | `Lieux_2025.csv` (2026-10-30) | `Usagers_2025.csv` (2026-10-30) | `Vehicules_2025.csv` (2026-10-30, republished 2026-12-01) |
| 2022* | `carcteristiques-2022.csv` (2023-10-05) | `lieux-2022.csv` (2023-10-05) | `usagers-2022.csv` (2025-03-26) | `vehicules-2022.csv` (2023-10-05) |

\* Loaded by the notebooks only, not used in the report.

The 2025 vehicle files were republished on 2026-12-01, and the cache holds both versions.
`rule_evaluation.py` stops with an error if the accident totals or the two selections differ
from the report, so a rerun on a newer version is checked automatically. Expected
Île-de-France totals: **15,943 accidents in 2023, 15,366 in 2024 and 14,760 in 2025.**

### 2. Official list of communes and outlines (geo.api.gouv.fr)

- `commune_analysis.fetch_idf_communes()` gets the official list of Île-de-France communes,
  so that communes with 0 accidents still appear in the commune table.
- `selected_communes_map.py` downloads the commune outlines and the Paris arrondissement
  outlines and saves them in `cache/` (`idf_communes.geojson`,
  `paris_arrondissements.geojson`). The vulnerability FUB notebook reuses
  `paris_arrondissements.geojson`.

### 3. FUB comments (2025 survey)

Source: the [FUB open-data catalogue](https://opendata.parlons-velo.fr/), *Baromètre des
villes cyclables* 2025. The exports were made by the group and are **not stored in the
repository**. Put them next to the notebooks, in `FUB_notebooks/`, before running them.

| File | Content | Used by |
|---|---|---|
| `severity_2025_avec_95018.csv` | Free comments (*Commentaires libres*) for the four severity communes (77186, 77284, 78551, 95018). Columns `entry ID`, `commune ID`, `comment`. | Severity notebook |
| `severity_92019.csv` | Free comments for Châtenay-Malabry, same columns | Severity notebook |
| `severity_92049.csv`, `severity_94043.csv`, `severity_93071.csv`, `severity_78440.csv` | Optional: free comments for the other excluded-commune candidates (Montrouge, Le Kremlin-Bicêtre, Sevran, Les Mureaux). Missing files show as empty in the candidates table. | Severity notebook |
| `vulnerability_2025.csv` | Comments placed on the map in Paris, with `arrondissement_id`, `type_point` (`point_rouge`, `point_vert`, `stationnement`) and `description` | Vulnerability notebook (Paris 10e) |
| `arr_12_clean_comments.csv` | Comments placed on the map in the Paris file, with a WKT `geometry` and `description` | Vulnerability notebook (Paris 12e, kept when inside the 12e) |

On the map, **red comments** (`point_rouge`) mark places to improve as a priority, and
**green comments** (`point_vert`) mark places where the situation improved over the last two
years.

---

## How to reproduce the results

Run the steps in this order. Steps 1–4 use only the BAAC files and the public APIs. Step 5
also needs the FUB files above.

### Step 1. Build the commune tables and rankings: `BAAC.ipynb`

Open the notebook and run all cells. The settings are in the first cell: `YEARS`,
`MIN_ACCIDENTS = 30`, `TOP_N = 10`, `OUT_DIR = data`, `CACHE_DIR = cache`.

The first run downloads the BAAC files into `cache/`, which takes a few minutes. Later runs
read the cache. For each year the notebook:

1. loads and checks the tables (`BAACDataset.from_data_gouv` stops if a file does not
   belong to the requested year);
2. keeps the Île-de-France accidents and aggregates them by commune;
3. checks that no accident is lost in the aggregation;
4. saves the top 10 of each rule.

It then saves all years in one table and runs the stability checks (`commune_stability.py`).

Outputs in `data/`:

| File | Content |
|---|---|
| `by_commune_2022-2025.csv` | All indicators, one row per (year, commune) |
| `top10_severity_<year>.csv` / `.png` | Top 10 communes by severity, per year |
| `top10_vulnerability_<year>.csv` / `.png` | Top 10 communes by vulnerability, per year |
| `baac_<year>_schemas.png` | Columns and types of each table, per year |

### Step 2. Describe the data: `BAAC_exploration.ipynb`

Run all cells. It reuses the cache and saves its figures in `data/exploration/`:
`missing_values`, `accidents_per_year`, `when_accidents_happen` (month, day, hour),
`heatmap_weekday_hour`, `severity_by_year`, `conditions_severity`, `users_profile`,
`vehicle_categories`, `accidents_per_commune` and `accident_concentration` (all `.png`). The
report uses `accidents_per_year.png`, the month panel of `when_accidents_happen.png` and the
concentration of accidents across communes.

Some files in `data/exploration/` (`concentration_table.*`) come from an earlier version of
the notebook and are not recreated by it.

### Step 3. Evaluate the two rules: `rule_evaluation.py`

```bash
python rule_evaluation.py            # reads the raw files from cache/ (no internet)
python rule_evaluation.py --online   # asks data.gouv.fr for the file list first
```

It compares the two rules under the same budget and saves, in `data/evaluation/`, both CSV
files and LaTeX tables (`.tex`, in the report's style):

| File | Content |
|---|---|
| `selections.csv` | Our two selections (4 and 9 communes) and the 2025 top 10 of each rule |
| `top10_lists_2025.*` | The 2025 top 10 of each rule (same budget of 10 communes) |
| `coverage*.csv`, `coverage_all.tex`, `coverage_severe.tex` | Share of Île-de-France casualties in each selection, by road-user group and age group, 2023–2025 |
| `overlap_severity.*`, `overlap_vulnerability.*` | Overlap (shared communes, Jaccard index) between our selection and each year's top 10 |
| `sensitivity.*` | Selection with a 20 or 50 accident threshold, and with a top 5 or top 15 |
| `idf_casualty_totals.csv` | Casualty totals used as denominators |

The script **stops with an error** if:
- the accident totals differ from the report;
- a road-user or age split does not add up;
- a share is outside [0, 1];
- the two selections are not exactly the 4 + 9 communes listed above.

### Step 4. Draw the map: `selected_communes_map.py`

```bash
python selected_communes_map.py --out data/maps/selected_communes.png
```

It colours the selected communes (severity in red, vulnerability in blue) and the two
excluded communes (hatched), with a zoom on Paris. The commune lists are set at the top of
the script (`SEVERITY`, `VULNERABILITY`, `EXCLUDED_SEVERITY`, `EXCLUDED_VULNERABILITY`).

### Step 5. Analyse the FUB comments

Both notebooks read their inputs from the folder they are run in. Run them from
`FUB_notebooks/` after copying the files in:

| Copy into `FUB_notebooks/` | From |
|---|---|
| `by_commune_2022-2025.csv`, `top10_severity_2022.csv` to `top10_severity_2025.csv`, `top10_vulnerability_2023.csv` to `top10_vulnerability_2025.csv` | `data/` (step 1) |
| `paris_arrondissements.geojson` | `cache/` (step 4) |
| The FUB files of [section 3](#3-fub-comments-2025-survey) | The group's FUB exports |

The severity notebook also looks in `FUB_notebooks/data/`, and in `/content` when run on
Google Colab.

- **`severity_comments_analysis_Final.ipynb`** compares Saint-Germain-en-Laye (selected)
  with Châtenay-Malabry (excluded). It explains how both communes were chosen, cleans the
  comments, runs a keyword codebook on all of them, and draws a sample of 50 per commune.
  It then checks the keyword codes against the manual codes and tests the differences
  between the two communes. It ends with the evidence table.
- **`vulnerability_comments_analysis.ipynb`** compares Paris 10e (selected) with Paris 12e
  (excluded). It keeps the 10e's red and green comments, and the comments of the Paris file
  that fall inside the 12e outline. It cleans and samples them the same way, then tests the
  differences and builds the evidence table.

Both save their tables and figures in `FUB_notebooks/analysis_outputs/`. The sampling is
fixed (`SEED = 42`, `SAMPLE_SIZE = 50`, `MIN_WORDS = 4`). The manual codes of the 100
sampled comments of each notebook are written in the notebook itself. Rerunning it therefore
gives the same samples and the same tables without coding the comments again.

---

## Where each result of the report comes from

| Report section | Produced by | Output |
|---|---|---|
| Accidents per year, seasonality (Data, Appendix) | `BAAC_exploration.ipynb` | `data/exploration/accidents_per_year.png`, `when_accidents_happen.png` |
| Concentration of accidents across communes | `BAAC_exploration.ipynb` | `data/exploration/accident_concentration.png` (the shares are printed in the notebook) |
| Commune indicators and yearly rankings | `BAAC.ipynb` (`commune_analysis.py`, `commune_rankings.py`) | `data/by_commune_2022-2025.csv`, `data/top10_*` |
| Selecting the communes (top 10 in 2024 and 2025) | `BAAC.ipynb`, checked by `rule_evaluation.py` | `data/evaluation/selections.csv` |
| Evaluation of the rules (overlap, coverage, sensitivity) | `rule_evaluation.py` | `data/evaluation/*.tex`, `*.csv` |
| Map of the selected and excluded communes | `selected_communes_map.py` | `data/maps/selected_communes.png` |
| What the comments add: severity case | `FUB_notebooks/severity_comments_analysis_Final.ipynb` | `FUB_notebooks/analysis_outputs/` |
| What the comments add: vulnerability case | `FUB_notebooks/vulnerability_comments_analysis.ipynb` | `FUB_notebooks/analysis_outputs/` |

---

## Method details

### Loading and cleaning (`baac.py`)

- `DataGouvLoader` finds the files of a year by title and handles the differences between
  years: file names (including the `carcteristiques` typo of 2022), separators (`;` or `,`),
  encodings (UTF-8 or Latin-1) and renamed key columns (`Accident_Id`, `Id_accident`).
- Commune and department codes are kept as text, exactly as stored, so leading zeros and
  `2A`/`2B` are not lost.
- `check_year()` stops if a core table does not contain accidents of the requested year. It
  drops an optional table that does not match, which happened with the 2022–2024
  registration files.

### The two rules (`commune_analysis.py`)

- **Pedestrian:** `catu = 3`.
- **Cyclist:** a non-pedestrian in a vehicle with `catv` 1 (bicycle) or 80 (e-bike).
- **PMD user:** a non-pedestrian in a vehicle with `catv` 50 (motorised, e.g. e-scooter) or
  60 (non-motorised).
- **Severe:** `grav` 2 (killed) or 3 (hospitalised). An accident counts once in the
  vulnerability rule, however many vulnerable users it involves.
- Rates are left empty (not 0) for communes with no accident.
- Communes with 0 accidents are added from the official list. Paris (75056) is not counted
  as an empty commune, because the BAAC codes Paris by arrondissement.

### Rankings and stability (`commune_rankings.py`, `commune_stability.py`)

- Only communes with at least 30 accidents in the year are ranked. Ties are broken by the
  number of accidents, then by commune code.
- `YearComparison` compares two years. It reports:
  - the overlap of the top 10, against what chance would give;
  - the Spearman rank correlation;
  - a z-test on each commune's change in rate;
  - a verdict per commune (`KEEP`, `REVIEW`, `DROP`);
  - a ranking on the two years pooled.

### Evaluation (`rule_evaluation.py`)

- **Casualty:** killed, hospitalised or lightly injured (`grav` 2, 3, 4).
- **Road-user groups:**
  - pedestrian (`catu` 3);
  - cyclist (`catv` 1, 80);
  - PMD (`catv` 50, 60);
  - motorised two-wheeler (`catv` 2, 30–34);
  - car occupant (`catv` 7);
  - other.
- **Age groups:** age = year − year of birth; groups 0–17, 18–24, 25–64 and 65+.
- **Coverage** is descriptive and in-sample: it says where casualties occurred, not what an
  assessment would prevent.

### FUB comments (both notebooks in the folder FUB_notebooks)

- **Cleaning:** drop empty comments, duplicates and comments under 4 words.
- **Sampling:** 50 random comments per case commune (seed 42).
- **Coding:** each sampled comment is coded by hand into 7 themes (junction, speed,
  children, fear, infrastructure, conflict with other users, other), plus sub-tags that say
  what the problem is.
- **Testing:** differences between two communes use Fisher's exact test, with 95% Wilson
  intervals. With 7 themes, only p < 0.007 counts as a clear difference (Bonferroni).
- **Severity notebook only:** a 13-category keyword codebook is applied to all comments and
  checked against the manual codes (precision, recall, Cohen's kappa).

---

## Use of AI tools

- **No large language model (LLM) is part of the proposed workflow.** The two rules are
  transparent calculations on public data. The comments are read and coded by people, and
  the keyword codebook is a set of plain regular expressions.
- **During the project, an AI assistant (Claude) was used as a helper:**
  - to write and review code;
  - to draft the first labels of the sampled comments, which the group then read and
    checked.

  It was not evaluated as part of a public-service workflow, and its outputs were not used
  without a human check.

---

## Known limitations

- The BAAC only records injury accidents reported to the police. Near misses, unreported
  crashes and places that people avoid do not appear.
- Both rules are rates computed on a few dozen accidents per commune. The severity ranking
  in particular changes from year to year and with the threshold (see `sensitivity.*`).
- Commune codes are used as stored. Some may not match the current official list, for
  example merged communes.
- The vehicle category labels (`catv`) follow the BAAC nomenclature used since 2019. Check
  them against each year's official data dictionary.
- The FUB comments come from cyclists who chose to answer. Pedestrians, children, older
  people and non-cyclists are mostly absent, and the samples are small (50 per commune).
- The z-tests in `commune_stability.py` use a normal approximation, which is rough for
  communes with few accidents.
