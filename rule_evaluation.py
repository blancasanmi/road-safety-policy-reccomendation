"""
rule_evaluation.py
==================
Compares our two priority rules, and only those two, for section 5 of the report:
    severity       killed + hospitalised per 100 accidents
    vulnerability  % of accidents with at least one pedestrian, cyclist or PMD user

It reuses the loader (`baac.py`), the cache (`cache/`), the Île-de-France filter and the commune
aggregation (`commune_analysis.py`) and the ranking (`commune_rankings.py`). It does not change
any of their outputs: everything it writes goes to `data/evaluation/`.

What it computes
----------------
1. Selections: our two actual selections (communes in the top 10 of a rule in BOTH 2024 and
   2025: 4 for severity, 9 for vulnerability) and, to compare the two rules under the same
   budget, the 2025 top 10 of each rule.
2. Coverage: the share of all Île-de-France casualties of a year that occur in each selection,
   in total, by road-user group and by age group, for all casualties and for severe ones.
   Measured in 2023, 2024 and 2025 with the selections kept fixed. 2024 and 2025 are labelled
   in-sample. A stability check selects on the 2023 top 10 and measures 2024 and 2025.
3. Overlap, one table per rule: shared communes and Jaccard index between our stable selection
   and the top 10 of 2023, 2024 and 2025 (how much the list changes from year to year).
4. Sensitivity: our 2024+2025 selection with thresholds of 20 and 50 accidents (instead of 30)
   and with a top 5 and a top 15 (instead of a top 10).

2022 is not used anywhere.

Usage:
    python rule_evaluation.py              # reads the raw files from cache/ only
    python rule_evaluation.py --online     # asks data.gouv.fr for the file list first
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from baac import BAACDataset, DataGouvLoader
from commune_analysis import CommuneAggregator, build_idf_dataset
from commune_rankings import SEVERITY, VULNERABILITY, CommuneRanker, RankingRule
from vehicle_categories import CATV_LABELS

log = logging.getLogger(__name__)

YEARS = (2023, 2024, 2025)          # years we measure; 2022 is left out on purpose
SELECTION_YEARS = (2024, 2025)      # our selection = top N in both of these years
LIST_YEAR = 2025                    # year of the same-budget top-10 lists
CHECK_YEAR = 2023                   # stability check: select on this year, measure later ones
MIN_ACCIDENTS = 30
TOP_N = 10

# Figures from the report (section 3.2), used as a check that we load the same data
REPORT_ACCIDENTS = {2023: 15_943, 2024: 15_366, 2025: 14_760}

# Our actual selections (instructions.md, section 3): the script must find exactly these
EXPECTED_SELECTION = {
    "severity": {"77186", "77284", "78551", "95018"},
    "vulnerability": {"75101", "75102", "75103", "75104", "75105",
                      "75106", "75109", "75110", "75111"},
}

# ----------------------------------------------------------------------
# Road-user and age groups
# ----------------------------------------------------------------------
# Pedestrians are found from their role (catu = 3), whatever vehicle hit them. Everybody else
# is grouped by the category (catv) of the vehicle they were in. The cyclist and PMD codes are
# the ones the vulnerability rule already uses (CommuneAggregator); the labels of every code
# come from vehicle_categories.py.
PEDESTRIAN_CATU = CommuneAggregator.PEDESTRIAN_CATU
VEHICLE_GROUPS = {
    "cyclist": set(CommuneAggregator.CYCLIST_CATV),           # bicycle, e-bike
    "pmd": set(CommuneAggregator.EDV_CODES),                  # e-scooter and other PMDs
    "m2w": {2, 30, 31, 32, 33, 34},                           # mopeds, scooters, motorcycles
    "car": {7},                                               # car (VL) alone
}
ROAD_USER_ORDER = ["pedestrian", "cyclist", "pmd", "m2w", "car", "other"]
ROAD_USER_LABELS = {"pedestrian": "Ped.", "cyclist": "Cyclist", "pmd": "PMD",
                    "m2w": "M2W", "car": "Car", "other": "Other"}

AGE_BINS = [(0, 17, "0-17"), (18, 24, "18-24"), (25, 64, "25-64"), (65, 120, "65+")]
AGE_ORDER = [b[2] for b in AGE_BINS] + ["unknown"]

for _group, _codes in VEHICLE_GROUPS.items():      # every code must be a known BAAC category
    assert _codes <= set(CATV_LABELS), f"{_group}: codes not in vehicle_categories.py"

# ----------------------------------------------------------------------
# Rules
# ----------------------------------------------------------------------
# Only our two rules, as defined in commune_rankings.py
RULES = (SEVERITY, VULNERABILITY)
RULE_LABELS = {"severity": "Severity", "vulnerability": "Vulnerability"}


@dataclass(frozen=True)
class Selection:
    """A fixed set of communes, chosen by one rule on some year(s)."""
    key: str             # short id used in the CSVs
    label: str           # label used in the tables
    short: str           # very short label (overlap matrix)
    rule: str            # rule name
    chosen_on: str       # e.g. "2025" or "2024+2025"
    kind: str            # "our selection", "same budget" or "stability check"
    communes: frozenset


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
class CacheOnlyLoader(DataGouvLoader):
    """Same loader, but finds the files in cache/ without asking data.gouv.fr.

    A cached file is named <resource id>_<last-modified stamp>.csv. Its table is recognised
    from its columns and its year from the first accident number (which starts with the year).
    When a table of a year is cached twice, the most recently modified file is used, as the
    online loader does. The registered-vehicle table is not needed here and is skipped.
    """

    @staticmethod
    def _header_and_year(path: Path) -> tuple[list[str], str] | None:
        raw = path.read_bytes()[:20_000]
        for enc in ("utf-8-sig", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        sep = ";" if text.split("\n", 1)[0].count(";") >= text.split("\n", 1)[0].count(",") else ","
        reader = csv.reader(io.StringIO(text), delimiter=sep)   # handles a newline inside a header
        try:
            header, first = next(reader), next(reader)
        except StopIteration:
            return None
        return [h.strip().lower() for h in header], first[0].strip()[:4]

    def list_resources(self, year: int) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for path in sorted(self.cache_dir.glob("*.csv")):
            m = re.fullmatch(r"(.+)_([0-9A-Za-z]+)", path.stem)
            parsed = self._header_and_year(path) if m else None
            if parsed is None:
                continue
            cols, file_year = parsed
            if file_year != str(year):
                continue
            if "catu" in cols:
                key = "usagers"
            elif "catv" in cols:
                key = "vehicules"
            elif "catr" in cols:
                key = "lieux"
            elif "jour" in cols and "com" in cols:
                key = "caract"
            else:
                continue                                      # registered vehicles: not needed
            res = {"id": m.group(1), "last_modified": m.group(2), "title": path.name}
            if key not in found or res["last_modified"] > found[key]["last_modified"]:
                found[key] = res
        missing = [k for k in ("caract", "lieux", "usagers", "vehicules") if k not in found]
        if missing:
            raise FileNotFoundError(f"No cached file for {missing} in {year}: run with --online once.")
        return found


@dataclass
class YearData:
    year: int
    accidents: int              # Île-de-France accidents
    by_commune: pd.DataFrame    # CommuneAggregator.by_commune()
    persons: pd.DataFrame       # one row per casualty: com, severe, road_user, age_group


def road_user_group(catu: pd.Series, catv: pd.Series) -> pd.Series:
    group = pd.Series("other", index=catu.index)
    for name, codes in VEHICLE_GROUPS.items():
        group[catv.isin(codes)] = name
    group[catu.eq(PEDESTRIAN_CATU)] = "pedestrian"     # role wins over the vehicle that hit them
    return group


def age_group(year: int, an_nais: pd.Series) -> pd.Series:
    age = year - pd.to_numeric(an_nais, errors="coerce")
    group = pd.Series("unknown", index=an_nais.index)
    for low, high, label in AGE_BINS:
        group[age.between(low, high)] = label           # missing or impossible ages stay unknown
    return group


def load_year(year: int, loader: DataGouvLoader) -> YearData:
    idf = build_idf_dataset(BAACDataset.from_data_gouv(year, loader=loader))
    by = CommuneAggregator(idf).by_commune()

    u = idf.users_with_vehicle(("catv",))
    catu = pd.to_numeric(u["catu"], errors="coerce")
    catv = pd.to_numeric(u["catv"], errors="coerce")
    grav = pd.to_numeric(u["grav"], errors="coerce")
    people = pd.DataFrame({
        "com": u["com"],
        "casualty": grav.isin([2, 3, 4]),               # killed, hospitalised, light injury
        "severe": grav.isin([2, 3]),                    # killed, hospitalised
        "road_user": road_user_group(catu, catv),
        "age_group": age_group(year, u["an_nais"]),
    })
    persons = people[people["casualty"]].drop(columns="casualty").reset_index(drop=True)

    # Checks: same totals as the commune aggregation and as the report
    n_acc = int(by["accidents"].sum())
    assert n_acc == REPORT_ACCIDENTS[year], f"{year}: {n_acc} accidents, report says {REPORT_ACCIDENTS[year]}"
    assert len(persons) == by[["killed", "hospitalised", "light_injury"]].to_numpy().sum(), \
        "casualty count differs from the commune aggregation"
    assert persons["severe"].sum() == by[["killed", "hospitalised"]].to_numpy().sum(), \
        "severe count differs from the commune aggregation"
    log.info("%s: %s accidents, %s casualties", year, f"{n_acc:,}", f"{len(persons):,}")
    return YearData(year, n_acc, by, persons)


def commune_names(cache_dir: Path) -> dict[str, str]:
    """{code: short name} from the cached geo.api.gouv.fr outlines (made by the map script)."""
    names = {}
    for file in ("idf_communes.geojson", "paris_arrondissements.geojson"):
        path = cache_dir / file
        if not path.exists():
            log.warning("%s not in the cache: communes are shown by code only.", file)
            continue
        for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
            p = f["properties"]
            names[p["code"]] = re.sub(r"\s+Arrondissement$", "", p["nom"])   # 'Paris 10e'
    return names


# ----------------------------------------------------------------------
# 1. Selections
# ----------------------------------------------------------------------
def top_communes(by: pd.DataFrame, year: int, rule: RankingRule,
                 min_accidents: int = MIN_ACCIDENTS, top_n: int = TOP_N) -> pd.DataFrame:
    """Same ranking as commune_rankings.py (threshold, ties broken by accidents then code)."""
    return CommuneRanker(by, year=year, min_accidents=min_accidents, top_n=top_n).top(rule)


def our_selection(data: dict[int, YearData], rule: RankingRule,
                  min_accidents: int = MIN_ACCIDENTS, top_n: int = TOP_N) -> frozenset:
    """Communes in the top N of the rule in every selection year (2024 and 2025)."""
    sets = [set(top_communes(data[y].by_commune, y, rule, min_accidents, top_n)["com"])
            for y in SELECTION_YEARS]
    return frozenset(set.intersection(*sets))


def build_selections(data: dict[int, YearData]) -> tuple[list[Selection], list[Selection]]:
    """(main selections, stability-check selections).

    Main: our selection of each rule, then the 2025 top 10 of each rule (same budget of 10).
    """
    main = []
    for rule in RULES:
        communes = our_selection(data, rule)
        assert communes == EXPECTED_SELECTION[rule.name], (
            f"Our {rule.name} selection changed: {sorted(communes)}")
        main.append(Selection(f"our_{rule.name}", f"{RULE_LABELS[rule.name]}: our selection",
                              f"{rule.name[0].upper()}-stable", rule.name,
                              "+".join(map(str, SELECTION_YEARS)), "our selection", communes))

    main += [top10_selection(data, r, LIST_YEAR, "same budget") for r in RULES]
    check = [top10_selection(data, r, CHECK_YEAR, "stability check") for r in RULES]
    return main, check


def top10_selection(data: dict[int, YearData], rule: RankingRule, year: int,
                    kind: str) -> Selection:
    """The top 10 of one rule in one year, as a Selection (short label e.g. 'S-25')."""
    return Selection(f"{rule.name}_top10_{year}", f"{RULE_LABELS[rule.name]}: top 10 {year}",
                     f"{rule.name[0].upper()}-{year % 100}", rule.name, str(year), kind,
                     frozenset(top_communes(data[year].by_commune, year, rule)["com"]))


def overlap_sets(data: dict[int, YearData], main: list[Selection]) -> dict[str, list[Selection]]:
    """For each rule: our stable selection, then its top 10 of 2023, 2024 and 2025."""
    return {rule.name: [next(s for s in main if s.key == f"our_{rule.name}")]
            + [top10_selection(data, rule, y, "yearly top 10") for y in YEARS]
            for rule in RULES}


def top_lists(data: dict[int, YearData], names: dict[str, str]) -> pd.DataFrame:
    rows = []
    for r in RULES:
        top = top_communes(data[LIST_YEAR].by_commune, LIST_YEAR, r)
        for _, t in top.iterrows():
            rows.append({"rule": r.name, "rank": t["rank"], "com": t["com"],
                         "name": names.get(t["com"], t["com"]), "dep": t["dep"],
                         "accidents": t["accidents"], "value": t[r.metric]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 2. Coverage
# ----------------------------------------------------------------------
def status(sel: Selection, year: int) -> str:
    if sel.kind == "stability check":
        return f"stability check (selected on {CHECK_YEAR})"
    # 2023 is not a selection year, but we looked at it in the stability checks: not a test
    return "in-sample" if year in SELECTION_YEARS else "stability-check year, not a selection year"


def coverage(data: dict[int, YearData], main: list[Selection],
             check: list[Selection]) -> pd.DataFrame:
    """Long table: one row per selection x year x casualty type x group."""
    plan = [(s, y) for s in main for y in YEARS]
    plan += [(s, y) for s in check for y in YEARS if y > CHECK_YEAR]
    rows = []
    for sel, year in plan:
        persons = data[year].persons
        for ctype, sub in (("all", persons), ("severe", persons[persons["severe"]])):
            inside = sub["com"].isin(sel.communes)
            base = {"selection": sel.key, "label": sel.label, "kind": sel.kind,
                    "chosen_on": sel.chosen_on, "n_communes": len(sel.communes),
                    "year": year, "status": status(sel, year), "casualties": ctype}
            rows.append({**base, "split": "total", "group": "total",
                         "in_selection": int(inside.sum()), "idf_total": len(sub)})
            for split, order in (("road_user", ROAD_USER_ORDER), ("age_group", AGE_ORDER)):
                idf = sub[split].value_counts().reindex(order, fill_value=0)
                ins = sub.loc[inside, split].value_counts().reindex(order, fill_value=0)
                # each split must add up to its total
                assert idf.sum() == len(sub) and ins.sum() == inside.sum(), f"{split} does not add up"
                assert set(sub[split]) <= set(order), f"unexpected {split} values"
                rows.extend({**base, "split": split, "group": g,
                             "in_selection": int(ins[g]), "idf_total": int(idf[g])} for g in order)
    out = pd.DataFrame(rows)
    out["share"] = out["in_selection"] / out["idf_total"].where(out["idf_total"] > 0)
    assert out["share"].dropna().between(0, 1).all(), "a share is outside [0, 1]"
    return out


def coverage_wide(cov: pd.DataFrame) -> pd.DataFrame:
    """Main table: one row per selection x year x casualty type, one column per group."""
    cov = cov.assign(column=cov["split"].map({"total": "", "road_user": "ru_", "age_group": "age_"})
                     + cov["group"])
    keys = ["selection", "label", "kind", "chosen_on", "n_communes", "year", "status", "casualties"]
    wide = cov.set_index(keys + ["column"])["share"].unstack("column").reset_index()
    # keep the order in which the selections were built (ours, same budget, checks)
    position = {key: i for i, key in enumerate(cov["selection"].unique())}
    wide = (wide.assign(_pos=wide["selection"].map(position))
            .sort_values(["casualties", "year", "_pos"]).drop(columns="_pos"))
    order = (["total"] + [f"ru_{g}" for g in ROAD_USER_ORDER] + [f"age_{g}" for g in AGE_ORDER])
    return wide[keys + order]


def idf_totals(data: dict[int, YearData]) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        p = data[year].persons
        for ctype, sub in (("all", p), ("severe", p[p["severe"]])):
            row = {"year": year, "casualties": ctype, "accidents": data[year].accidents,
                   "total": len(sub)}
            row.update({f"ru_{g}": int((sub["road_user"] == g).sum()) for g in ROAD_USER_ORDER})
            row.update({f"age_{g}": int((sub["age_group"] == g).sum()) for g in AGE_ORDER})
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 3. Overlap
# ----------------------------------------------------------------------
def overlap(selections: list[Selection], names: dict[str, str]) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(selections, 2):
        shared = a.communes & b.communes
        union = a.communes | b.communes
        rows.append({"a": a.key, "b": b.key, "n_a": len(a.communes), "n_b": len(b.communes),
                     "shared": len(shared), "jaccard": len(shared) / len(union) if union else float("nan"),
                     "shared_communes": "; ".join(names.get(c, c) for c in sorted(shared))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 4. Sensitivity
# ----------------------------------------------------------------------
def sensitivity(data: dict[int, YearData], names: dict[str, str]) -> pd.DataFrame:
    variants = [("baseline", MIN_ACCIDENTS, TOP_N),
                ("threshold 20", 20, TOP_N), ("threshold 50", 50, TOP_N),
                ("top 5", MIN_ACCIDENTS, 5), ("top 15", MIN_ACCIDENTS, 15)]

    def fmt(coms):
        return "; ".join(f"{c} {names.get(c, '')}".strip() for c in sorted(coms))

    rows = []
    for rule in (SEVERITY, VULNERABILITY):
        base = our_selection(data, rule)
        for label, threshold, top_n in variants:
            sel = our_selection(data, rule, threshold, top_n)
            rows.append({"rule": rule.name, "variant": label, "min_accidents": threshold,
                         "top_n": top_n, "n_selected": len(sel),
                         "n_entered": len(sel - base), "n_left": len(base - sel),
                         "selected": fmt(sel), "entered": fmt(sel - base), "left": fmt(base - sel)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# LaTeX tables (same style as main.tex: \hline, \footnotesize, no booktabs)
# ----------------------------------------------------------------------
def tex(text) -> str:
    text = str(text)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        text = text.replace(a, b)
    return text


def pct(x) -> str:
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def short_name(name: str) -> str:
    return name.replace("Saint-", "St-").replace("Sainte-", "Ste-")


def table_env(body: list[str], colspec: str, caption: str, label: str, wide: bool,
              before_tabular: str | None = None) -> str:
    """table* spans both columns of the report; table fits in one."""
    env = "table*" if wide else "table"
    return "\n".join([
        f"\\begin{{{env}}}[t]", "\\centering", "\\footnotesize",
        *([before_tabular] if before_tabular else []),
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colspec}}}", "\\hline", *body, "\\hline",
        "\\end{tabular}", f"\\end{{{env}}}", ""])


def tex_top_lists(lists: pd.DataFrame) -> str:
    head = "Rank & " + " & ".join(RULE_LABELS[r.name] for r in RULES) + " \\\\"
    body = [head, "\\hline"]
    for rank in range(1, TOP_N + 1):
        cells = []
        for r in RULES:
            row = lists[(lists["rule"] == r.name) & (lists["rank"] == rank)]
            if row.empty:
                cells.append("")
                continue
            t = row.iloc[0]
            cells.append(f"{tex(short_name(t['name']))} ({t['value']:.1f})")
        body.append(f"{rank} & " + " & ".join(cells) + " \\\\")
    caption = (f"Top {TOP_N} communes of each rule, Île-de-France {LIST_YEAR} "
               f"(communes with $\\geq$ {MIN_ACCIDENTS} accidents). In brackets: killed + "
               "hospitalised per 100 accidents (severity) and \\% of accidents with at least one "
               "pedestrian, cyclist or personal mobility device user (vulnerability).")
    return table_env(body, "r" + "l" * len(RULES), caption, "tab:eval-top10", wide=False)


def tex_coverage(wide: pd.DataFrame, totals: pd.DataFrame, main: list[Selection],
                 check: list[Selection], ctype: str) -> str:
    cols = ["total"] + [f"ru_{g}" for g in ROAD_USER_ORDER] + [f"age_{g}" for g in AGE_ORDER[:-1]]
    n_cols = 2 + len(cols)
    head = ("Selection & $n$ & All & " + " & ".join(ROAD_USER_LABELS[g] for g in ROAD_USER_ORDER)
            + " & " + " & ".join(g.replace("-", "--") for g in AGE_ORDER[:-1]) + " \\\\")
    body = [head]
    w = wide[wide["casualties"] == ctype]
    blocks = [(y, main, f"Measured in {y} ({status(main[0], y)})") for y in YEARS]
    blocks += [(y, check, f"Stability check: {CHECK_YEAR} top 10, measured in {y}")
               for y in YEARS if y > CHECK_YEAR]
    for year, sels, title in blocks:
        body += ["\\hline", f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{{tex(title)}}}}} \\\\"]
        for sel in sels:
            row = w[(w["selection"] == sel.key) & (w["year"] == year)].iloc[0]
            body.append(f"{tex(sel.label)} & {len(sel.communes)} & "
                        + " & ".join(pct(row[c]) for c in cols) + " \\\\")
        t = totals[(totals["year"] == year) & (totals["casualties"] == ctype)].iloc[0]
        body.append("\\textit{IdF casualties (count)} & & "
                    + " & ".join(f"{int(t[c]):,}".replace(",", "{,}") for c in cols) + " \\\\")
    what = "all casualties (killed, hospitalised or lightly injured)" if ctype == "all" \
        else "severe casualties (killed or hospitalised)"
    caption = (f"Share (\\%) of the Île-de-France {what} of each year that occur in the communes of "
               "each selection, in total, by road-user group and by age group. The selections are "
               f"fixed. Our selection: communes in the top 10 of the rule in both "
               f"{SELECTION_YEARS[0]} and {SELECTION_YEARS[1]}. Top 10 {LIST_YEAR}: the same rule "
               "with the full budget of 10 communes. "
               f"{SELECTION_YEARS[0]} and {SELECTION_YEARS[1]} are in-sample. The stability check "
               f"selects on the {CHECK_YEAR} top 10; it is not an untouched test. "
               "Ped.: pedestrian; Cyclist incl.\\ e-bike; PMD: personal mobility device "
               "(e-scooter); M2W: motorised two-wheeler; Car: car occupant. Casualties of unknown "
               "age are counted in All but not shown by age.")
    return table_env(body, "lr" + "r" * len(cols), caption, f"tab:eval-coverage-{ctype}",
                     wide=True, before_tabular="\\setlength{\\tabcolsep}{3.5pt}")


def tex_overlap(rule: RankingRule, selections: list[Selection], ov: pd.DataFrame) -> str:
    """One matrix per rule. Values above 0 are in bold so that they stand out from the zeros."""
    def bold_if_positive(value: float, text: str) -> str:
        return f"\\textbf{{{text}}}" if value > 0 else text

    get = {(r.a, r.b): r for r in ov.itertuples()} | {(r.b, r.a): r for r in ov.itertuples()}
    body = [" & " + " & ".join(s.short for s in selections) + " \\\\", "\\hline"]
    for i, a in enumerate(selections):
        cells = []
        for j, b in enumerate(selections):
            if i == j:
                cells.append(f"({len(a.communes)})")
                continue
            pair = get[(a.key, b.key)]
            if j > i:                                              # upper: shared communes
                cells.append(bold_if_positive(pair.shared, str(pair.shared)))
            else:                                                  # lower: Jaccard
                cells.append(bold_if_positive(pair.jaccard, f"{pair.jaccard:.2f}"))
        body.append(f"{a.short} & " + " & ".join(cells) + " \\\\")
    letter = rule.name[0].upper()
    caption = (f"Overlap between the {rule.name} selections. Above the diagonal: number of shared "
               "communes; below: Jaccard index (shared / union); diagonal: size of the selection. "
               "Values above zero are in bold. "
               f"{letter}-stable: our selection (top {TOP_N} in both {SELECTION_YEARS[0]} and "
               f"{SELECTION_YEARS[1]}); {letter}-23, {letter}-24, {letter}-25: top {TOP_N} of "
               f"{', '.join(map(str, YEARS[:-1]))} and {YEARS[-1]}.")
    return table_env(body, "l" + "c" * len(selections), caption, f"tab:eval-overlap-{rule.name}",
                     wide=False)


def tex_sensitivity(sens: pd.DataFrame, names: dict[str, str]) -> str:
    def names_only(cell: str) -> str:
        if not cell:
            return "--"
        return ", ".join(tex(short_name(names.get(c.split(" ", 1)[0], c.split(" ", 1)[0])))
                         for c in cell.split("; "))

    def variant_label(r) -> str:
        if r.variant == "baseline":
            return "Baseline"
        if r.variant.startswith("threshold"):
            return f"$\\geq${r.min_accidents} acc."
        return f"Top {r.top_n}"

    # one block per rule (a heading row instead of a rule column, to fit in one column)
    body = ["Variant & $n$ & Enter & Leave \\\\"]
    for rule in ("severity", "vulnerability"):
        body += ["\\hline", f"\\multicolumn{{4}}{{l}}{{\\textit{{{rule.capitalize()} rule}}}} \\\\"]
        for r in sens[sens["rule"] == rule].itertuples():
            body.append(f"{variant_label(r)} & {r.n_selected} & {names_only(r.entered)} & "
                        f"{names_only(r.left)} \\\\")
    caption = (f"Sensitivity of our selection to the accident threshold and to the size of the "
               f"top list. Baseline: communes in the top {TOP_N} in both {SELECTION_YEARS[0]} and "
               f"{SELECTION_YEARS[1]}, among communes with $\\geq$ {MIN_ACCIDENTS} accidents. "
               "Each variant changes one of the two. Enter / Leave: communes added to or removed "
               "from the baseline list.")
    return table_env(body, "lrp{2.9cm}p{2.9cm}", caption, "tab:eval-sensitivity",
                     wide=False, before_tabular="\\setlength{\\tabcolsep}{3pt}")


# ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--out", default="data/evaluation")
    parser.add_argument("--online", action="store_true",
                        help="ask data.gouv.fr for the file list (downloads files not yet cached)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    cache, out = Path(args.cache), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    loader = (DataGouvLoader if args.online else CacheOnlyLoader)(cache_dir=cache)
    data = {y: load_year(y, loader) for y in YEARS}
    names = commune_names(cache)

    main_sel, check_sel = build_selections(data)
    lists = top_lists(data, names)
    cov = coverage(data, main_sel, check_sel)
    wide = coverage_wide(cov)
    totals = idf_totals(data)
    ov_sets = overlap_sets(data, main_sel)
    ov = {rule: overlap(sels, names) for rule, sels in ov_sets.items()}
    sens = sensitivity(data, names)

    pd.DataFrame([{"selection": s.key, "label": s.label, "kind": s.kind, "rule": s.rule,
                   "chosen_on": s.chosen_on, "n_communes": len(s.communes),
                   "communes": "; ".join(f"{c} {names.get(c, '')}".strip() for c in sorted(s.communes))}
                  for s in main_sel + check_sel]).to_csv(out / "selections.csv", index=False)
    lists.to_csv(out / f"top10_lists_{LIST_YEAR}.csv", index=False)
    cov.to_csv(out / "coverage_long.csv", index=False)
    wide.to_csv(out / "coverage.csv", index=False)
    totals.to_csv(out / "idf_casualty_totals.csv", index=False)
    for rule, table in ov.items():
        table.to_csv(out / f"overlap_{rule}.csv", index=False)
    sens.to_csv(out / "sensitivity.csv", index=False)

    tables = {
        f"top10_lists_{LIST_YEAR}.tex": tex_top_lists(lists),
        "coverage_all.tex": tex_coverage(wide, totals, main_sel, check_sel, "all"),
        "coverage_severe.tex": tex_coverage(wide, totals, main_sel, check_sel, "severe"),
        "sensitivity.tex": tex_sensitivity(sens, names),
    }
    for rule in RULES:
        tables[f"overlap_{rule.name}.tex"] = tex_overlap(rule, ov_sets[rule.name], ov[rule.name])
    for file, text in tables.items():
        (out / file).write_text(text, encoding="utf-8")

    # Short printout
    pd.set_option("display.width", 200)
    print("\nSelections:")
    for s in main_sel + check_sel:
        print(f"  {s.kind:<16} {s.label:<32} {sorted(s.communes)}")
    show = wide[wide["year"] == LIST_YEAR].drop(columns=["selection", "status", "age_unknown"])
    print(f"\nCoverage in {LIST_YEAR} (shares):")
    print(show.round(3).to_string(index=False))
    for rule, table in ov.items():
        print(f"\nOverlap, {rule}:")
        print(table.drop(columns="shared_communes").round(2).to_string(index=False))
    print("\nSensitivity:")
    print(sens.drop(columns="selected").to_string(index=False))
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
