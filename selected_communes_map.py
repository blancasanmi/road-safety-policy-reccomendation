"""
selected_communes_map.py
========================
Map of Île-de-France communes, coloured by the rule that selected them
(severity / vulnerability). Commune outlines come from geo.api.gouv.fr and are
cached in `cache/`. Paris arrondissements are shown in a zoomed inset.

Usage:
    python selected_communes_map.py --out data/maps/selected_communes.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import requests
from matplotlib.patches import Patch

SEVERITY = ["77186", "77284", "78551", "95018"]
VULNERABILITY = ["75101", "75102", "75103", "75104", "75105",
                 "75106", "75109", "75110", "75111"]

COLORS = {"severity": "#d1495b", "vulnerability": "#2e86ab", "other": "#ececec"}
EDGE = "#b5b5b5"
GEO_API = "https://geo.api.gouv.fr/communes"


def fetch(params: dict, cache: Path) -> gpd.GeoDataFrame:
    if not cache.exists():
        r = requests.get(GEO_API, params={**params, "fields": "nom,code,codeDepartement",
                                          "format": "geojson", "geometry": "contour"},
                         timeout=120)
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(r.content)
    return gpd.read_file(cache)


def load_communes(cache_dir: Path) -> gpd.GeoDataFrame:
    """IDF communes, with Paris (75056) replaced by its 20 arrondissements."""
    communes = fetch({"codeRegion": "11"}, cache_dir / "idf_communes.geojson")
    arr = fetch({"codeDepartement": "75", "type": "arrondissement-municipal"},
                cache_dir / "paris_arrondissements.geojson")
    communes = communes[communes["code"] != "75056"]
    gdf = gpd.GeoDataFrame(
        gpd.pd.concat([communes, arr], ignore_index=True), crs=communes.crs
    ).to_crs(2154)                                   # Lambert-93, the French official projection
    gdf["rule"] = "other"
    gdf.loc[gdf["code"].isin(SEVERITY), "rule"] = "severity"
    gdf.loc[gdf["code"].isin(VULNERABILITY), "rule"] = "vulnerability"
    missing = set(SEVERITY + VULNERABILITY) - set(gdf["code"])
    if missing:
        raise ValueError(f"Codes not found in the commune outlines: {sorted(missing)}")
    return gdf


def draw(gdf: gpd.GeoDataFrame, ax, linewidth: float) -> None:
    gdf.plot(ax=ax, color=gdf["rule"].map(COLORS), edgecolor=EDGE, linewidth=linewidth)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/maps/selected_communes.png")
    parser.add_argument("--cache", default="cache")
    args = parser.parse_args()

    gdf = load_communes(Path(args.cache))
    deps = gdf.dissolve(by="codeDepartement")

    fig, ax = plt.subplots(figsize=(10, 8.5), facecolor="white")
    draw(gdf, ax, linewidth=0.15)
    deps.boundary.plot(ax=ax, color="#333333", linewidth=1.0)
    for code, row in deps.iterrows():                # department numbers
        p = row.geometry.representative_point()
        if code not in ("75", "92", "93", "94"):     # inner ring is labelled in the inset
            ax.text(p.x, p.y, code, fontsize=15, fontweight="bold", color="#555555",
                    ha="center", va="center", alpha=0.6)

    offsets = {"78551": (-60, 25), "95018": (25, 30)}          # neighbours: keep labels apart
    for _, row in gdf[gdf["rule"] == "severity"].iterrows():   # names of severity communes
        p = row.geometry.representative_point()
        ax.annotate(row["nom"], (p.x, p.y), xytext=offsets.get(row["code"], (8, 8)),
                    textcoords="offset points", ha="center",
                    fontsize=9, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#333333", lw=0.6))

    # Paris inset (arrondissements are too small to see on the full map)
    paris = deps.loc["75"].geometry
    x0, y0, x1, y1 = paris.buffer(1500).bounds
    ins = ax.inset_axes([0.0, 0.0, 0.36, 0.33])
    draw(gdf, ins, linewidth=0.4)
    deps.boundary.plot(ax=ins, color="#333333", linewidth=1.0)
    for _, row in gdf[gdf["rule"] == "vulnerability"].iterrows():
        p = row.geometry.representative_point()
        ins.text(p.x, p.y, str(int(row["code"]) - 75100), fontsize=7, ha="center",
                 va="center", color="white", fontweight="bold")
    ins.set_xlim(x0, x1)
    ins.set_ylim(y0, y1)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_xlabel("")
    ins.set_ylabel("")
    for s in ins.spines.values():
        s.set_edgecolor("#333333")
    ins.set_title("Paris (arrondissements)", fontsize=9)
    ax.indicate_inset_zoom(ins, edgecolor="#333333")

    ax.set_axis_off()
    ax.set_title("Communes selected by each rule, Île-de-France (2023–2025)",
                 fontsize=14, fontweight="bold", loc="left")
    ax.legend(handles=[Patch(color=COLORS["severity"], label=f"Severity ({len(SEVERITY)})"),
                       Patch(color=COLORS["vulnerability"],
                             label=f"Vulnerability ({len(VULNERABILITY)})"),
                       Patch(facecolor=COLORS["other"], edgecolor=EDGE, label="Not selected")],
              loc="upper right", frameon=False, fontsize=10)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
    print(f"saved {out.resolve()}")


if __name__ == "__main__":
    main()
