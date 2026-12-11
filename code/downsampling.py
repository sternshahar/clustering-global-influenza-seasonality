from pathlib import Path
import argparse

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "downsampling"
KEYS = ["country", "location"]
K_VALUES = (2, 3)
N_REPLICATES = 500
N_PER_STRATUM = 14
SEED = 17


def latitude_stratum(latitude):
    if -60 <= latitude < -23.5:
        return "S −60° to −23.5°"
    if -23.5 <= latitude < 0:
        return "S −23.5° to 0°"
    if 0 <= latitude < 15:
        return "N 0° to 15°"
    if 15 <= latitude < 30:
        return "N 15° to 30°"
    if 30 <= latitude < 45:
        return "N 30° to 45°"
    if 45 <= latitude <= 90:
        return "N 45° to 90°"
    raise ValueError(f"Latitude outside proposed strata: {latitude}")


STRATA = ["S −60° to −23.5°", "S −23.5° to 0°", "N 0° to 15°",
          "N 15° to 30°", "N 30° to 45°", "N 45° to 90°"]


def number_clusters(labels, latitude):
    order = sorted(np.unique(labels), key=lambda c: np.abs(latitude[labels == c]).mean())
    mapping = {label: i + 1 for i, label in enumerate(order)}
    return np.array([mapping[label] for label in labels], dtype=int)


def run_analysis(output_dir=None):
    out = Path(output_dir) if output_dir is not None else OUT
    if not out.is_absolute():
        out = ROOT / out
    metadata = pd.read_csv(ROOT / "data/analysis_inputs/january_december/features.csv",
                           usecols=KEYS + ["latitude", "band"])
    standardized = pd.read_csv(ROOT / "results/tables/clustering_28_features/standardized_features.csv")
    primary = pd.read_csv(ROOT / "results/tables/clustering_28_features/fixed_k_assignments.csv",
                          usecols=KEYS + [f"kmeans_k{k}" for k in K_VALUES])
    frame = metadata.merge(standardized, on=KEYS, validate="one_to_one", sort=False).merge(
        primary, on=KEYS, validate="one_to_one", sort=False)
    frame["latitude_stratum"] = frame.latitude.map(latitude_stratum)
    counts = frame.latitude_stratum.value_counts().reindex(STRATA)
    feature_cols = [c for c in standardized.columns if c not in KEYS]
    x = frame[feature_cols].to_numpy(float)
    latitude = frame.latitude.to_numpy(float)
    out.mkdir(parents=True, exist_ok=True)
    stratum_index = {s: np.flatnonzero(frame.latitude_stratum.to_numpy() == s) for s in STRATA}
    pd.DataFrame([{"latitude_stratum": s, "n_locations": int(counts[s]),
                   "sample_size_per_replicate": N_PER_STRATUM,
                   "expected_sampling_probability": N_PER_STRATUM / int(counts[s]),
                   "expected_sampled_per_500": N_REPLICATES * N_PER_STRATUM / int(counts[s])}
                  for s in STRATA]).to_csv(out / "stratum_counts_and_sampling_probabilities.csv", index=False)

    rng = np.random.default_rng(SEED)
    assignment_rows, replicate_rows = [], []
    for replicate in range(1, N_REPLICATES + 1):
        sampled = np.sort(np.concatenate([rng.choice(stratum_index[s], N_PER_STRATUM, replace=False)
                                          for s in STRATA]))
        sub = frame.iloc[sampled].reset_index(drop=True)
        for k in K_VALUES:
            labels = number_clusters(KMeans(n_clusters=k, random_state=SEED, n_init=50)
                                     .fit_predict(x[sampled]), latitude[sampled])
            primary_labels = sub[f"kmeans_k{k}"].to_numpy(int)
            ari = adjusted_rand_score(primary_labels, labels)
            replicate_rows.append({"replicate": replicate, "k": k, "n": len(sampled),
                                   "ARI_vs_primary_sampled": ari})
            for local, global_idx in enumerate(sampled):
                assignment_rows.append({"replicate": replicate, "k": k,
                                        "country": frame.country.iloc[global_idx],
                                        "location": frame.location.iloc[global_idx],
                                        "latitude": latitude[global_idx],
                                        "latitude_stratum": frame.latitude_stratum.iloc[global_idx],
                                        "broad_region": frame.band.iloc[global_idx],
                                        "primary_cluster": int(primary_labels[local]),
                                        "sampled_cluster": int(labels[local])})

    assignments = pd.DataFrame(assignment_rows)
    replicates = pd.DataFrame(replicate_rows)
    assignments.to_csv(out / "downsampling_assignments.csv", index=False)
    replicates.to_csv(out / "downsampling_replicate_summary.csv", index=False)
    ari_summary = replicates.groupby("k").ARI_vs_primary_sampled.agg(
        n="count", mean="mean", sd="std", median="median",
        q025=lambda v: v.quantile(.025), q05=lambda v: v.quantile(.05),
        q95=lambda v: v.quantile(.95), q975=lambda v: v.quantile(.975)).reset_index()
    ari_summary.to_csv(out / "downsampling_ari_distribution.csv", index=False)

    draw_map(assignments, standardized, out)
    return ari_summary


def draw_map(assignments, standardized, out):
    import cartopy.crs as ccrs
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    areas = gpd.read_file(ROOT / "data/reference/location_boundaries.gpkg")
    world = gpd.read_file(ROOT / "data/reference/world_boundaries.gpkg")
    geo = ccrs.PlateCarree()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "hatch.linewidth": 1.35})
    features = standardized.sort_values(KEYS)
    with threadpool_limits(limits=1):
        xy = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                  random_state=17).fit_transform(features.drop(columns=KEYS).to_numpy())
    embedding = features[KEYS].assign(x=xy[:, 0], y=xy[:, 1])
    fig = plt.figure(figsize=(15, 7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2, 1])
    summaries = []
    for j, k in enumerate(K_VALUES):
        ax = fig.add_subplot(grid[0, j], projection=ccrs.Robinson())
        sub = assignments.query("k == @k")
        colors = {1:"#ffd92f", 2:"#e78ac3"} if k == 2 else {1:"#ffd92f", 2:"#66c2a5", 3:"#e78ac3"}
        counts = sub.groupby(["country","location","primary_cluster","sampled_cluster"]).size().unstack(fill_value=0)
        styles = []
        for (country, location, primary), row in counts.iterrows():
            if (row == row.max()).sum() != 1:
                raise ValueError(f"Tied modal assignment for {location}")
            final = int(row.idxmax())
            summaries.append((k, country, location, primary, final, row.max(), row.sum()))
            styles.append((country, location, primary, final if final != primary else 0))
        shapes = areas.merge(pd.DataFrame(styles,columns=["country","location","primary","alternative"]),on=["country","location"],validate="one_to_one")
        ax.set_extent([-180,180,-58,84],crs=geo)
        ax.spines["geo"].set_visible(False)
        ax.add_geometries(world.geometry,geo,facecolor="white",edgecolor="#bbbbbb",linewidth=.3)
        for lat in [-23.5,0,23.5]:
            ax.plot(np.linspace(-180,180,200),np.full(200,lat),transform=geo,color="#888",lw=.5,ls="-" if lat == 0 else "--",zorder=5)
        for (primary, alternative), group in shapes.groupby(["primary","alternative"]):
            ax.add_geometries(group.geometry,geo,facecolor=colors[primary],edgecolor=colors.get(alternative,"white"),
                              hatch="////" if alternative else None,linewidth=0,zorder=3)
        ax.add_geometries(shapes.geometry,geo,facecolor="none",edgecolor="white",linewidth=.25,zorder=4)
        ax.set_title(f"{'A' if k==2 else 'B'}   k = {k}",loc="left",fontweight="bold")
        scatter = fig.add_subplot(grid[1, j])
        scatter.set_box_aspect(5 / 8)
        points = embedding.merge(shapes[KEYS + ["primary", "alternative"]], on=KEYS, validate="one_to_one")
        for cluster, color in colors.items():
            chosen = points[points.primary.eq(cluster)]
            scatter.scatter(chosen.x, chosen.y, s=19, color=color, edgecolor="#555555", linewidth=.3)
        scatter.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
        scatter.spines[["top", "right"]].set_visible(False)
        scatter.legend(handles=[Patch(facecolor=c, label=f"Cluster {i} (n={sum(points.primary == i)})")
                                for i, c in colors.items()], loc="upper center",
                       bbox_to_anchor=(.5, 1.15), ncol=k, frameon=False, fontsize=8)
    figure_dir = ROOT / "results/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "Figure_S13.png", dpi=300, facecolor="white")
    plt.close(fig)

    pd.DataFrame(summaries, columns=["k","country","location","primary_cluster","final_modal_cluster","times_in_modal_cluster","times_sampled"]).to_csv(out / "final_modal_assignments.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run latitude-balanced downsampling and generate Figure S13.\n\nRun from the repository root with:\n    python3 -B codes/downsampling.py --output-dir results/path\n\nThis analysis samples 14 locations from each of six latitude strata, 500 times.\n')
    parser.add_argument("--output-dir", help="Output directory. Defaults to the fixed S3 results folder.")
    run_analysis(parser.parse_args().output_dir)
