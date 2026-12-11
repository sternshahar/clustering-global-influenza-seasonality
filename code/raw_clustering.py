from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from calculate_features import FEATURES
from main_clustering import canonical, standardize_features

KEYS = ["country", "location"]
MIN_SHARED_WEEKS = 49


def annual_curve_distances(annual):
    values = annual.to_numpy(float)
    observed = np.isfinite(values).astype(float)
    filled = np.nan_to_num(values)
    n_common = observed @ observed.T
    if np.any(n_common < MIN_SHARED_WEEKS):
        raise ValueError("Fewer than 49 shared weeks between eligible annual curves")
    squared = filled * filled
    sums = squared @ observed.T + observed @ squared.T - 2 * filled @ filled.T
    distance = np.sqrt(np.maximum(sums, 0) / n_common)
    np.fill_diagonal(distance, 0)
    return distance


def location_distances(annual_distance, annual_index):
    location_index = annual_index.droplevel("year")
    locations = location_index.unique()
    positions = locations.get_indexer(location_index)
    incidence = np.zeros((len(locations), len(annual_index)), dtype=float)
    incidence[positions, np.arange(len(annual_index))] = 1
    n_years = incidence.sum(axis=1)
    cross = (incidence @ annual_distance @ incidence.T) / n_years[:, None] / n_years[None, :]
    within = np.diag(cross)
    corrected = 2 * cross - within[:, None] - within[None, :]
    corrected = (corrected + corrected.T) / 2
    np.fill_diagonal(corrected, 0)
    if np.any(corrected < -1e-10):
        raise ValueError("Dispersion correction produced a negative dissimilarity")
    return locations, np.maximum(corrected, 0)


def cluster_sizes(labels, k):
    return " / ".join(str(int(np.sum(labels == cluster))) for cluster in range(1, k + 1))


def run_analysis(root, output_dir=None):
    root = Path(root).resolve()
    out = Path(output_dir) if output_dir is not None else root / "results" / "tables" / "raw_clustering"
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)

    prepared = root / "data/analysis_inputs/january_december"
    weekly = pd.read_csv(prepared / "standardized_weekly.csv",
                         usecols=KEYS + ["year", "week", "logv"])
    features = pd.read_csv(prepared / "features.csv")

    annual = weekly.pivot(index=KEYS + ["year"], columns="week", values="logv")
    annual = annual.reindex(columns=range(1, 54)).sort_index()
    curve_distance = annual_curve_distances(annual)
    locations, curve_location_distance = location_distances(curve_distance, annual.index)

    standardized, _ = standardize_features(features, FEATURES)
    feature_frame = pd.DataFrame(standardized, index=pd.MultiIndex.from_frame(features[KEYS]))
    feature_values = feature_frame.loc[locations].to_numpy(float)
    feature_distance = {metric: squareform(pdist(feature_values, metric=metric))
                        for metric in ("euclidean", "cosine")}
    metadata = pd.read_csv(root / "data/location_metadata.csv").set_index(KEYS)
    latitude = metadata.loc[locations, "latitude"].to_numpy()

    methods = [
        *[("28 standardized features", linkage, k, metric, feature_values, feature_distance[metric])
          for linkage, metric in (("Ward linkage", "euclidean"), ("Average linkage", "cosine"))
          for k in (2, 3)],
        *[("Raw log weekly time series", linkage, k, "precomputed", None, curve_location_distance)
          for linkage in ("Average linkage", "Complete linkage") for k in (2, 3)],
    ]
    result_rows = []
    assignment_table = locations.to_frame(index=False)
    for representation, linkage, k, metric, values, distance in methods:
        precomputed = metric == "precomputed"
        model = AgglomerativeClustering(
            n_clusters=k, linkage=linkage.split()[0].lower(),
            metric=metric,
        )
        labels = model.fit_predict(distance if precomputed else values) + 1
        if not precomputed:
            labels = canonical(labels, latitude) + 1
        name = f"{representation}: {linkage}: k={k}"
        assignment_table[name] = labels
        silhouette = silhouette_score(distance, labels, metric="precomputed")
        row = {
            "data_representation": representation,
            "linkage": linkage,
            "distance_metric": "Shared-week RMS with dispersion correction" if precomputed else metric,
            "k": k,
            "n": len(labels),
            "cluster_sizes": cluster_sizes(labels, k),
            "silhouette": silhouette,
            "calinski_harabasz": "NA",
            "davies_bouldin": "NA",
        }
        if not precomputed:
            row["calinski_harabasz"] = calinski_harabasz_score(values, labels)
            row["davies_bouldin"] = davies_bouldin_score(values, labels)
        result_rows.append(row)

    table = pd.DataFrame(result_rows)
    table.to_csv(out / "supplementary_table.csv", index=False)
    assignment_table.to_csv(out / "assignments.csv", index=False)
    return table, assignment_table, out


def main():
    root = Path(__file__).resolve().parents[1]
    run_analysis(root)


if __name__ == "__main__":
    main()
