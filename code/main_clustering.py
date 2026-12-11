from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score, calinski_harabasz_score, davies_bouldin_score
import hdbscan

KEYS = ["country", "location"]
SEED = 17
N_INIT = 50
MIN_CLUSTER_SIZES = (5, 10, 15)
MIN_SAMPLES = 3
METHODS = ("kmeans", "ward", "average")


def standardize_features(frame, feature_names):
    values = frame[feature_names].to_numpy(float)
    scaler = StandardScaler()
    x = scaler.fit_transform(values)
    scaling = pd.DataFrame({"feature": feature_names, "mean": scaler.mean_, "sd": scaler.scale_})
    return x, scaling


def number_clusters(labels, latitude):
    latitude = np.asarray(latitude)
    order = sorted(set(labels) - {-1}, key=lambda label: np.abs(latitude[labels == label]).mean())
    numbers = {label: position + 1 for position, label in enumerate(order)}
    return np.array([numbers.get(label, -1) for label in labels])


def cluster_sizes(labels):
    return "; ".join(f"{label}:{np.sum(labels == label)}" for label in sorted(set(labels) - {-1}))


def validation_scores(x, labels):
    assigned = labels != -1
    values, groups = x[assigned], labels[assigned]
    if not 1 < len(set(groups)) < len(groups):
        return {"silhouette": np.nan, "CHI": np.nan, "DBI": np.nan}
    return {"silhouette": silhouette_score(values, groups, metric="euclidean"),
            "CHI": calinski_harabasz_score(values, groups),
            "DBI": davies_bouldin_score(values, groups)}


def fit_fixed_k(x, frame, method, k_values, analysis="primary"):
    assignments = frame[KEYS].reset_index(drop=True).copy()
    rows = []
    for k in k_values:
        if method == "kmeans":
            model = KMeans(n_clusters=k, random_state=SEED, n_init=N_INIT)
        else:
            model = AgglomerativeClustering(n_clusters=k, linkage=method, metric="euclidean")
        labels = number_clusters(model.fit_predict(x), frame["latitude"].to_numpy())
        assignments[f"{method}_k{k}"] = labels
        rows.append({"analysis": analysis, "method": method, "k": k, "n": len(frame),
                     "cluster_sizes": cluster_sizes(labels), **validation_scores(x, labels)})
    return assignments, pd.DataFrame(rows)


def fixed_k_agreement(assignments, k_values):
    rows = []
    for k in k_values:
        for first, second in (("kmeans", "ward"), ("kmeans", "average"), ("ward", "average")):
            ari = adjusted_rand_score(assignments[f"{first}_k{k}"], assignments[f"{second}_k{k}"])
            rows.append({"k": k, "method_1": first, "method_2": second,
                         "n": len(assignments), "ARI": ari})
    return pd.DataFrame(rows)


def fit_hdbscan(x, frame, kmeans_assignments, analysis="primary"):
    assignments = frame[KEYS].reset_index(drop=True).copy()
    rows = []
    for size in MIN_CLUSTER_SIZES:
        model = hdbscan.HDBSCAN(min_cluster_size=size, min_samples=MIN_SAMPLES, metric="euclidean")
        labels = number_clusters(model.fit_predict(x), frame["latitude"].to_numpy())
        assigned = labels != -1
        assignments[f"min_size_{size}"] = labels
        assignments[f"membership_strength_min_size_{size}"] = model.probabilities_
        row = {"analysis": analysis, "min_cluster_size": size, "min_samples": MIN_SAMPLES,
               "n_clusters": len(set(labels) - {-1}), "n_assigned": int(assigned.sum()),
               "n_noise": int((~assigned).sum()), "cluster_sizes": cluster_sizes(labels),
               **validation_scores(x, labels)}
        for k in (2, 3):
            row[f"ARI_assigned_only_vs_kmeans_k{k}"] = (
                adjusted_rand_score(kmeans_assignments.loc[assigned, f"kmeans_k{k}"], labels[assigned])
                if assigned.any() else np.nan)
        rows.append(row)
    return assignments, pd.DataFrame(rows)


def location_summary(frame, assignments):
    summaries = []
    for k in (2, 3):
        grouped = frame.reset_index(drop=True).assign(cluster=assignments[f"kmeans_k{k}"])
        summary = grouped.groupby("cluster").agg(
            n=("location", "size"), latitude_min=("latitude", "min"), latitude_max=("latitude", "max"))
        summaries.append(summary.reset_index().assign(k=k))
    return pd.concat(summaries, ignore_index=True)


def run_clustering(frame, feature_names, k_values=(2, 3, 4, 5, 6, 7), analysis="primary"):
    frame = frame.reset_index(drop=True)
    x, scaling = standardize_features(frame, feature_names)
    assignments = frame[KEYS].copy()
    validation = []
    for method in METHODS:
        labels, scores = fit_fixed_k(x, frame, method, k_values, analysis)
        assignments = assignments.merge(labels, on=KEYS, validate="one_to_one", sort=False)
        validation.append(scores)
    density_assignments, density_summary = fit_hdbscan(x, frame, assignments, analysis)
    standardized = pd.concat([frame[KEYS], pd.DataFrame(x, columns=feature_names)], axis=1)
    return {"validation": pd.concat(validation, ignore_index=True), "assignments": assignments,
            "feature_scaling": scaling, "standardized_features": standardized,
            "agreement": fixed_k_agreement(assignments, k_values),
            "hdbscan_assignments": density_assignments, "hdbscan_summary": density_summary,
            "location_summary": location_summary(frame, assignments)}


def save_results(results, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    analysis = results["validation"]["analysis"].iloc[0]
    filenames = {"validation": f"{analysis}_fixed_k_validation", "assignments": "fixed_k_assignments",
                 "feature_scaling": "feature_scaling",
                 "standardized_features": "standardized_features", "agreement": "fixed_k_agreement",
                 "hdbscan_assignments": "hdbscan_assignments", "hdbscan_summary": "hdbscan_validation",
                 "location_summary": "kmeans_location_summary"}
    for name, stem in filenames.items():
        results[name].to_csv(folder / f"{stem}.csv", index=False)


def prepare(frame, columns):
    required = columns + KEYS + ['latitude', 'longitude', 'koppen_class', 'koppen_major']
    clean = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=required).reset_index(drop=True)
    return clean, StandardScaler().fit_transform(clean[columns].to_numpy(float))


def canonical(labels, latitude):
    order = sorted(set(labels) - {-1}, key=lambda k: np.mean(np.abs(latitude[labels == k])))
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping.get(int(k), -1) for k in labels])


def indices(x, labels, metric="euclidean"):
    valid = labels >= 0
    x, labels = x[valid], labels[valid]
    if not 1 < len(set(labels)) < len(labels):
        return dict(silhouette=np.nan, CHI=np.nan, DBI=np.nan)
    return dict(silhouette=silhouette_score(x, labels, metric=metric),
                CHI=calinski_harabasz_score(x, labels), DBI=davies_bouldin_score(x, labels))


def cluster_analysis(frame, columns, label, output_dir, references=None, density_references=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    clean, x = prepare(frame, columns)
    rows, assignments = [], {}
    methods = ('kmeans', 'ward', 'average')
    if label == 'primary':
        methods += ('average_cosine',)
    for method in methods:
        metric = 'cosine' if method == 'average_cosine' else 'euclidean'
        linkage = 'average' if method == 'average_cosine' else method
        for k in (range(2, 8) if label == 'primary' and method != 'average_cosine' else (2, 3)):
            model = (KMeans(n_clusters=k, random_state=17, n_init=50) if method == 'kmeans'
                     else AgglomerativeClustering(n_clusters=k, linkage=linkage, metric=metric))
            labs = canonical(model.fit_predict(x), clean.latitude.to_numpy())
            assignments[method, k] = labs
            rows.append(dict(analysis=label, method=method, k=k, n=len(clean),
                             cluster_sizes='; '.join(f'{c+1}:{sum(labs==c)}' for c in sorted(set(labs))),
                             **indices(x, labs, metric)))
    pd.DataFrame(rows).to_csv(output_dir / f'{label}_comparison_validation.csv', index=False)
    if references is None:
        references = {}
        for k in (2, 3):
            reference = clean[KEYS].copy()
            for method, column in [('kmeans','kmeans'), ('ward','ward_euclidean'), ('average','average_euclidean')]:
                reference[column] = assignments[method, k]
            reference['average_cosine'] = assignments['average_cosine', k]
            references[k] = reference
    agreement = []
    for (method, k), labs in assignments.items():
        if k not in references:
            continue
        current = clean[KEYS].assign(cluster=labs)
        joined = current.merge(references[k][KEYS + ['kmeans']], on=KEYS, validate='one_to_one')
        reference_column = {'ward':'ward_euclidean', 'average':'average_euclidean'}.get(method, method)
        same = current.merge(references[k][KEYS+[reference_column]], on=KEYS, validate='one_to_one')
        agreement.append(dict(analysis=label, method=method, k=k, n_shared=len(joined),
                              ARI_vs_primary_kmeans=adjusted_rand_score(joined.kmeans, joined.cluster),
                              ARI_vs_primary_same_method=adjusted_rand_score(same[reference_column], same.cluster)))
    agreement_filename = ("primary_agreement_with_kmeans_by_k.csv" if label == "primary"
                          else f"{label}_agreement_with_primary.csv")
    pd.DataFrame(agreement).to_csv(output_dir / agreement_filename, index=False)
    density, density_labels = [], {}
    for size in (5, 10, 15):
        labs = hdbscan.HDBSCAN(min_cluster_size=size, min_samples=3, metric='euclidean').fit_predict(x)
        density_labels[size] = clean[KEYS].assign(cluster=labs)
        row = dict(analysis=label, min_cluster_size=size, min_samples=3,
                   n_clusters=len(set(labs)-{-1}), n_assigned=int(sum(labs>=0)),
                   n_noise=int(sum(labs<0)),
                   cluster_sizes='; '.join(f'{c+1}:{sum(labs==c)}' for c in sorted(set(labs)-{-1})),
                   **indices(x, labs))
        for k in (2, 3):
            row[f'ARI_all_vs_own_kmeans_k{k}'] = adjusted_rand_score(assignments['kmeans', k], labs)
            joined = clean[KEYS].assign(cluster=labs).merge(references[k][KEYS+['kmeans']], on=KEYS, validate='one_to_one')
            row[f'ARI_all_including_noise_vs_primary_k{k}'] = adjusted_rand_score(joined.kmeans, joined.cluster)
            joined = joined[joined.cluster >= 0]
            row[f'ARI_assigned_only_vs_primary_k{k}'] = (adjusted_rand_score(joined.kmeans, joined.cluster) if len(joined) else np.nan)
        if density_references is not None:
            shared = density_labels[size].merge(density_references[size], on=KEYS, suffixes=('_shifted','_primary'), validate='one_to_one')
            row['n_shared_with_primary_hdbscan'] = len(shared)
            row['ARI_all_vs_primary_hdbscan'] = adjusted_rand_score(shared.cluster_primary, shared.cluster_shifted)
            assigned = shared[(shared.cluster_primary >= 0) & (shared.cluster_shifted >= 0)]
            row['ARI_assigned_in_both_vs_primary_hdbscan'] = (adjusted_rand_score(assigned.cluster_primary, assigned.cluster_shifted) if len(assigned) else np.nan)
        density.append(row)
    pd.DataFrame(density).to_csv(output_dir / f'{label}_hdbscan.csv', index=False)
    return clean, assignments, density_labels, references


def write_primary_outputs(primary, tables):
    from calculate_features import FEATURES as CLUSTERING_FEATURES

    primary_dir = tables / 'clustering_28_features'
    labels = pd.read_csv(primary_dir / 'fixed_k_assignments.csv')
    x, scale = standardize_features(primary, CLUSTERING_FEATURES)
    pd.concat([primary[KEYS], pd.DataFrame(x, columns=CLUSTERING_FEATURES)], axis=1).to_csv(
        primary_dir / 'standardized_features.csv', index=False)
    scale.to_csv(primary_dir / 'feature_scaling.csv', index=False)
    location_summary(primary, labels).to_csv(primary_dir / 'kmeans_location_summary.csv', index=False)


def write_sensitivity_outputs(folder, primary_assignments):
    reference = primary_assignments[KEYS + [f"{method}_k{k}" for method in METHODS for k in (2, 3)]]
    reference.to_csv(folder / "primary_reference_assignments.csv", index=False)
    return reference


def write_shifted_outputs(folder, primary_results, sensitivity, overlap):
    reference = write_sensitivity_outputs(folder, primary_results["assignments"])
    primary_results["hdbscan_assignments"].to_csv(folder / "primary_reference_hdbscan_assignments.csv", index=False)
    overlap.to_csv(folder / "location_overlap.csv", index=False)
    shared = sensitivity["hdbscan_assignments"].merge(reference, on=KEYS, validate="one_to_one")
    rows = []
    for size in MIN_CLUSTER_SIZES:
        col = f'min_size_{size}'
        kept = shared.loc[shared[col].ne(-1)]
        for k in (2, 3):
            rows.append(dict(min_cluster_size=size, min_samples=MIN_SAMPLES,
                             reference=f'Primary 28-feature k-means k={k}', n_shared_including_noise=len(shared),
                             n_assigned_shared=len(kept),
                             ARI_noise_excluded=adjusted_rand_score(kept[col], kept[f'kmeans_k{k}'])))
    pd.DataFrame(rows).to_csv(folder / 'hdbscan_agreement_with_primary_kmeans.csv', index=False)


def without_timing(features):
    return [feature for feature in features
            if feature not in {"mct_cos", "mct_sin", "peak_cos", "peak_sin"} and not feature.startswith("spline_c")]


def export_supporting_outputs(root):
    inputs = root / "data/analysis_inputs"
    tables = root / "results/tables"
    feature_names = pd.read_csv(root / "data/reference/feature_definitions.csv").feature.tolist()
    sensitivity_features = without_timing(feature_names)
    primary = pd.read_csv(inputs / "january_december/features.csv")
    shifted = pd.read_csv(inputs / "july_june/features.csv")
    _, _, primary_density, references = cluster_analysis(primary, feature_names, "primary", tables / "clustering_28_features")
    cluster_analysis(primary, sensitivity_features, "no_timing_16_features", tables / "sensitivity_16_features", references)
    cluster_analysis(shifted, feature_names, "july_june", tables / "sensitivity_year_shift", references, primary_density)
    write_primary_outputs(primary, tables)


def main():
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import adjusted_rand_score, silhouette_score, calinski_harabasz_score, davies_bouldin_score
    import hdbscan

    ROOT = Path(__file__).resolve().parents[1] 
    DATA = ROOT / "data" / "analysis_inputs" / "january_december"
    TABLES = ROOT / "results" / "tables" / "clustering_28_features"  
    TABLES.mkdir(parents=True, exist_ok=True)
    KEYS = ["country", "location"]  
    frame = pd.read_csv(DATA / "features.csv")
    from calculate_features import FEATURES

    scaler = StandardScaler()
    X = scaler.fit_transform(frame[FEATURES].to_numpy(float))
    K_VALUES = range(2, 8) 
    SEED = 17 
    N_INIT = 50
    assignments = frame[KEYS].copy()
    validation_rows = []

    def number_clusters(labels):
        latitude = frame["latitude"].to_numpy()
        order = sorted(set(labels) - {-1}, key=lambda label: np.abs(latitude[labels == label]).mean()) 
        numbers = {label: position + 1 for position, label in enumerate(order)}
        return np.array([numbers.get(label, -1) for label in labels])

    def cluster_sizes(labels):
        return "; ".join(f"{label}:{np.sum(labels == label)}" for label in sorted(set(labels) - {-1}))

    def validation_scores(labels):
        assigned = labels != -1
        values, groups = X[assigned], labels[assigned]
        return {"silhouette": silhouette_score(values, groups, metric="euclidean"), 
                "CHI": calinski_harabasz_score(values, groups), 
                "DBI": davies_bouldin_score(values, groups)}

    for k in K_VALUES: 
        model = KMeans(n_clusters=k, random_state=SEED, n_init=N_INIT)
        labels = number_clusters(model.fit_predict(X))
        assignments[f"kmeans_k{k}"] = labels
        validation_rows.append({"analysis": "primary", "method": "kmeans", "k": k, "n": len(frame),  
                                "cluster_sizes": cluster_sizes(labels), **validation_scores(labels)})  
    for k in K_VALUES: 
        model = AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean") 
        labels = number_clusters(model.fit_predict(X))
        assignments[f"ward_k{k}"] = labels 
        validation_rows.append({"analysis": "primary", "method": "ward", "k": k, "n": len(frame),  
                                "cluster_sizes": cluster_sizes(labels), **validation_scores(labels)})

    for k in K_VALUES: 
        model = AgglomerativeClustering(n_clusters=k, linkage="average", metric="euclidean")  
        labels = number_clusters(model.fit_predict(X))  
        assignments[f"average_k{k}"] = labels  
        validation_rows.append({"analysis": "primary", "method": "average", "k": k, "n": len(frame),
                                "cluster_sizes": cluster_sizes(labels), **validation_scores(labels)})

    assignments.to_csv(TABLES / "fixed_k_assignments.csv", index=False)
    validation = pd.DataFrame(validation_rows)
    validation.to_csv(TABLES / "primary_fixed_k_validation.csv", index=False)  
    agreement_rows = []
    for k in K_VALUES:  
        for first, second in (("kmeans", "ward"), ("kmeans", "average"), ("ward", "average")):
            ari = adjusted_rand_score(assignments[f"{first}_k{k}"], assignments[f"{second}_k{k}"])  
            agreement_rows.append({"k": k, "method_1": first, "method_2": second, "n": len(frame), "ARI": ari})  
    agreement = pd.DataFrame(agreement_rows) 
    agreement.to_csv(TABLES / "fixed_k_agreement.csv", index=False)

    hdbscan_assignments = frame[KEYS].copy() 
    hdbscan_rows = []  
    for size in (5, 10, 15): 
        model = hdbscan.HDBSCAN(min_cluster_size=size, min_samples=3, metric="euclidean") 
        labels = number_clusters(model.fit_predict(X)) 
        assigned = labels != -1
        hdbscan_assignments[f"min_size_{size}"] = labels   
        row = {"analysis": "primary", "min_cluster_size": size, "min_samples": 3,  
               "n_clusters": len(set(labels) - {-1}), 
               "n_assigned": int(assigned.sum()), "n_noise": int((~assigned).sum()),  
               "cluster_sizes": cluster_sizes(labels), **validation_scores(labels)}  
        for k in (2, 3):
            row[f"ARI_assigned_only_vs_kmeans_k{k}"] = adjusted_rand_score(assignments.loc[assigned, f"kmeans_k{k}"], labels[assigned]) if assigned.any() else np.nan
        hdbscan_rows.append(row)  
    hdbscan_summary = pd.DataFrame(hdbscan_rows)  
    hdbscan_summary.to_csv(TABLES / "hdbscan_validation.csv", index=False)

if __name__ == "__main__":
    main()
