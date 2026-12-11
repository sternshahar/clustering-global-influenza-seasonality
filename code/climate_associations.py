from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logsumexp


from calculate_features import FEATURES, KEYS


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables/climate_associations"


def correlation_table(frame):
    rows = []
    for f in FEATURES:
        rho, p = stats.spearmanr(frame.latitude.abs(), frame[f])
        z, se = np.arctanh(rho), 1 / np.sqrt(len(frame)-3)
        rows.append(dict(feature=f, n=len(frame), rho=rho, p=p,
                         ci_low=np.tanh(z-1.96*se), ci_high=np.tanh(z+1.96*se)))
    table = pd.DataFrame(rows)
    table['p_fdr'] = stats.false_discovery_control(table.p.to_numpy())
    return table.sort_values('rho')


def climate_tests(frame):
    rows, counts = [], []
    rng = np.random.default_rng(17)
    for variable in ('band', 'koppen_major'):
        tab = pd.crosstab(frame[variable], frame.cluster)
        chi, p, dof, expected = stats.chi2_contingency(tab, correction=False)
        sims = stats.random_table.rvs(tab.sum(axis=1).to_numpy(), tab.sum(axis=0).to_numpy(),
                                     size=20000, random_state=rng)
        sim_chi = ((sims-expected)**2/expected).sum(axis=(1, 2))
        rows.append(dict(variable=variable, chi_square=chi, df=dof, asymptotic_p=p,
                         monte_carlo_p=(1+sum(sim_chi>=chi))/(len(sims)+1), replicates=len(sims),
                         cramers_v=np.sqrt(chi/(tab.to_numpy().sum()*min(np.array(tab.shape)-1)))))
        for group in tab.index:
            for cluster in tab.columns:
                counts.append(dict(variable=variable, group=group, cluster=cluster,
                                   n=int(tab.loc[group, cluster]),
                                   percent_within_cluster=100*tab.loc[group, cluster]/tab[cluster].sum()))
    return pd.DataFrame(rows), pd.DataFrame(counts)


def firth_mnlogit(y, x, maxiter=3000, start=None):
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    categories = np.unique(y)
    j = len(categories) - 1
    yy = np.column_stack([y == c for c in categories[1:]]).astype(float)
    def objective(theta):
        b = theta.reshape(j, p).T
        eta = np.column_stack([np.zeros(n), x @ b])
        lse = logsumexp(eta, axis=1)
        probs = np.exp(eta - lse[:, None])
        ll = float(np.sum(eta[:, 1:] * yy) - np.sum(lse))
        info = np.zeros((p * j, p * j))
        for a in range(j):
            for q in range(j):
                w = probs[:, a + 1] * ((1.0 if a == q else 0.0) - probs[:, q + 1])
                block = x.T @ (x * w[:, None])
                info[a * p:(a + 1) * p, q * p:(q + 1) * p] = block
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0 or not np.isfinite(logdet):
            return 1e100
        return -(ll + 0.5 * logdet)

    initial = np.zeros(p * j) if start is None else np.asarray(start).T.reshape(-1)
    fit = minimize(objective, initial, method="BFGS", jac="3-point",
                   options={"maxiter": maxiter, "gtol": 1e-6})
    theta = fit.x
    b = theta.reshape(j, p).T
    eta = np.column_stack([np.zeros(n), x @ b])
    probs = np.exp(eta - logsumexp(eta, axis=1)[:, None])
    sign, logdet = np.linalg.slogdet(fisher_info(x, probs))
    ll = float(np.sum(np.log(np.clip(probs[np.arange(n), y], 1e-300, 1))))
    grad_ok = np.isfinite(getattr(fit, "jac", np.array([np.nan]))).all() and np.linalg.norm(fit.jac) < 1e-4
    return {"params": b, "probabilities": probs, "loglik": ll,
            "penalized_loglik": ll + 0.5 * logdet,
            "converged": bool((fit.success or grad_ok) and np.isfinite(fit.fun)),
            "message": str(fit.message), "iterations": int(fit.nit),
            "max_abs_coefficient": float(np.abs(b).max()), "optimizer": fit}

def fisher_info(x, probs):
    n, p = x.shape
    j = probs.shape[1] - 1
    info = np.zeros((p * j, p * j))
    for a in range(j):
        for q in range(j):
            w = probs[:, a + 1] * ((1.0 if a == q else 0.0) - probs[:, q + 1])
            info[a * p:(a + 1) * p, q * p:(q + 1) * p] = x.T @ (x * w[:, None])
    return info


def regressions(frame):
    y = frame.cluster.to_numpy(int)-1
    latitude = (frame.latitude-frame.latitude.mean())/10
    models, coefficients = [], []
    for model in ('latitude', 'latitude_and_climate', 'koppen_only'):
        terms = ['Intercept']
        columns = [np.ones(len(frame))]
        if model != 'koppen_only':
            terms.append('Latitude per 10 degrees')
            columns.append(latitude)
        if model != 'latitude':
            for climate in ('Tropical', 'Dry', 'Continental'):
                columns.append(frame.koppen_major.eq(climate).to_numpy(float))
                terms.append(climate+' vs Temperate')
        x = np.column_stack(columns)
        fit = firth_mnlogit(y, x)
        if not fit['converged']:
            raise RuntimeError('Firth fit did not converge: '+fit['message'])
        covariance = np.linalg.inv(fisher_info(x, fit['probabilities']))
        se = np.sqrt(np.diag(covariance)).reshape(2, len(terms)).T
        k = 2*len(terms)
        models.append(dict(model=model, estimator='Firth-type bias reduction', n=len(frame), parameters=k,
                           ordinary_loglik_at_penalized_fit=fit['loglik'],
                           AIC_evaluated_at_penalized_fit=-2*fit['loglik']+2*k,
                           latitude_center_degrees=frame.latitude.mean(), converged=fit['converged']))
        for i, term in enumerate(terms):
            for j in range(2):
                beta = fit['params'][i,j]
                coefficients.append(dict(model=model, term=term, contrast=f'Cluster {j+2} vs Cluster 1',
                                         estimate=beta, se=se[i,j], ci_low=beta-1.959964*se[i,j], ci_high=beta+1.959964*se[i,j]))
    models = pd.DataFrame(models)
    coefficients = pd.DataFrame(coefficients)
    results = pd.concat(
        [models.assign(row_type="model"), coefficients.assign(row_type="coefficient")],
        ignore_index=True,
    )
    results[["n", "parameters"]] = results[["n", "parameters"]].astype("Int64")
    columns = ["row_type", *[name for name in results if name != "row_type"]]
    TABLES.mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLES / "regression_results.csv", columns=columns, index=False)
    return models


def main():
    TABLES.mkdir(parents=True, exist_ok=True) 
    data = ROOT / "data/analysis_inputs/january_december"
    cluster_tables = TABLES.parent / "clustering_28_features"
    frame = pd.read_csv(data / "features.csv")
    assignments = pd.read_csv(cluster_tables / "fixed_k_assignments.csv", usecols=KEYS + ["kmeans_k3"])
    frame = frame.merge(assignments, on=KEYS, how="left", validate="one_to_one", sort=False).rename(columns={"kmeans_k3": "cluster"})
    frame[KEYS + ["latitude", "band", "koppen_major", "cluster"]].to_csv(TABLES / "locations_and_clusters.csv", index=False)

    correlation_table(frame).to_csv(TABLES / "feature_latitude_correlations.csv", index=False)
    regressions(frame)


if __name__ == "__main__":
    main()
