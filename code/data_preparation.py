from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calculate_features import calculate_features

KEYS = ["country", "location"]
MIN_REPORTED = 42
MAX_GAP = 4
MAX_ZERO = 34
MIN_CASES = 100
MIN_PREPANDEMIC_YEARS = 3
EXCLUDED_SEASON_YEARS = {
    "january_december": {2009, 2010, 2020, 2021, 2022},
    "july_june": {2008, 2009, 2010, 2019, 2020, 2021, 2022},
}


def iso_weeks(year: int):
    try:
        date.fromisocalendar(int(year), 53, 1)
        return 53
    except ValueError:
        return 52


def add_year_definition(weekly: pd.DataFrame, year_definition: str):
    if year_definition not in {"january_december", "july_june"}:
        raise ValueError("year_definition must be 'january_december' or 'july_june'")
    out = weekly.copy()
    out["year"] = pd.to_numeric(out["year"], errors="raise").astype(int)
    out["week"] = pd.to_numeric(out["week"], errors="raise").astype(int)
    out["iso_year"] = out["year"]
    out["iso_week"] = out["week"]
    if year_definition == "january_december":
        out["season_year"] = out["iso_year"]
        out["season_week"] = out["iso_week"]
    else:
        out["season_year"] = np.where(out["iso_week"] >= 26, out["iso_year"], out["iso_year"] - 1)
        out["season_week"] = ((out["iso_week"] - 26) % 52) + 1
    return out


def reported_flags(weekly: pd.DataFrame):
    tests = pd.to_numeric(weekly["total_tests"], errors="coerce")
    flag = pd.to_numeric(
        weekly.get("missing_tests_with_flu_counts_eligible", pd.Series(False, index=weekly.index)),
        errors="coerce",
    ).fillna(0).astype(bool)
    return tests.gt(0) | flag


def season_dates(season_year: int, year_definition: str):
    if year_definition == "january_december":
        start = pd.Timestamp(date.fromisocalendar(season_year, 1, 1))
        end = pd.Timestamp(date.fromisocalendar(season_year, iso_weeks(season_year), 1))
    else:
        start = pd.Timestamp(date.fromisocalendar(season_year, 26, 1))
        end = pd.Timestamp(date.fromisocalendar(season_year + 1, 25, 1))
    return pd.date_range(start, end, freq="W-MON")


def continuous_iso_dates(years):
    observed_years = sorted({int(year) for year in years})
    years = list(range(observed_years[0], observed_years[-1] + 1))
    start = pd.Timestamp(date.fromisocalendar(years[0], 1, 1))
    end = pd.Timestamp(date.fromisocalendar(years[-1], iso_weeks(years[-1]), 1))
    return pd.date_range(start, end, freq="W-MON")


def analysis_year_for_dates(dates, year_definition: str):
    iso = pd.DatetimeIndex(dates).isocalendar()
    years = iso["year"].to_numpy(int)
    weeks = iso["week"].to_numpy(int)
    if year_definition == "january_december":
        return years
    return np.where(weeks >= 26, years, years - 1).astype(int)


def continuous_analysis_dates(group: pd.DataFrame, year_definition: str):
    if year_definition == "january_december":
        return continuous_iso_dates(group["iso_year"].unique())
    first = int(group["season_year"].min())
    last = int(group["season_year"].max())
    start = season_dates(first, year_definition)[0]
    end = season_dates(last, year_definition)[-1]
    return pd.date_range(start, end, freq="W-MON")


def assess_eligibility(weekly: pd.DataFrame, metadata: pd.DataFrame,
                       year_definition: str = "january_december"):
    raw = add_year_definition(weekly, year_definition)
    raw["date"] = pd.to_datetime(raw["date"])
    raw["reported"] = reported_flags(raw)
    raw["cases"] = pd.to_numeric(raw["total_flu_pos"], errors="coerce")
    raw = raw.sort_values(KEYS + ["date"]).drop_duplicates(KEYS + ["date"], keep="last")
    by_location = {key: group for key, group in raw.groupby(KEYS, sort=True)}
    rows = []
    for key, group in by_location.items():
        group_by_date = group.set_index("date")
        loc_years = sorted(group["season_year"].unique().astype(int))
        cross_year_longest = {}
        calendar = continuous_analysis_dates(group, year_definition)
        if year_definition == "january_december":
            calendar = calendar[(calendar >= group.date.min()) & (calendar <= group.date.max())]
        flags = group_by_date["reported"].reindex(calendar, fill_value=False).to_numpy(bool)
        i = 0
        while i < len(calendar):
            if flags[i]:
                i += 1
                continue
            first = i
            while i < len(calendar) and not flags[i]:
                i += 1
            length = i - first
            touched = np.unique(analysis_year_for_dates(calendar[first:i], year_definition))
            for touched_year in touched:
                cross_year_longest[int(touched_year)] = max(cross_year_longest.get(int(touched_year), 0), length)
        for season_year in loc_years:
            if season_year in EXCLUDED_SEASON_YEARS[year_definition]:
                continue
            dates = season_dates(season_year, year_definition)
            flags = group_by_date["reported"].reindex(dates, fill_value=False).to_numpy(bool)
            longest = run = 0
            for flag in flags:
                run = 0 if flag else run + 1
                longest = max(longest, run)
            longest = max(longest, cross_year_longest.get(season_year, 0))
            part = group[group["season_year"].eq(season_year) & group["reported"]]
            reported_weeks = part["date"].nunique()
            zero_weeks = int(part["cases"].fillna(0).eq(0).sum())
            cases = float(part["cases"].fillna(0).sum())
            excluded = season_year in EXCLUDED_SEASON_YEARS[year_definition]
            passed = (reported_weeks >= MIN_REPORTED and longest <= MAX_GAP
                      and zero_weeks <= MAX_ZERO and cases >= MIN_CASES and not excluded)
            rows.append({"country": key[0], "location": key[1], "year_definition": year_definition,
                         "season_year": season_year, "expected_weeks": len(dates),
                         "reported_weeks": reported_weeks, "longest_gap_weeks": longest,
                         "zero_case_weeks": zero_weeks, "total_cases": cases,
                         "pandemic_excluded": excluded, "eligible": passed})
    yearly = pd.DataFrame(rows)

    climate_cols = [c for c in ("kg_class", "kg_major", "koppen_class", "koppen_major") if c in metadata]
    if climate_cols:
        has_climate = metadata.set_index(KEYS)[climate_cols].notna().all(axis=1)
    else:
        has_climate = pd.Series(True, index=pd.MultiIndex.from_frame(metadata[KEYS]))
    metadata_keys = set(map(tuple, metadata[KEYS].drop_duplicates().to_numpy()))
    reports = []
    pre_2020_cutoff = 2020 if year_definition == "january_december" else 2019
    for key, group in yearly.groupby(KEYS, sort=True):
        pre = group.loc[group["eligible"] & group["season_year"].lt(pre_2020_cutoff), "season_year"].nunique()
        loc_climate = bool(has_climate.get(key, False)) if key in metadata_keys else False
        keep = pre >= MIN_PREPANDEMIC_YEARS and loc_climate
        reason = []
        if pre < MIN_PREPANDEMIC_YEARS:
            reason.append(f"only {pre} eligible pre-2020 years; requires {MIN_PREPANDEMIC_YEARS}")
        if not loc_climate:
            reason.append("missing climate metadata")
        admitted = sorted(group.loc[group["eligible"], "season_year"].astype(int).tolist()) if keep else []
        reports.append({"country": key[0], "location": key[1], "year_definition": year_definition,
                        "n_eligible_pre2020_years": int(pre), "n_eligible_years": len(admitted),
                        "eligible_years": json.dumps(admitted), "valid_years_json": json.dumps(admitted),
                        "has_climate_metadata": loc_climate, "keep": keep,
                        "exclusion_reason": "; ".join(reason)})
    return yearly, pd.DataFrame(reports)


def prepare_weekly(weekly: pd.DataFrame, eligibility: pd.DataFrame,
                   year_definition: str = "january_december"):
    raw = add_year_definition(weekly, year_definition)
    raw["date"] = pd.to_datetime(raw["date"])
    raw["reported"] = reported_flags(raw)
    raw["cases"] = pd.to_numeric(raw["total_flu_pos"], errors="coerce")
    raw["total_tests"] = pd.to_numeric(raw["total_tests"], errors="coerce")
    raw = raw.sort_values(KEYS + ["date"]).drop_duplicates(KEYS + ["date"], keep="last")
    kept = eligibility[eligibility["keep"]]
    selected = {(r.country, r.location): set(json.loads(r.eligible_years))
                for r in kept.itertuples(index=False)}
    mask = [int(r.season_year) in selected.get((r.country, r.location), set())
            for r in raw.itertuples(index=False)]
    selected_rows = raw.loc[mask].copy()
    eligible_source = selected_rows.copy()
    eligible_source["imputed"] = False
    eligible_source["is_missing"] = ~eligible_source["reported"].astype(bool)

    audit = []
    output_rows = [r.to_dict() for _, r in selected_rows.iterrows()]
    positions = {(r["country"], r["location"], r["date"]): i for i, r in enumerate(output_rows)}
    raw_by_key = {key: group.set_index("date") for key, group in raw.groupby(KEYS, sort=True)}
    for key, full in raw_by_key.items():
        if key not in selected:
            continue
        full_flags = full["reported"]
        candidate_dates = continuous_analysis_dates(full.reset_index(), year_definition)
        date_groups = [(None, candidate_dates)]
        for season_year, dates in date_groups:
            flags = full_flags.reindex(dates, fill_value=False).to_numpy(bool)
            i = 0
            while i < len(dates):
                if flags[i]:
                    i += 1
                    continue
                first = i
                while i < len(dates) and not flags[i]:
                    i += 1
                last = i - 1
                gap_dates = dates[first:i]
                left_date = dates[first - 1] if first > 0 and flags[first - 1] else pd.NaT
                right_date = dates[i] if i < len(dates) and flags[i] else pd.NaT
                iso_season_year = analysis_year_for_dates(gap_dates, year_definition)
                in_selected = np.array([int(y) in selected[key] for y in iso_season_year])
                if not in_selected.any():
                    continue
                gap_season_year = int(season_year) if season_year is not None else int(iso_season_year[in_selected][0])
                action = "interpolate" if len(gap_dates) <= MAX_GAP and pd.notna(left_date) and pd.notna(right_date) else "not_interpolated"
                audit.append({"country": key[0], "location": key[1], "year_definition": year_definition,
                              "season_year": gap_season_year, "gap_start_date": gap_dates[0],
                              "gap_end_date": gap_dates[-1], "n_weeks": int(in_selected.sum()),
                              "gap_length_weeks": len(gap_dates),
                              "left_date": left_date, "right_date": right_date, "action": action})
                if action != "interpolate":
                    continue
                left = full.loc[left_date]
                right = full.loc[right_date]
                for offset, missing_date in enumerate(gap_dates, start=1):
                    iso_year, iso_week = map(int, (missing_date.isocalendar().year, missing_date.isocalendar().week))
                    current_season = int(analysis_year_for_dates([missing_date], year_definition)[0])
                    if current_season not in selected[key]:
                        continue
                    source = full.loc[missing_date] if missing_date in full.index else None
                    if source is None:
                        row = {column: pd.NA for column in raw.columns}
                        row.update({"country": key[0], "location": key[1], "date": missing_date})
                        iso = missing_date.isocalendar()
                        row["year"], row["week"] = int(iso.year), int(iso.week)
                        row["iso_year"], row["iso_week"] = int(iso.year), int(iso.week)
                        row["season_year"] = current_season
                        row["season_week"] = int(((int(iso.week) - 1) % 52) + 1) if year_definition == "january_december" else int(((int(iso.week) - 26) % 52) + 1)
                        for column in ("surv_type", "source_stream", "cadence_rule", "after_covid"):
                            if column in raw:
                                row[column] = left.get(column, right.get(column, ""))
                    else:
                        row = source.to_dict()
                        row["date"] = missing_date
                    for column in ("total_flu_pos", "total_tests"):
                        lv = pd.to_numeric(pd.Series([left.get(column)]), errors="coerce").iloc[0]
                        rv = pd.to_numeric(pd.Series([right.get(column)]), errors="coerce").iloc[0]
                        if column == "total_flu_pos":
                            lo, hi = np.log1p(lv), np.log1p(rv)
                            value = np.expm1(lo + (hi - lo) * offset / (len(gap_dates) + 1))
                        else:
                            value = lv + (rv - lv) * offset / (len(gap_dates) + 1)
                        row[column] = float(value)
                    row["cases"] = row.get("total_flu_pos")
                    row["reported"], row["imputed"] = True, True
                    row["is_missing"] = False
                    item_key = (key[0], key[1], missing_date)
                    if item_key in positions:
                        output_rows[positions[item_key]] = row
                    else:
                        positions[item_key] = len(output_rows)
                        output_rows.append(row)

    prepared = pd.DataFrame(output_rows).sort_values(KEYS + ["date"]).reset_index(drop=True)
    prepared["imputed"] = prepared.get("imputed", False)
    prepared["imputed"] = prepared["imputed"].astype("boolean").fillna(False).astype(bool)
    prepared["is_missing"] = ~prepared["reported"].fillna(False).astype(bool) & ~prepared["imputed"]
    prepared["total_flu_pos"] = pd.to_numeric(prepared["total_flu_pos"], errors="coerce")
    feature_input = prepared.loc[prepared["reported"].fillna(False) | prepared["imputed"]].copy()
    feature_input["log_cases"] = np.log1p(np.clip(feature_input["total_flu_pos"].to_numpy(float), 0, None))
    feature_input["st_log_cases"] = np.nan
    feature_input["log_cases_mean"] = np.nan
    feature_input["log_cases_sd"] = np.nan
    for _, positions in feature_input.groupby(KEYS, sort=False).indices.items():
        values = feature_input.iloc[positions]["log_cases"].to_numpy(float)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=0))
        feature_input.iloc[positions, feature_input.columns.get_loc("log_cases_mean")] = mean
        feature_input.iloc[positions, feature_input.columns.get_loc("log_cases_sd")] = sd
        feature_input.iloc[positions, feature_input.columns.get_loc("st_log_cases")] = (values - mean) / sd
    feature_input["eligible_segment"] = True
    feature_input["logv"] = feature_input["log_cases"]
    feature_input["z"] = feature_input["st_log_cases"]
    return eligible_source, prepared, feature_input, pd.DataFrame(audit)


def prepare_year_definition(year_definition: str = "january_december", root: str | Path | None = None,
                           expected_locations: int | None = None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    data = root / "data"
    raw = pd.read_csv(data / "raw_weekly_locations.csv", parse_dates=["date"])
    metadata = pd.read_csv(data / "location_metadata.csv")
    yearly, location_report = assess_eligibility(raw, metadata, year_definition)
    eligible_locations = int(location_report["keep"].sum())
    if expected_locations is not None and eligible_locations != expected_locations:
        raise ValueError(f"Expected {expected_locations} eligible locations, found {eligible_locations} for {year_definition}")
    eligible_source, imputed_weekly, feature_input, gap_audit = prepare_weekly(raw, location_report, year_definition)
    out_dir = data / "analysis_inputs" / year_definition
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_input.to_csv(out_dir / "standardized_weekly.csv", index=False)
    feature_metadata = metadata.rename(
        columns={"kg_class": "koppen_class", "kg_major": "koppen_major"}
    )
    return feature_input, feature_metadata, location_report, out_dir


def prepare_and_calculate_features(year_definition: str = "january_december", root: str | Path | None = None,
                 expected_locations: int | None = None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    feature_input, metadata, eligibility, out_dir = prepare_year_definition(year_definition, root, expected_locations)
    data = root / "data"
    features = calculate_features(feature_input, metadata, year_definition, out_dir)
    feature_path = out_dir / "features.csv"
    features.to_csv(feature_path, index=False)
    return features


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--year-definition", choices=["both", "january_december", "july_june"], default="both")
    parser.add_argument("--expected-locations", type=int)
    args = parser.parse_args()
    for definition in (("january_december", "july_june") if args.year_definition == "both" else (args.year_definition,)):
        prepare_and_calculate_features(definition, expected_locations=args.expected_locations)
