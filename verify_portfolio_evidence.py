"""Apply source-reviewed evidence to a separate JSON research bundle; preserve CSV inputs.

This is a partial data-verification pass, not a complete population or fitted study.
Run: python verify_portfolio_evidence.py --output portfolio_integration/verification_run_2026-09-06
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from k_netflix_originals import (
    load_top10_file, merge_controls, normalize, prepare_master, process_top10, text_value,
)
from k_netflix_model import fit_mixed_logit

ROOT = Path(__file__).resolve().parent


def apply_evidence(raw_master, countries, evidence):
    """Explicit fields only; no genre heuristic, title fallback, or silent conflict overwrite."""
    if evidence.get("schema_version") != 1:
        raise ValueError("Unsupported evidence schema")
    master = raw_master.astype(object).copy().set_index("work_id", drop=False)
    if not master.index.is_unique:
        raise ValueError("Duplicate master work_id")
    reviewed = set()
    for row in evidence["works"]:
        work = row["work_id"]
        if work in reviewed or work not in master.index:
            raise ValueError(f"Duplicate or unknown evidence work: {work}")
        reviewed.add(work)
        if normalize(row["title"]) != normalize(master.at[work, "tmdb_english_title"]):
            raise ValueError(f"Evidence title identity conflict: {work}")
        if int(master.at[work, "season_number"]) != row["season_number"]:
            raise ValueError(f"Evidence season conflict: {work}")
        if not row["source"].startswith("https://"):
            raise ValueError(f"Missing source: {work}")
        patches = {key: row[key] for key in (
            "netflix_release_date", "is_netflix_original", "is_korean_drama")}
        patches.update(eligibility_source=row["source"], release_date_source=row["source"])
        for key, value in patches.items():
            old = text_value(master.at[work, key])
            if old and old != str(value):
                raise ValueError(f"Existing review conflict, preserve user input: {work}/{key}")
            master.at[work, key] = value
        master.at[work, "verification_status"] = "official_metadata_partial_country_review"
        master.at[work, "verification_note"] = row.get("note", "")
        master.at[work, "release_date_evidence_type"] = row["date_evidence"]
        master.at[work, "cohort_policy_status"] = "original_definition_pending_user_choice"

    for row in evidence["exclusions"]:
        work = row["work_id"]
        if work not in master.index or work in reviewed or not row.get("source"):
            raise ValueError(f"Invalid exclusion: {work}")
        old = text_value(master.at[work, "is_korean_drama"])
        if old not in ("", "0"):
            raise ValueError(f"Exclusion conflicts with existing review: {work}")
        master.at[work, "is_korean_drama"] = 0
        master.at[work, "eligibility_source"] = row["source"]
        master.at[work, "verification_status"] = "excluded_non_live_action_drama"
        master.at[work, "verification_note"] = row["reason"]

    aliases = []
    mapped = set()
    for row in evidence["chart_mappings"]:
        work = row["work_id"]
        if work not in reviewed or work in mapped or not row.get("source"):
            raise ValueError(f"Invalid chart mapping: {work}")
        mapped.add(work)
        master.at[work, "chart_mapping_verified"] = 1
        master.at[work, "chart_mapping_source"] = row["source"]
        aliases.append({key: row[key] for key in ("work_id", "show_title", "season_title", "source")})

    availability = []
    country_list = countries.country_iso2.tolist()
    if len(country_list) != len(set(country_list)):
        raise ValueError("Duplicate countries")
    global_seen = set()
    for row in evidence["global_release_evidence"]:
        work = row["work_id"]
        if (work not in reviewed or work in global_seen or not row.get("source")
                or row["scope"] != "worldwide_netflix_service_markets"):
            raise ValueError(f"Invalid global release evidence: {work}")
        global_seen.add(work)
        # Country rows, not blanket global scope: withheld territories stay unknown.
        if text_value(master.at[work, "availability_scope"]) not in ("", "country"):
            raise ValueError(f"Existing global scope requires manual reconciliation: {work}")
        master.at[work, "availability_scope"] = "country"
        for code in country_list:
            if code in row["withheld_countries"]:
                continue
            availability.append({"work_id": work, "country_iso2": code, "available": 1,
                                 "country_release_date": master.at[work, "netflix_release_date"],
                                 "source": row["source"]})
    return (master.reset_index(drop=True),
            pd.DataFrame(aliases, columns=["work_id", "show_title", "season_title", "source"]),
            pd.DataFrame(availability, columns=["work_id", "country_iso2", "available", "country_release_date", "source"]))


def run(source, evidence_path, output):
    source, evidence_path, output = map(lambda p: Path(p).resolve(), (source, evidence_path, output))
    if output.exists():
        raise FileExistsError(f"Preserving existing output; choose a new directory: {output}")
    config_path = source / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    paths = {key: (source / config[key]).resolve() for key in (
        "master", "countries", "input", "country_controls", "work_controls")}
    hashed = list(paths.values()) + [config_path, evidence_path]
    digests = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in hashed}
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    frames = {key: load_top10_file(path) for key, path in paths.items()}
    master, aliases, availability = apply_evidence(frames["master"], frames["countries"], evidence)
    eligible, audit = prepare_master(master, config["year_start"], config["year_end"])
    panel = process_top10(frames["input"], master, config["year_start"], config["year_end"],
                          aliases=aliases, countries=frames["countries"], availability=availability)
    for level in ("country", "work"):
        panel = merge_controls(panel, frames[level + "_controls"], level)
    panel["log_netflix_users"] = np.log1p(panel.netflix_users.astype(float))
    panel["title_similarity_score"] = np.nan
    panel["local_title_verified"] = 0
    observed = pd.DataFrame(evidence["current_local_titles"])
    observed = observed.rename(columns={"local_title": "current_local_title", "source": "current_title_source"})
    if observed.duplicated(["work_id", "country_iso2"]).any():
        raise ValueError("Duplicate localized title evidence")
    panel = panel.merge(observed, on=["work_id", "country_iso2"], how="left", validate="one_to_one")
    # Current pages are useful evidence but not historical launch-title measurements.
    try:
        _, model_info = fit_mixed_logit(panel)
    except ValueError as exc:
        model_info = {"model_status": "blocked_missing_research_inputs", "reason": str(exc), "model_rows": 0}
    for path in hashed:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[str(path)]:
            raise RuntimeError(f"Source changed during verification: {path}")
    report = {
        "status": "partial_verification_not_final_research", "checked_on": evidence["checked_on"],
        "original_definition": evidence["policy"]["original_definition"],
        "original_candidate_count": len(master), "metadata_eligible_works": len(eligible),
        "verified_non_drama_exclusions": len(evidence["exclusions"]),
        "other_unresolved_candidates": len(master) - len(eligible) - len(evidence["exclusions"]),
        "panel_rows": len(panel), "availability_rows": len(availability),
        "outcome_counts": panel.outcome_status.value_counts().to_dict(),
        "binary_outcome_counts": {str(k): int(v) for k, v in panel.first_week_top10.dropna().value_counts().items()},
        "outcomes_by_work": panel.groupby("work_id").first_week_top10.agg(["count", "sum"]).to_dict("index"),
        "current_local_title_observations": len(observed), "historical_verified_titles": 0,
        "raw_inputs_unchanged": True, "input_sha256": digests,
        "model": model_info, "remaining": evidence["remaining"],
        "warning": "Metadata eligibility is not final sample approval; no population completeness or causal claims. Current titles are not promoted to historical verification. Zero means observed nonentry only with complete charts and reviewed mapping.",
    }
    # Research JSON only. No spreadsheet/CSV authoring or mutation of review inputs.
    output.mkdir(parents=True)
    for name, frame in {"master_verified": master, "master_audit": audit,
                        "aliases_verified": aliases, "availability_verified": availability,
                        "first_week_panel": panel}.items():
        (output / (name + ".json")).write_text(
            frame.to_json(orient="records", date_format="iso", force_ascii=False, indent=2), encoding="utf-8")
    (output / "verification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "portfolio_integration")
    parser.add_argument("--evidence", type=Path, default=ROOT / "portfolio_integration/evidence/official_verification_2026-09-06.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.source, args.evidence, args.output)
    print(json.dumps({k: v for k, v in report.items() if k not in ("input_sha256", "outcomes_by_work")},
                     ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
