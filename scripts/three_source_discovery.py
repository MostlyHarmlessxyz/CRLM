"""Three-source CRLM program discovery using the frozen V2 biological operators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crlm_v2.biology.dev_attrition_rehearsal import (
    _collapse_tier2_bag_attributions_to_fold, compute_program_attribution_nes,
)
from crlm_v2.biology.program_discovery_nmf import (
    DiscoveredStableProgram, bind_unique_scope_for_program,
    discover_consensus_nmf_programs_for_lineage, evaluate_program_scope_on_dev, ZQ_MEAN_TOL,
)
from crlm_v2.biology.reference_panel_hk import (
    HK_STATUS_INSUFFICIENT, aggregate_confirmatory_scores_by_patient, build_hk_reference_panels,
)
from crlm_v2.biology.subpop_spec import (
    CANONICAL_LINEAGES, CANONICAL_SUBPOP_ENUMS, evaluate_bag_subpopulations,
    get_all_gate_exclusion_genes, load_frozen_subpop_gates_config,
)
from crlm_v2.encoders.fold_pca import load_lineage_bags_from_m1_m2
from crlm_v2.freeze.candidate_nominator import CandidateNominationInput, nominate_candidates_from_records
from crlm_v2.freeze.lr_family_nominator import nominate_lr_family_from_dev
from m3_discover_programs_and_rehearse import _clean_json, _load_dev_qc_pass_libraries
from three_source_data import CAPTURES, ROOT, TRAINING, load_capture_bags, load_capture_libraries


OUT = ROOT / "artifacts/extension_20261204/discovery"
SOURCES = tuple(json.loads((OUT / "protocol.json").read_text())["development_sources"])


def write_json(name, payload):
    path = OUT / name
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(_clean_json(payload), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_bags(lineage):
    archived, _ = load_lineage_bags_from_m1_m2(ROOT, lineage=lineage, eligible_only=False, stage="M3")
    bags = archived + load_capture_bags(lineage)
    if {b.cohort_id for b in bags} != set(SOURCES) or len({b.bag_key for b in bags}) != len(bags):
        raise ValueError(f"Invalid source or duplicate specimen in {lineage}")
    return bags


def discover(lineage, axis, cfg, workers):
    folds = json.loads((TRAINING / "clinical_splits.json").read_text())["protocols"]["JointDev_5Fold"]["outer_folds"]
    bags = load_bags(lineage)
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=workers) as pool:
        programs, diagnostics = discover_consensus_nmf_programs_for_lineage(
            bags, folds, axis, lineage=lineage, subpop_cfg=cfg, executor=pool)
    pd.DataFrame({p.program_id: p.full_gate_weights for p in programs}, index=pd.Index(axis, name="gene")).to_parquet(
        OUT / f"{lineage}_loadings.parquet")
    records = []
    for p in programs:
        record = asdict(p)
        del record["full_gate_weights"]
        records.append(record)
    write_json(f"{lineage}_programs.json", {
        "programs": records,
        "folds": [dict(fold=f.fold_id, patients=f.n_donors_in_fold, cells=f.n_sampled_cells,
                       genes=len(f.hvg_genes), retained_clusters=f.n_clusters_retained)
                  for f in diagnostics],
    })
    print(f"{lineage}: {len(programs)} stable programs", flush=True)


def load_programs(lineage):
    payload = json.loads((OUT / f"{lineage}_programs.json").read_text())
    full = pd.read_parquet(OUT / f"{lineage}_loadings.parquet")
    programs = []
    for row in payload["programs"]:
        for name in ("matched_fold_indices", "cross_fold_cosines"):
            row[name] = {int(k): v for k, v in row[name].items()}
        row["top_genes"] = tuple(row["top_genes"])
        programs.append(DiscoveredStableProgram(**row, full_gate_weights=full[row["program_id"]].to_numpy()))
    return programs


def fit_reference(axis, cfg, programs):
    libraries, _ = _load_dev_qc_pass_libraries(ROOT)
    libraries.extend(load_capture_libraries())
    old_roster = pd.read_csv(ROOT / "artifacts/m1/library_qc_summary.csv").library_uid
    new_roster = pd.read_parquet(CAPTURES / "index.parquet").library_uid.unique()
    panel = build_hk_reference_panels(
        libraries, axis, excluded_gate_genes=get_all_gate_exclusion_genes(cfg, include_m2_exclusion_compartments=True),
        excluded_program_genes={g for ps in programs.values() for p in ps for g in p.top_genes},
        expected_library_uids=[*old_roster, *new_roster], require_full_dev_manifest=False)
    panel.diagnostic_df.to_csv(OUT / "reference_panel_diagnostic.csv", index=False)
    write_json("reference_panel.json", panel.to_metadata_dict())
    return panel


def source_direction(evaluation):
    raw = aggregate_confirmatory_scores_by_patient(evaluation.lesion_scores, direction=1)
    means, counts = {}, {}
    for source in SOURCES:
        values = [v for d, v in raw["tumor_pair_dt"].items() if raw["donor_cohort"][d] == source]
        means[source] = float(np.mean(values)) if values else None
        counts[source] = len(values)
    measured = [v for v in means.values() if v is not None]
    same_direction = len(measured) >= 2 and (all(v > ZQ_MEAN_TOL for v in measured)
                                              or all(v < -ZQ_MEAN_TOL for v in measured))
    reasons = [r for r in evaluation.fail_reasons if r != "COHORT_MEANS_NOT_SAME_SIGN"]
    if not same_direction:
        reasons.append("MEASURABLE_SOURCE_MEANS_NOT_SAME_SIGN_OR_LT_TWO")
    return replace(evaluation, fail_reasons=tuple(reasons),
                   is_valid=not reasons and evaluation.direction in (-1, 1)), means, counts


def audit_scopes(axis, cfg):
    programs = {lin: load_programs(lin) for lin in CANONICAL_LINEAGES}
    panel = fit_reference(axis, cfg, programs)
    rows, bound_records = [], []
    for lineage, discovered in programs.items():
        if panel.status == HK_STATUS_INSUFFICIENT:
            for p in discovered:
                for scope in CANONICAL_SUBPOP_ENUMS[lineage]:
                    rows.append(dict(program=p.program_id, lineage=lineage, scope=scope, eligible=False,
                                     fail_reasons=HK_STATUS_INSUFFICIENT))
            continue
        bags = load_bags(lineage)
        subpops = {b.bag_key: evaluate_bag_subpopulations(b, axis, cfg) for b in bags}
        for p in discovered:
            evaluations = {}
            for scope in CANONICAL_SUBPOP_ENUMS[lineage]:
                ev = evaluate_program_scope_on_dev(program=p, subpop_enum=scope, lineage_bags=bags,
                    subpop_evals_by_bag_key=subpops, hk_reference_genes=panel.hk200_genes,
                    gate_axis_genes=axis, subpop_cfg=cfg)
                ev, means, counts = source_direction(ev)
                evaluations[scope] = ev
                rows.append(dict(program=p.program_id, lineage=lineage, scope=scope, eligible=ev.is_valid,
                    fail_reasons="|".join(ev.fail_reasons), direction=ev.direction, pairs=ev.n_pairs_total,
                    non_tie_pairs=ev.n_nontie_pairs, non_tie_concordance=ev.nontie_concordance,
                    quartets=ev.n_quartet_total, quartets_164=ev.n_quartet_164,
                    sum_tumor=ev.sum_dt_q, sum_abs_normal=ev.sum_abs_dn_q, background_ratio=ev.bg_ratio_q,
                    rho_depth=ev.rho_depth, rho_ribo=ev.rho_ribo, rho_hsp=ev.rho_hsp,
                    **{f"mean_{s}": v for s, v in means.items()}, **{f"pairs_{s}": n for s, n in counts.items()}))
            binding = bind_unique_scope_for_program(program_id=p.program_id, lineage=lineage, scope_evaluations=evaluations)
            if binding.bound_scope:
                ev = evaluations[binding.bound_scope]
                bound_records.append(dict(program_id=p.program_id, lineage=lineage, subpop_enum=ev.subpop_enum,
                    direction=ev.direction, top_genes=p.top_genes, top_gene_weights=p.top_gene_weights,
                    quartet_donors=ev.quartet_donors, quartet_dt_by_donor=ev.quartet_dt_by_donor,
                    quartet_dn_by_donor=ev.quartet_dn_by_donor, z_q_own=ev.z_q_own,
                    min_cross_fold_cosine=p.min_cross_fold_cosine, binding_branch=binding.branch))
    pd.DataFrame(rows, columns=None if rows else ["program","lineage","scope","eligible","fail_reasons"]).to_csv(
        OUT / "program_scope_audit.csv", index=False)
    write_json("bound_programs.json", bound_records)
    print(f"{len(rows)} scopes, {len(bound_records)} bound programs; {panel.status}", flush=True)


def freeze(axis, cfg, attribution):
    panel = json.loads((OUT / "reference_panel.json").read_text())
    bound = json.loads((OUT / "bound_programs.json").read_text())
    if not attribution.is_file():
        raise FileNotFoundError(f"Three-source discovery requires completed outer-fold attribution: {attribution}")
    inputs = {lin: [] for lin in CANONICAL_LINEAGES}
    if bound:
        attrs = _collapse_tier2_bag_attributions_to_fold(pd.read_parquet(attribution))
        for row in bound:
            nes = compute_program_attribution_nes(program_id=row["program_id"], lineage=row["lineage"],
                program_genes=row["top_genes"], gene_attributions_df=attrs, strict_missing_raise=True,
                attribution_source="three_source_patient_oof")
            inputs[row["lineage"]].append(CandidateNominationInput(**row, model_attr_abs_nes=nes.abs_nes,
                model_attr_nes=nes.nes, model_attr_es=nes.es, model_attr_p_value=nes.p_value,
                model_attr_source=nes.attribution_source))
    result = nominate_candidates_from_records(candidates_by_lineage=inputs, hk_panel_status=panel["status"],
        hk200_genes=panel["hk200_genes"], hk400_genes=panel["hk400_genes"],
        exposure_ledger=json.loads((ROOT / "configs/static_exposure_ledger.json").read_text()), expected_top_n=30,
        source_m3_paths=[str((OUT / name).relative_to(ROOT)) for name in
                         ("protocol.json", "reference_panel.json", "program_scope_audit.csv", "bound_programs.json")])
    bags = [b for lin in CANONICAL_LINEAGES for b in load_bags(lin)] if result.candidates else []
    subpops = {b.bag_key: evaluate_bag_subpopulations(b, axis, cfg) for b in bags}
    axes = nominate_lr_family_from_dev(nominated_candidates=result.candidates, dev_bags=bags,
        subpop_evals_by_bag_key=subpops, hk200_genes=panel["hk200_genes"], gate_axis_genes=axis,
        repo_root=ROOT, subpop_cfg=cfg)
    write_json("nominated_candidates.json", result.to_dict())
    write_json("frozen_lr_family.json", axes.to_dict())
    print(f"Frozen candidates={len(result.candidates)}, axes={len(axes.axes)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["nmf", "audit", "freeze"])
    parser.add_argument("--lineage", choices=CANONICAL_LINEAGES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--attribution", type=Path, default=TRAINING / "jointdev_fold_gene_attributions.parquet")
    args = parser.parse_args()
    os.environ["CRLM_FIREWALL_LOG"] = str(OUT / "firewall_access.jsonl")
    axis = (ROOT / "configs/gate_axis_g_gate.txt").read_text().splitlines()
    cfg = load_frozen_subpop_gates_config(ROOT / "configs/frozen_subpop_gates.yaml", stage="M3", repo_root=ROOT)
    if args.action == "nmf":
        if not args.lineage:
            parser.error("nmf requires --lineage")
        discover(args.lineage, axis, cfg, args.workers)
    elif args.action == "audit":
        audit_scopes(axis, cfg)
    else:
        freeze(axis, cfg, args.attribution)


if __name__ == "__main__":
    main()
