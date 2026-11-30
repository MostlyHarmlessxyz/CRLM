"""M7 Structured Falsifiable Wet-Lab Functional Hypothesis Protocol Generator.

Implements V2.7 Master Specification §0.1, §3.0 & Part 06 §2.4:
- Generates structured, programmatically anchored falsifiable wet-lab validation protocols
  (`artifacts/m7/wetlab_falsification_protocols.json` & `.md`) strictly for external-supported
  candidates (`Level-1`, `Level-2a`, `Level-2b`, `Level-2c`).
- Explicitly excludes `Level-4*` non-supported candidates from wet-lab escalation and cleanly
  handles empty candidate families (`M_cand == 0`) or 0 external-supported candidates without
  post-hoc hypothesis fabrication!
- Every protocol specifies:
    1. Primary human cell sources & FACS sorting markers matched to canonical `SubpopulationSpec`
    2. Perturbation / blockade targets anchored to frozen candidate genes & significant M7 L-R axes
    3. Quantitative primary & normal-organ background readouts
    4. Explicit negative falsification kill criteria (both direction failure AND normal-organ excess failure)
    5. Scope disclaimer (computational project deliverable only; wet-lab execution not claimed).
- ZERO eager module-level file reads; ZERO bare `open()`; ZERO `.read_text()`/`.write_text()`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from crlm_v2.infra.firewall import guarded_open, validate_path_access


SUPPORTED_EVIDENCE_PREFIXES: Tuple[str, ...] = (
    "Level-1",
    "Level-2a",
    "Level-2b",
    "Level-2c",
)

COMPUTATIONAL_SCOPE_DISCLAIMER: str = (
    "Computational project deliverable only: this protocol defines a falsifiable experimental blueprint "
    "with explicit negative kill criteria; wet-lab execution is NOT required or claimed by CRLM V2.7."
)

_SUBPOP_FACS_ISOLATION_PANELS: Mapping[str, Dict[str, str]] = {
    "All_T_NK": {
        "cell_source": "Matched primary human CRLM (LM), primary CRC (PT), adjacent normal liver (NL), and normal colon (NC) CD45+ immune isolates",
        "facs_markers": "CD45+ CD3+ or CD56+/KLRD1+ (excluding EPCAM+, COL1A1+, CD14+/CD68+, CD19+/CD79A+)",
        "coculture_system": "Autologous or HLA-matched patient-derived CRLM tumor organoid + matched hepatic sinusoidal endothelial/stromal vs normal colon epithelial organoid co-culture",
    },
    "CD8_T": {
        "cell_source": "Primary human CD8+ T cells sorted from matched CRLM/PT/NL/NC resections or healthy donor PBMCs conditioned in LM vs PT secretomes",
        "facs_markers": "CD45+ CD3+ CD8A+ CD4- FOXP3-",
        "coculture_system": "3D CRC/CRLM tumor-organoid cytotoxic co-culture with paired hepatic vs colonic stromal conditioned media",
    },
    "CD4_Conv": {
        "cell_source": "Primary human conventional CD4+ T cells sorted from matched CRLM/PT/NL/NC resections",
        "facs_markers": "CD45+ CD3+ CD4+ CD25low/FOXP3- CD8A-",
        "coculture_system": "Primary APC-primed conventional CD4+ T-cell + CRC organoid co-culture under liver vs colon background conditioning",
    },
    "Treg_FOXP3": {
        "cell_source": "Primary human regulatory T cells sorted from matched CRLM/PT/NL/NC resections",
        "facs_markers": "CD45+ CD3+ CD4+ CD25high CD127low (intracellular FOXP3+ verification)",
        "coculture_system": "Treg-CD8+ T-cell suppression assay in CRLM organoid + hepatic/colonic stromal microenvironments",
    },
    "NK_CD3neg": {
        "cell_source": "Primary human CD3- NK cells sorted from matched CRLM/PT/NL/NC resections",
        "facs_markers": "CD45+ CD3- CD56+/KLRD1+ NKG7+",
        "coculture_system": "NK-cell tumor-organoid killing and degranulation assay under hepatic vs colonic organoid background controls",
    },
    "All_Myeloid": {
        "cell_source": "Matched primary human CRLM/PT/NL/NC CD45+ myeloid cells or CD14+ monocyte-derived macrophages",
        "facs_markers": "CD45+ CD11B+/CSF1R+ CD68+/HLA-DR+ (excluding CD3+, CD19+, FCGR3B+/CXCR2+ neutrophils)",
        "coculture_system": "Primary human myeloid + CRLM/PT tumor organoid co-culture paired with normal liver (Kupffer/NL) and normal colon (NC) background controls",
    },
    "Macrophage_Core": {
        "cell_source": "Primary human tissue macrophages isolated from matched CRLM/PT/NL/NC resections or human CD14+ monocyte-derived macrophages",
        "facs_markers": "CD45+ CD68+ CSF1R+ C1Q+/MRC1+ FCN1low CD1C-",
        "coculture_system": "Primary macrophage + CRLM organoid + autologous T-cell tri-culture paired with normal liver vs normal colon stromal background controls",
    },
    "Monocyte_Core": {
        "cell_source": "Primary human classical/inflammatory monocytes from matched resections or peripheral CD14+ isolates",
        "facs_markers": "CD45+ CD14+ FCN1+ S100A8/A9+ C1QAlow CD1C-",
        "coculture_system": "Transwell monocyte recruitment & differentiation assay in CRLM vs PT vs NL/NC conditioned organoid systems",
    },
    "cDC_Core": {
        "cell_source": "Primary human conventional dendritic cells isolated from matched CRLM/PT/NL/NC resections",
        "facs_markers": "CD45+ HLA-DRhigh CD1C+/CLEC10A+ or CLEC9A+/XCR1+ CD14- CD68-",
        "coculture_system": "cDC antigen cross-presentation & T-cell priming co-culture under CRLM vs PT vs NL/NC organoid conditioning",
    },
    "All_B_Plasma": {
        "cell_source": "Primary human B/plasma lineage cells from matched CRLM/PT/NL/NC resections",
        "facs_markers": "CD45+ CD79A+ (CD19+/MS4A1+ or CD38high/CD138+/MZB1+)",
        "coculture_system": "B/plasma cell + T-cell + CRC organoid co-culture with paired normal liver and normal colon controls",
    },
    "Plasma_MZB1": {
        "cell_source": "Primary human antibody-secreting plasma cells from matched CRLM/PT/NL/NC resections",
        "facs_markers": "CD45+ CD38high CD138+/SDC1+ BCMA/TNFRSF17+ MS4A1-",
        "coculture_system": "Plasma-cell survival, immunoglobulin isotype secretion, and myeloid-crosstalk co-culture under LM/PT/NL/NC conditioning",
    },
    "B_Cell_MS4A1": {
        "cell_source": "Primary human mature B cells from matched CRLM/PT/NL/NC resections",
        "facs_markers": "CD45+ CD19+ CD20/MS4A1+ CD138- MZB1-",
        "coculture_system": "B-cell antigen presentation and TLS-like B-T-organoid co-culture paired with normal liver and colon controls",
    },
}


@dataclass(frozen=True)
class WetLabFalsificationProtocol:
    """Single structured falsifiable wet-lab validation blueprint anchored to M5/M6/M7 artifacts."""

    protocol_id: str
    candidate_id: str
    program_id: str
    lineage: str
    subpop_enum: str
    direction: int
    external_evidence_level: str
    escalation_tier: str  # CONFIRMATORY_PRIORITY (Level-1/2a) | DIRECTIONAL_EXPLORATORY (Level-2b/2c)
    known_225857_lit_dir: bool
    scientific_boundary_note: str
    primary_cell_sources: Dict[str, str]
    perturbation_and_blockade_targets: Dict[str, Any]
    quantitative_readouts: Dict[str, Any]
    negative_falsification_criteria: List[str]
    evidence_anchors: Dict[str, Any]
    computational_scope_disclaimer: str = COMPUTATIONAL_SCOPE_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "candidate_id": self.candidate_id,
            "program_id": self.program_id,
            "lineage": self.lineage,
            "subpop_enum": self.subpop_enum,
            "direction": int(self.direction),
            "external_evidence_level": self.external_evidence_level,
            "escalation_tier": self.escalation_tier,
            "known_225857_lit_dir": bool(self.known_225857_lit_dir),
            "scientific_boundary_note": self.scientific_boundary_note,
            "primary_cell_sources": dict(self.primary_cell_sources),
            "perturbation_and_blockade_targets": dict(self.perturbation_and_blockade_targets),
            "quantitative_readouts": dict(self.quantitative_readouts),
            "negative_falsification_criteria": list(self.negative_falsification_criteria),
            "evidence_anchors": dict(self.evidence_anchors),
            "computational_scope_disclaimer": self.computational_scope_disclaimer,
        }


_PRIMARY_SIGNED_FUNCTIONAL_ENDPOINT_BY_LINEAGE: Mapping[str, Dict[str, str]] = {
    "Myeloid": {
        "endpoint_id": "F_func_myeloid_signed_IFNG_suppression_log2",
        "definition": (
            "Signed suppression of co-cultured autologous CD8+ T-cell IFNG secretion "
            "(`direction * (-Delta_log2_IFNG_pg_ml)`, oriented by frozen candidate `direction` so `D_T_vitro > 0` "
            "represents the predicted CRLM shift; tumor-organoid Annexin-V apoptosis and IL10 ELISA are secondary)"
        ),
    },
    "T_NK": {
        "endpoint_id": "F_func_tnk_signed_organoid_specific_lysis_pct",
        "definition": (
            "Signed change in autologous tumor-organoid specific lysis percentage "
            "(`direction * Delta_specific_lysis_pct`, oriented by frozen candidate `direction` so `D_T_vitro > 0` "
            "represents the predicted CRLM shift; IFNG/TNF ELISA are secondary)"
        ),
    },
    "B_Plasma": {
        "endpoint_id": "F_func_bplasma_signed_opsonophagocytic_regulatory_index",
        "definition": (
            "Signed change in conditioned-medium antibody-dependent opsonophagocytic / regulatory T-cell index "
            "(`direction * Delta_ADCP_regulatory_z`, oriented by frozen candidate `direction` so `D_T_vitro > 0` "
            "represents the predicted CRLM shift; IgG/IgA subclass titers are secondary)"
        ),
    },
}


def evaluate_organ_background_vitro_decision(
    *,
    d_t_oriented: float,
    d_n_oriented: float,
    signed_ratio_ci_low: float,
    abs_ratio_ci_low: float,
    signed_ratio_ci_high: Optional[float] = None,
    abs_ratio_ci_high: Optional[float] = None,
) -> Dict[str, Any]:
    """Deterministic interval-supported decision rule for NL-vs-NC organ-background control (`P1-10` + `R3 P1-7`).

    - Requires same-sign directional agreement (`d_t_oriented > 0` and `d_n_oriented > 0`) BEFORE
      declaring that normal organ background reproduced the tumor shift!
    - Requires an explicit finite upper bound `signed_ratio_ci_high < 1.00` (and `d_n_oriented < d_t_oriented`)
      before claiming conclusive subdominance (`F2_BG_THRESHOLD_EXCEEDED_SUBDOMINANT`); if `signed_ratio_ci_low >= 0.50`
      while the upper bound is omitted or `>= 1.00`, returns `F2_BG_THRESHOLD_EXCEEDED_DOMINANCE_UNRESOLVED`.
    - Requires an explicit finite upper bound `abs_ratio_ci_high < 0.50` before claiming
      `PASS_METASTASIS_SPECIFIC_BEYOND_ORGAN_BG`; omitting the upper bound or spanning `>= 0.50` returns
      `INCONCLUSIVE_UNDERPOWERED`.
    """
    dt_v = float(d_t_oriented)
    dn_v = float(d_n_oriented)
    sr_lo = float(signed_ratio_ci_low)
    ar_lo = float(abs_ratio_ci_low)
    sr_hi_raw = signed_ratio_ci_high
    has_sr_hi = sr_hi_raw is not None and math.isfinite(float(sr_hi_raw))
    has_ar_hi = abs_ratio_ci_high is not None and math.isfinite(float(abs_ratio_ci_high))

    if dt_v <= 0.0:
        return {
            "decision": "TUMOR_COCULTURE_MODEL_NONPOSITIVE_FALSIFIED",
            "reproduces_tumor_shift": False,
            "directional_agreement": False,
            "background_dominant": False,
            "subdominance_established": False,
            "falsifies_metastasis_specificity": True,
        }

    same_sign = dn_v > 0.0
    if same_sign and sr_lo >= 1.0:
        return {
            "decision": "ORGAN_BG_DOMINANT_REPRODUCES_TUMOR_SHIFT",
            "reproduces_tumor_shift": True,
            "directional_agreement": True,
            "background_dominant": True,
            "subdominance_established": False,
            "falsifies_metastasis_specificity": True,
        }
    if same_sign and sr_lo >= 0.50:
        if has_sr_hi and float(sr_hi_raw) < 1.0 and dn_v < dt_v:
            return {
                "decision": "F2_BG_THRESHOLD_EXCEEDED_SUBDOMINANT",
                "reproduces_tumor_shift": True,
                "directional_agreement": True,
                "background_dominant": False,
                "subdominance_established": True,
                "falsifies_metastasis_specificity": True,
            }
        return {
            "decision": "F2_BG_THRESHOLD_EXCEEDED_DOMINANCE_UNRESOLVED",
            "reproduces_tumor_shift": True,
            "directional_agreement": True,
            "background_dominant": None,
            "subdominance_established": False,
            "falsifies_metastasis_specificity": True,
        }
    if (not same_sign) and ar_lo >= 0.50:
        return {
            "decision": "F2_BG_CRITERION_NOT_MET_OPPOSITE_SIGN_SHIFT",
            "reproduces_tumor_shift": False,
            "directional_agreement": False,
            "background_dominant": False,
            "subdominance_established": False,
            "falsifies_metastasis_specificity": True,
        }
    if has_ar_hi and float(abs_ratio_ci_high) < 0.50 and abs(dn_v) / dt_v < 0.50:
        return {
            "decision": "PASS_METASTASIS_SPECIFIC_BEYOND_ORGAN_BG",
            "reproduces_tumor_shift": False,
            "directional_agreement": same_sign,
            "background_dominant": False,
            "subdominance_established": True,
            "falsifies_metastasis_specificity": False,
        }
    return {
        "decision": "INCONCLUSIVE_UNDERPOWERED",
        "reproduces_tumor_shift": False,
        "directional_agreement": same_sign,
        "background_dominant": None,
        "subdominance_established": False,
        "falsifies_metastasis_specificity": False,
    }


def _is_external_supported_level(evidence_level: str) -> bool:
    lv = str(evidence_level).strip()
    return any(lv.startswith(pref) for pref in SUPPORTED_EVIDENCE_PREFIXES)


def _classify_escalation_tier(evidence_level: str) -> str:
    lv = str(evidence_level).strip()
    if lv.startswith(("Level-1", "Level-2a")):
        return "CONFIRMATORY_PRIORITY"
    return "DIRECTIONAL_EXPLORATORY"


def generate_wetlab_falsification_protocols(
    *,
    nominated_candidates: Sequence[Mapping[str, Any]],
    m6_adjudications: Sequence[Mapping[str, Any]],
    pathway_gsea_df: Optional[pd.DataFrame] = None,
    liana_main_df: Optional[pd.DataFrame] = None,
    xenium_spatial_df: Optional[pd.DataFrame] = None,
    source_artifact_sha256: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Generate falsifiable wet-lab blueprints strictly for externally supported candidates (handles empty cleanly!)."""
    adj_by_cid = {str(a["candidate_id"]): dict(a) for a in m6_adjudications}
    protocols: List[WetLabFalsificationProtocol] = []
    excluded_candidates: List[Dict[str, Any]] = []

    for cand in nominated_candidates:
        cid = str(cand["candidate_id"])
        pid = str(cand["program_id"])
        lin = str(cand["lineage"])
        subpop = str(cand["subpop_enum"])
        direction = int(cand["direction"])
        top_genes = [str(g) for g in cand.get("top_genes", ())]
        adj = adj_by_cid.get(cid, {})
        ev_level = str(adj.get("evidence_level", "Level-4a [EXTERNAL_NO_ELIGIBLE_PAIRS]"))

        if not _is_external_supported_level(ev_level):
            excluded_candidates.append(
                {
                    "candidate_id": cid,
                    "program_id": pid,
                    "lineage": lin,
                    "subpop_enum": subpop,
                    "external_evidence_level": ev_level,
                    "decision": "NOT_RECOMMENDED_FOR_WETLAB_ESCALATION",
                    "reason": "Failed external directional/confirmatory support criteria in M6 adjudication.",
                }
            )
            continue

        # Collect linked FDR < 0.05 pathways from M7 GSEA (DEV_BIOLOGICAL_ANNOTATION layer)
        top_pathways: List[Dict[str, Any]] = []
        if pathway_gsea_df is not None and len(pathway_gsea_df) > 0:
            pw_sub = pathway_gsea_df[
                (pathway_gsea_df["target_id"].astype(str) == pid)
                & (pathway_gsea_df["significant_fdr05"].astype(bool))
            ].head(5)
            for row in pw_sub.itertuples(index=False):
                top_pathways.append(
                    {
                        "collection_id": str(row.collection_id),
                        "pathway_name": str(row.pathway_name),
                        "nes": float(row.nes),
                        "fdr_bh": float(row.fdr_bh),
                    }
                )

        # Collect linked FDR < 0.05 strict-denom L-R axes involving this subpop
        linked_lr_axes: List[Dict[str, Any]] = []
        if liana_main_df is not None and len(liana_main_df) > 0:
            lr_sub = liana_main_df[
                (
                    (liana_main_df["sender_subpop"].astype(str) == subpop)
                    | (liana_main_df["receiver_subpop"].astype(str) == subpop)
                )
                & (liana_main_df["significant_fdr05"].astype(bool))
            ].head(5)
            for row in lr_sub.itertuples(index=False):
                linked_lr_axes.append(
                    {
                        "axis_id": str(row.axis_id),
                        "sender_subpop": str(row.sender_subpop),
                        "receiver_subpop": str(row.receiver_subpop),
                        "ligand_genes": str(row.ligand_genes),
                        "receptor_genes": str(row.receptor_genes),
                        "fdr_bh_one_sided": float(row.fdr_bh_one_sided),
                    }
                )

        # Collect linked spatial Xenium results (if any tested)
        linked_spatial: List[Dict[str, Any]] = []
        if xenium_spatial_df is not None and len(xenium_spatial_df) > 0:
            sp_sub = xenium_spatial_df[
                (
                    (xenium_spatial_df["sender_subpop"].astype(str) == subpop)
                    | (xenium_spatial_df["receiver_subpop"].astype(str) == subpop)
                )
                & (xenium_spatial_df["tile_permutation_executed"].astype(bool))
            ].head(4)
            for row in sp_sub.itertuples(index=False):
                linked_spatial.append(
                    {
                        "slide_id": str(row.slide_id),
                        "axis_id": str(row.axis_id),
                        "t_sp_obs": float(row.t_sp_obs),
                        "p_value_mc": float(row.p_value_mc),
                        "fdr_bh": float(row.fdr_bh) if pd.notna(row.fdr_bh) else None,
                    }
                )

        dir_str = "LM_UP_vs_PT" if direction > 0 else "LM_DOWN_vs_PT"
        raw_assay_note = (
            "reducing raw assay elevation toward PT baseline"
            if direction > 0
            else "restoring raw assay suppression back toward PT baseline"
        )
        is_lin_all = bool(cand.get("is_lineage_all", subpop.startswith("All_")))
        n_conf_denom = int(cand.get("n_g_conf_denom") or len(cand.get("g_conf_denom") or ()) or (200 + len(top_genes)))
        iso_panel = _SUBPOP_FACS_ISOLATION_PANELS.get(
            subpop,
            {
                "cell_source": f"Primary human {lin} ({subpop}) immune cells from matched CRLM/PT/NL/NC resections",
                "facs_markers": f"Canonical frozen_subpop_gates.yaml panel for {subpop}",
                "coculture_system": "Matched CRLM vs PT vs NL/NC primary organoid-immune co-culture",
            },
        )

        blockade_targets = [
            f"Paracrine receptor/ligand blockade of {ax['ligand_genes']} -> {ax['receptor_genes']} ({ax['sender_subpop']} -> {ax['receiver_subpop']})"
            for ax in linked_lr_axes
        ]
        if not blockade_targets:
            blockade_targets = [
                (
                    f"Upstream LM-organoid conditioned-secretome blockade OR CRISPRi/siRNA perturbation of candidate "
                    f"drivers ({', '.join(top_genes[:5])}), evaluated strictly on orthogonal functional phenotype and "
                    f"leave-perturbed-gene-out frozen program sub-score (preventing circular target self-scoring)"
                )
            ]

        if is_lin_all:
            composition_criterion = (
                f"FALSIFICATION CRITERION 3 (Cell-Intrinsic Sub-Hypothesis Scope Limit for {subpop}): "
                f"Because {subpop} is a lineage-wide endpoint, M6 confirmation validly encompasses composition shifts, "
                f"cell-intrinsic reprogramming, or both. If FACS-purified fine subpopulations exhibit 95% CIs within "
                f"[-10%, +10%] of zero transcriptional shift on frozen E^(p), ONLY the cell-intrinsic reprogramming "
                f"sub-hypothesis is falsified while the lineage recruitment/survival composition mechanism remains active "
                f"for transwell chemotaxis/viability testing."
            )
        else:
            composition_criterion = (
                f"FALSIFICATION CRITERION 3 (Gating Contamination Kill for {subpop}): "
                f"Multi-parameter FACS purification of {subpop} reduces the LM-vs-PT frozen E^(p) difference to "
                f"< 20% of the single-cell estimate (95% CI upper bound < 20% across n >= 6 donors), falsifying a genuine "
                f"within-{subpop} state shift in favor of ambient RNA / doublet gating contamination."
            )

        func_spec = _PRIMARY_SIGNED_FUNCTIONAL_ENDPOINT_BY_LINEAGE.get(
            lin,
            {
                "endpoint_id": f"F_func_{lin.lower()}_signed_primary_index",
                "definition": (
                    f"Pre-declared single signed functional co-culture index for {lin} "
                    f"(oriented by frozen candidate `direction` so `D_T_vitro > 0` matches the predicted CRLM shift)"
                ),
            },
        )
        func_ep_id = func_spec["endpoint_id"]
        func_ep_def = func_spec["definition"]

        protocol = WetLabFalsificationProtocol(
            protocol_id=f"WETLAB_{cid}_{lin}_{subpop}",
            candidate_id=cid,
            program_id=pid,
            lineage=lin,
            subpop_enum=subpop,
            direction=direction,
            external_evidence_level=ev_level,
            escalation_tier=_classify_escalation_tier(ev_level),
            known_225857_lit_dir=bool(cand.get("known_225857_lit_dir", False)),
            scientific_boundary_note=str(cand.get("scientific_boundary_note", "")),
            primary_cell_sources={
                "source_tissue_design": iso_panel["cell_source"],
                "facs_sorting_markers": iso_panel["facs_markers"],
                "coculture_platform": iso_panel["coculture_system"],
                "biological_replicates_min": (
                    "n >= 6 independent human biological donors (adequately powered so paired 95% CI half-width <= 0.20 SD; "
                    "underpowered runs with wide CIs spanning both 0% and >= 25% effect are classified INCONCLUSIVE_UNDERPOWERED, not falsified)"
                ),
            },
            perturbation_and_blockade_targets={
                "predicted_in_vivo_direction": dir_str,
                "top_program_genes": top_genes[:10],
                "primary_perturbation_arms": blockade_targets,
                "mandatory_controls": [
                    "Matched isotype IgG / non-targeting sgRNA vehicle control in LM-conditioned co-culture",
                    "Paired normal-liver (NL) vs normal-colon (NC) organoid-conditioned baseline arm (controlling organ-intrinsic background)",
                ],
                "linked_fdr05_pathways_dev_annotation": top_pathways,
                "linked_fdr05_lr_axes": linked_lr_axes,
            },
            quantitative_readouts={
                "primary_molecular_readout": (
                    f"Frozen M5 weighted program score E^(p) computed strictly over the frozen denominator "
                    f"G_conf_denom = hk200 U P_j ({n_conf_denom} genes: frozen hk200 reference union {len(top_genes)} "
                    f"program genes, weighted by frozen M5 consensus weights w_j; using leave-target-out P_j \\ {{g*}} "
                    f"when directly knocking down gene g*) within sorted {subpop}, paired with flow-cytometric Delta_Prop."
                ),
                "primary_signed_functional_endpoint_id": func_ep_id,
                "functional_coculture_readout": (
                    f"Single pre-declared primary signed decision endpoint `{func_ep_id}`: {func_ep_def}."
                ),
                "spatial_co_localization_check": (
                    "Multiplex IF / spatial transcriptomics validation of cell-to-cell proximity (<= 30 um) "
                    "with registered H&E tissue-mask necrosis exclusion (upgrading the 15 um cell-occupancy proxy mask)."
                ),
            },
            negative_falsification_criteria=[
                (
                    f"FALSIFICATION CRITERION 1 (Orthogonal Signed Functional & Effect-Size Kill on `{func_ep_id}`): "
                    f"Because `{func_ep_id}` and `direction * E^(p)` are already oriented by frozen candidate `direction` "
                    f"so `D_T_vitro > 0` represents the predicted CRLM shift ({raw_assay_note}), across adequately powered "
                    f"donor replicates (n >= 6) target blockade falsifies the hypothesis if it either increases `{func_ep_id}` "
                    f"further away from zero OR yields a paired 95% confidence interval whose upper bound excludes >= 25% "
                    f"attenuation (decrease toward zero) of the oriented LM-vs-PT shift `D_T_vitro` on `{func_ep_id}` and "
                    f"leave-target-out `direction * {pid}` (imprecise CIs spanning both 0% and >= 25% attenuation are "
                    f"INCONCLUSIVE_UNDERPOWERED rather than falsified)."
                ),
                (
                    f"FALSIFICATION CRITERION 2 (Signed Organ-Background Specificity Kill on E^(p) and `{func_ep_id}`): "
                    f"Let D_T_vitro and D_N_vitro denote frozen-direction-oriented LM-vs-PT and NL-vs-NC shifts on frozen E^(p) "
                    f"and `{func_ep_id}` (`evaluate_organ_background_vitro_decision`). "
                    f"(a) Declaring metastasis-specificity beyond organ background (`PASS_METASTASIS_SPECIFIC_BEYOND_ORGAN_BG`) "
                    f"requires an explicit paired 95% CI upper bound `|D_N_vitro| / D_T_vitro < 0.50` (wider or missing upper bounds "
                    f"are `INCONCLUSIVE_UNDERPOWERED`). "
                    f"(b) Same-direction normal-organ reproduction requires `D_T_vitro > 0` AND `D_N_vitro > 0` (`sign(D_N_vitro) == sign(D_T_vitro)`) "
                    f"with paired 95% CI lower bound `D_N_vitro / D_T_vitro >= 0.50`: conclusive subdominance (`F2_BG_THRESHOLD_EXCEEDED_SUBDOMINANT`, "
                    f"background smaller than tumor shift) additionally requires upper bound `D_N_vitro / D_T_vitro < 1.00`, whereas intervals "
                    f"reaching `>= 1.00` with lower bound `< 1.00` are `F2_BG_THRESHOLD_EXCEEDED_DOMINANCE_UNRESOLVED` and lower bound `>= 1.00` is "
                    f"`ORGAN_BG_DOMINANT_REPRODUCES_TUMOR_SHIFT`. "
                    f"(c) An opposite-direction normal shift (`D_T_vitro > 0` and `D_N_vitro < 0`) with paired 95% CI lower bound "
                    f"`|D_N_vitro| / |D_T_vitro| >= 0.50` NEVER constitutes normal-organ reproduction of the tumor shift and is "
                    f"classified distinctly as `F2_BG_CRITERION_NOT_MET_OPPOSITE_SIGN_SHIFT`."
                ),
                composition_criterion,
            ],
            evidence_anchors={
                "m6_f1_holm_p": adj.get("f1_holm_p"),
                "m6_f2_status": adj.get("f2_status"),
                "m6_n_pair_src1": adj.get("n_pair_src1"),
                "m6_n_pair_src2": adj.get("n_pair_src2"),
                "m6_n_quartet_ext": adj.get("n_quartet_ext"),
                "linked_xenium_spatial_tests": linked_spatial,
                "source_artifact_sha256": dict(source_artifact_sha256 or {}),
            },
        )
        protocols.append(protocol)

    if len(nominated_candidates) == 0:
        status = "EMPTY_CANDIDATE_FAMILY_NO_PROTOCOLS"
    elif len(protocols) == 0:
        status = "NO_EXTERNALLY_SUPPORTED_CANDIDATES_FOR_ESCALATION"
    else:
        status = "FALSIFIABLE_PROTOCOLS_GENERATED"

    return {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": status,
        "computational_scope_disclaimer": COMPUTATIONAL_SCOPE_DISCLAIMER,
        "n_nominated_candidates": len(nominated_candidates),
        "n_protocols_generated": len(protocols),
        "n_candidates_not_escalated": len(excluded_candidates),
        "protocols": [p.to_dict() for p in protocols],
        "non_escalated_candidates": excluded_candidates,
    }


def render_wetlab_protocols_markdown(bundle: Mapping[str, Any]) -> str:
    """Render deterministic Markdown falsifiable wet-lab protocol cards from JSON bundle."""
    lines: List[str] = [
        "# CRLM V2.7 Falsifiable Wet-Lab Functional Validation Protocols (M7)",
        "",
        f"- **Status**: `{bundle['status']}`",
        f"- **Nominated Candidates Evaluated**: `{bundle['n_nominated_candidates']}`",
        f"- **Falsifiable Protocols Generated**: `{bundle['n_protocols_generated']}`",
        f"- **Candidates Not Escalated (`Level-4*`)**: `{bundle['n_candidates_not_escalated']}`",
        f"- **Scope Disclaimer**: {bundle['computational_scope_disclaimer']}",
        "",
    ]

    protocols = bundle.get("protocols", [])
    if not protocols:
        lines.extend(
            [
                "## No Wet-Lab Escalation Triggered",
                "",
                "Zero candidates met external support criteria (`Level-1` / `Level-2a` / `Level-2b` / `Level-2c`). "
                "Per CRLM V2.7 anti-fabrication policy, no post-hoc wet-lab hypothesis was fabricated.",
                "",
            ]
        )
    else:
        for p in protocols:
            lines.extend(
                [
                    f"## {p['protocol_id']}",
                    "",
                    f"- **Candidate / Program**: `{p['candidate_id']}` / `{p['program_id']}` (`{p['lineage']}` :: `{p['subpop_enum']}`)",
                    f"- **External Evidence Level**: `{p['external_evidence_level']}` (`{p['escalation_tier']}`)",
                    f"- **Known `GSE225857` Literature Direction**: `{p['known_225857_lit_dir']}`",
                    f"- **Scientific Interpretation Boundary**: {p['scientific_boundary_note']}",
                    "",
                    "### 1. Primary Cell Sources & Co-Culture System",
                    f"- **Tissue / Donors**: {p['primary_cell_sources']['source_tissue_design']}",
                    f"- **FACS Sorting Panel**: {p['primary_cell_sources']['facs_sorting_markers']}",
                    f"- **Co-Culture Platform**: {p['primary_cell_sources']['coculture_platform']}",
                    f"- **Minimum Replicates**: {p['primary_cell_sources']['biological_replicates_min']}",
                    "",
                    "### 2. Perturbation & Blockade Targets",
                    f"- **Predicted In Vivo Direction**: `{p['perturbation_and_blockade_targets']['predicted_in_vivo_direction']}`",
                    f"- **Top Consensus Program Genes**: `{', '.join(p['perturbation_and_blockade_targets']['top_program_genes'])}`",
                ]
            )
            for arm in p["perturbation_and_blockade_targets"]["primary_perturbation_arms"]:
                lines.append(f"- **Target Arm**: {arm}")
            for ctrl in p["perturbation_and_blockade_targets"]["mandatory_controls"]:
                lines.append(f"- **Control Arm**: {ctrl}")
            lines.extend(
                [
                    "",
                    "### 3. Quantitative Readouts",
                    f"- **Primary Molecular Readout**: {p['quantitative_readouts']['primary_molecular_readout']}",
                    f"- **Functional Readout**: {p['quantitative_readouts']['functional_coculture_readout']}",
                    f"- **Spatial Upgrade**: {p['quantitative_readouts']['spatial_co_localization_check']}",
                    "",
                    "### 4. Explicit Negative Falsification Criteria",
                ]
            )
            for crit in p["negative_falsification_criteria"]:
                lines.append(f"- {crit}")
            lines.append("")

    non_esc = bundle.get("non_escalated_candidates", [])
    if non_esc:
        lines.extend(["## Non-Escalated Candidates (`Level-4*`)", ""])
        for ex in non_esc:
            lines.append(
                f"- `{ex['candidate_id']}` (`{ex['program_id']}`, `{ex['lineage']}::{ex['subpop_enum']}`): "
                f"`{ex['external_evidence_level']}` — {ex['decision']}"
            )
        lines.append("")

    return "\n".join(lines)


def save_wetlab_falsification_protocols(
    bundle: Mapping[str, Any],
    *,
    json_path: Path,
    md_path: Path,
    stage: str = "M7_M8",
    repo_root: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Persist wet-lab falsification protocol JSON + Markdown strictly via `guarded_open`."""
    jp = validate_path_access(Path(json_path).resolve(), stage=stage, mode="w", repo_root=repo_root)
    mp = validate_path_access(Path(md_path).resolve(), stage=stage, mode="w", repo_root=repo_root)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    with guarded_open(jp, "w", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
        json.dump(dict(bundle), fh, indent=2, sort_keys=True)
        fh.write("\n")

    md_text = render_wetlab_protocols_markdown(bundle)
    with guarded_open(mp, "w", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
        fh.write(md_text)

    return jp, mp


__all__ = [
    "COMPUTATIONAL_SCOPE_DISCLAIMER",
    "SUPPORTED_EVIDENCE_PREFIXES",
    "WetLabFalsificationProtocol",
    "evaluate_organ_background_vitro_decision",
    "generate_wetlab_falsification_protocols",
    "render_wetlab_protocols_markdown",
    "save_wetlab_falsification_protocols",
]
