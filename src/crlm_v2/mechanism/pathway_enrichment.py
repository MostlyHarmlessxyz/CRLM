"""M7 Explicit-Background Pathway Enrichment: Hypergeometric ORA & Pre-Ranked GSEA.

Implements V2.7 Master Specification §3.0 & Part 06 §2.1:
- Loads frozen non-CRLM general-purpose MSigDB GMT ontologies locked in `configs/allowed_ontologies.json`:
    * `msigdb_hallmark` (`configs/ontologies/h.all.v2024.1.Hs.symbols.gmt`)
    * `msigdb_reactome` (`configs/ontologies/c2.cp.reactome.v2024.1.Hs.symbols.gmt`)
    * `msigdb_gobp` (`configs/ontologies/c5.go.bp.v2024.1.Hs.symbols.gmt`)
  strictly through `guarded_open` and verifies exact SHA-256 against `configs/allowed_ontologies.json`.
- Enforces explicit background universe `U = G_gate cap measured_nuclear_genes` (`configs/gate_axis_g_gate.txt`).
- Runs exact upper-tail hypergeometric ORA (`scipy.stats.hypergeom.sf`) AND deterministic pre-ranked
  Subramanian/fgsea weighted running-sum GSEA (`B = 10,000` permutations seeded strictly via
  `make_numpy_rng("fgsea", program_id, collection_name)` per `configs/rng_adapters.yaml`).
- Applies full-collection Benjamini-Hochberg FDR (`< 0.05`) and tags every output with
  `evidence_layer = "DEV_BIOLOGICAL_ANNOTATION"`.
- ZERO eager module-level file reads; ZERO bare `open()`; ZERO `.read_text()`/`.write_text()`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.infra.firewall import guarded_open


EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION: str = "DEV_BIOLOGICAL_ANNOTATION"
DEFAULT_GSEA_PERMUTATIONS: int = 10000
DEFAULT_FDR_THRESHOLD: float = 0.05
DEFAULT_MIN_PATHWAY_SIZE: int = 5
DEFAULT_MAX_PATHWAY_SIZE: int = 500

CANONICAL_GMT_ONTOLOGY_IDS: Tuple[str, ...] = (
    "msigdb_hallmark",
    "msigdb_reactome",
    "msigdb_gobp",
)


def benjamini_hochberg_full_family(
    raw_p_values: Sequence[float],
    *,
    family_size: Optional[int] = None,
) -> List[float]:
    """Exact Benjamini-Hochberg FDR adjustment preserving full family denominator `m`.

    Any unestimable placeholders (`p = 1.0`) MUST remain in `raw_p_values` (or be accounted
    for via `family_size >= len(raw_p_values)`) so the family denominator NEVER shrinks!
    """
    raw = [float(p) for p in raw_p_values]
    for p in raw:
        if math.isnan(p) or p < 0.0 or p > 1.0 + 1e-12:
            raise ValueError(f"Invalid p-value for Benjamini-Hochberg: {p!r}")

    n_in = len(raw)
    if family_size is not None:
        m_fam = int(family_size)
        if m_fam < n_in:
            raise ValueError(
                f"family_size ({m_fam}) cannot be smaller than len(raw_p_values) ({n_in})."
            )
    else:
        m_fam = n_in

    if m_fam == 0:
        return []

    padded = list(raw) + [1.0] * (m_fam - n_in)
    order = sorted(range(m_fam), key=lambda idx: (padded[idx], idx))
    adj_sorted = [0.0] * m_fam
    running_min = 1.0
    for rev_pos in range(m_fam - 1, -1, -1):
        rank = rev_pos + 1
        orig_idx = order[rev_pos]
        q_val = min(1.0, padded[orig_idx] * float(m_fam) / float(rank))
        running_min = min(running_min, q_val)
        adj_sorted[orig_idx] = running_min
    return adj_sorted[:n_in]


@dataclass(frozen=True)
class PathwayCollection:
    """Verified frozen GMT gene-set collection locked to `configs/allowed_ontologies.json`."""

    collection_id: str
    name: str
    version: str
    local_rel_path: str
    sha256: str
    gene_sets: Mapping[str, FrozenSet[str]]


def parse_gmt_text(gmt_text: str) -> Dict[str, FrozenSet[str]]:
    """Parse MSigDB `.gmt` text into deterministic `{pathway_name: frozenset(genes)}` mapping."""
    gene_sets: Dict[str, FrozenSet[str]] = {}
    for raw_line in gmt_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        pw_name = parts[0].strip()
        if not pw_name:
            continue
        genes = frozenset(g.strip() for g in parts[2:] if g.strip())
        if genes:
            gene_sets[pw_name] = genes
    return dict(sorted(gene_sets.items()))


def load_explicit_g_gate_background(
    repo_root: Path,
    *,
    stage: str = "M7_M8",
    gate_axis_path: Optional[Path] = None,
    measured_nuclear_genes: Optional[Iterable[str]] = None,
) -> Tuple[Tuple[str, ...], Path]:
    """Load explicit `G_gate` background via `guarded_open`, optionally intersected with measured nuclear genes."""
    root = repo_root.resolve()
    g_path = (gate_axis_path or (root / "configs" / "gate_axis_g_gate.txt")).resolve()
    with guarded_open(g_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        raw_lines = fh.read().decode("utf-8").splitlines()
    g_gate = list(dict.fromkeys(ln.strip() for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("#")))
    if not g_gate:
        raise ValueError(f"Explicit G_gate file is empty: {g_path}")

    if measured_nuclear_genes is not None:
        meas_set = {str(g) for g in measured_nuclear_genes if str(g) and not str(g).startswith("MT-")}
        g_gate = [g for g in g_gate if g in meas_set]
    return tuple(g_gate), g_path


def load_verified_gmt_collections(
    repo_root: Path,
    *,
    stage: str = "M7_M8",
    ontology_ids: Sequence[str] = CANONICAL_GMT_ONTOLOGY_IDS,
    allowed_ontologies_path: Optional[Path] = None,
) -> Tuple[Dict[str, PathwayCollection], List[Path]]:
    """Load and SHA-256 verify frozen MSigDB GMT collections strictly via `guarded_open`."""
    root = repo_root.resolve()
    cfg_path = (allowed_ontologies_path or (root / "configs" / "allowed_ontologies.json")).resolve()
    with guarded_open(cfg_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        cfg = json.loads(fh.read().decode("utf-8"))

    ontologies_cfg = cfg.get("ontologies")
    if not isinstance(ontologies_cfg, Mapping):
        raise ValueError(f"Malformed allowed_ontologies.json (missing 'ontologies'): {cfg_path}")

    collections: Dict[str, PathwayCollection] = {}
    accessed_paths: List[Path] = [cfg_path]

    for ont_id in ontology_ids:
        if ont_id not in ontologies_cfg:
            raise KeyError(f"Ontology '{ont_id}' not found in {cfg_path}")
        meta = ontologies_cfg[ont_id]
        if meta.get("non_crlm_general_purpose") is not True:
            raise ValueError(
                f"Ontology '{ont_id}' violates non_crlm_general_purpose policy in {cfg_path}."
            )
        if str(meta.get("format", "")).lower() != "gmt":
            raise ValueError(f"Ontology '{ont_id}' is not a GMT collection (format={meta.get('format')!r}).")

        rel_path = str(meta["local_rel_path"])
        expected_sha = str(meta["sha256"]).strip().lower()
        gmt_path = (root / rel_path).resolve()
        if not gmt_path.is_relative_to(root):
            raise ValueError(f"Ontology path escapes repo_root: {rel_path!r}")

        with guarded_open(gmt_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            raw_bytes = fh.read()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"GMT SHA-256 drift detected for '{ont_id}' ({rel_path}): "
                f"expected={expected_sha}, actual={actual_sha}."
            )

        gene_sets = parse_gmt_text(raw_bytes.decode("utf-8"))
        collections[ont_id] = PathwayCollection(
            collection_id=ont_id,
            name=str(meta.get("name", ont_id)),
            version=str(meta.get("version", "")),
            local_rel_path=rel_path,
            sha256=actual_sha,
            gene_sets=gene_sets,
        )
        accessed_paths.append(gmt_path)

    return collections, accessed_paths


ORA_COLUMNS: Tuple[str, ...] = (
    "target_id",
    "target_type",
    "lineage",
    "collection_id",
    "pathway_name",
    "background_size",
    "query_size_in_bg",
    "pathway_size_in_bg",
    "overlap_count",
    "expected_overlap",
    "fold_enrichment",
    "p_value",
    "fdr_bh",
    "significant_fdr05",
    "overlap_genes",
    "evidence_layer",
)


def run_explicit_background_ora(
    *,
    target_id: str,
    target_type: str,
    lineage: str,
    query_genes: Sequence[str],
    background_genes: Sequence[str],
    collection: PathwayCollection,
    min_set_size: int = DEFAULT_MIN_PATHWAY_SIZE,
    max_set_size: int = DEFAULT_MAX_PATHWAY_SIZE,
    fdr_threshold: float = DEFAULT_FDR_THRESHOLD,
) -> pd.DataFrame:
    """Run exact hypergeometric ORA (`scipy.stats.hypergeom.sf`) over explicit background `U`."""
    bg_set = frozenset(str(g) for g in background_genes if str(g))
    n_bg = len(bg_set)
    if n_bg == 0:
        raise ValueError("Explicit background_genes universe must be non-empty.")

    q_set = frozenset(str(g) for g in query_genes if str(g)) & bg_set
    n_q = len(q_set)

    rows: List[Dict[str, Any]] = []
    for pw_name, raw_pw_genes in sorted(collection.gene_sets.items()):
        pw_in_bg = raw_pw_genes & bg_set
        k_pw = len(pw_in_bg)
        if k_pw < int(min_set_size) or k_pw > int(max_set_size) or k_pw >= n_bg:
            continue

        ov_genes = sorted(q_set & pw_in_bg)
        k_ov = len(ov_genes)
        expected = (float(n_q) * float(k_pw)) / float(n_bg) if n_q > 0 else 0.0
        fold_enr = (float(k_ov) / expected) if expected > 0.0 else 0.0

        if n_q == 0 or k_ov == 0:
            p_val = 1.0
        else:
            p_val = float(hypergeom.sf(k_ov - 1, n_bg, k_pw, n_q))
            p_val = min(1.0, max(0.0, p_val))

        rows.append(
            {
                "target_id": str(target_id),
                "target_type": str(target_type),
                "lineage": str(lineage),
                "collection_id": str(collection.collection_id),
                "pathway_name": str(pw_name),
                "background_size": int(n_bg),
                "query_size_in_bg": int(n_q),
                "pathway_size_in_bg": int(k_pw),
                "overlap_count": int(k_ov),
                "expected_overlap": float(expected),
                "fold_enrichment": float(fold_enr),
                "p_value": float(p_val),
                "fdr_bh": 1.0,
                "significant_fdr05": False,
                "overlap_genes": ";".join(ov_genes),
                "evidence_layer": EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION,
            }
        )

    if not rows:
        return pd.DataFrame(columns=list(ORA_COLUMNS))

    q_vals = benjamini_hochberg_full_family([r["p_value"] for r in rows])
    for row, qv in zip(rows, q_vals):
        row["fdr_bh"] = float(qv)
        row["significant_fdr05"] = bool(qv < float(fdr_threshold))

    df = pd.DataFrame(rows, columns=list(ORA_COLUMNS))
    df = df.sort_values(
        ["fdr_bh", "p_value", "pathway_name"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return df


GSEA_COLUMNS: Tuple[str, ...] = (
    "target_id",
    "target_type",
    "lineage",
    "collection_id",
    "pathway_name",
    "background_size",
    "pathway_size_in_bg",
    "n_perm",
    "es",
    "nes",
    "p_value",
    "p_value_same_sign",
    "fdr_bh",
    "significant_fdr05",
    "n_leading_edge",
    "leading_edge_genes",
    "evidence_layer",
)


def _build_tie_blocks(sorted_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group descending-sorted scores into exact equal-score tie blocks (`block_id`, `block_start`, `block_len`)."""
    n_total = int(sorted_scores.size)
    if n_total == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    new_blk = np.ones(n_total, dtype=bool)
    if n_total > 1:
        new_blk[1:] = sorted_scores[1:] != sorted_scores[:-1]
    starts = np.flatnonzero(new_blk).astype(np.int64)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n_total
    lengths = ends - starts
    block_id = np.cumsum(new_blk, dtype=np.int64) - 1
    return block_id, starts, lengths


def _compute_single_es_and_peak(
    hit_positions_sorted: np.ndarray,
    abs_weights: np.ndarray,
    n_total: int,
    *,
    block_id: Optional[np.ndarray] = None,
    block_start: Optional[np.ndarray] = None,
    block_len: Optional[np.ndarray] = None,
) -> Tuple[float, int, bool]:
    """Exact tie-invariant Subramanian weighted running-sum ES, peak rank index, and estimability flag.

    - All-zero-hit weighted pathways (`sum |w_hits| <= 1e-15`) are marked unestimable (`0.0, -1, False`)
      so alphabetical positions among tied zeros NEVER manufacture spurious significance.
    - Equal-score tie blocks advance hits and misses simultaneously across `[L_b, L_b + M_b - 1]`,
      guaranteeing exact invariance to alphabetical symbol ordering inside ties while remaining
      bit-for-bit identical to standard Subramanian GSEA when scores are distinct (`M_b == 1`).
    """
    n_hits = int(hit_positions_sorted.size)
    n_miss = n_total - n_hits
    if n_hits == 0 or n_miss <= 0:
        return 0.0, -1, False

    w_hits = abs_weights[hit_positions_sorted]
    nr = float(np.sum(w_hits, dtype=np.float64))
    if nr <= 1e-15:
        return 0.0, -1, False

    w_norm = w_hits / nr
    cum_after = np.cumsum(w_norm, dtype=np.float64)
    cum_before = cum_after - w_norm
    j_idx = np.arange(n_hits, dtype=np.int64)

    if block_id is None or block_start is None or block_len is None:
        miss_penalty = (hit_positions_sorted - j_idx).astype(np.float64) / float(n_miss)
        rs_before = cum_before - miss_penalty
        rs_after = cum_after - miss_penalty
    else:
        hb = block_id[hit_positions_sorted]
        l_b = block_start[hb]
        m_b = block_len[hb]
        is_first = np.ones(n_hits, dtype=bool)
        is_last = np.ones(n_hits, dtype=bool)
        if n_hits > 1:
            same_prev = hb[1:] == hb[:-1]
            is_first[1:] = ~same_prev
            is_last[:-1] = ~same_prev
        rs_before = np.where(
            is_first,
            cum_before - (l_b - j_idx).astype(np.float64) / float(n_miss),
            np.inf,
        )
        rs_after = np.where(
            is_last,
            cum_after - ((l_b + m_b) - (j_idx + 1)).astype(np.float64) / float(n_miss),
            -np.inf,
        )

    idx_pos = int(np.argmax(rs_after))
    max_pos = float(rs_after[idx_pos])
    idx_neg = int(np.argmin(rs_before))
    min_neg = float(rs_before[idx_neg])

    if max_pos < 0.0 or not math.isfinite(max_pos):
        max_pos = 0.0
        peak_pos = -1
    else:
        peak_pos = int(hit_positions_sorted[idx_pos])

    if min_neg > 0.0 or not math.isfinite(min_neg):
        min_neg = 0.0
        peak_neg = -1
    else:
        peak_neg = int(hit_positions_sorted[idx_neg])

    if max_pos >= abs(min_neg):
        return max_pos, peak_pos, True
    return min_neg, peak_neg, True


def _compute_batch_null_es(
    sample_matrix: np.ndarray,
    k_size: int,
    abs_weights: np.ndarray,
    n_total: int,
    *,
    block_id: np.ndarray,
    block_start: np.ndarray,
    block_len: np.ndarray,
    batch_size: int = 2000,
) -> np.ndarray:
    """Exact vectorized tie-invariant weighted Subramanian running-sum ES over `B` random subsets of size `k_size`."""
    n_perm = int(sample_matrix.shape[0])
    n_miss = float(n_total - k_size)
    j_idx = np.arange(k_size, dtype=np.float64)[np.newaxis, :]
    j_plus_1 = j_idx + 1.0
    out = np.empty(n_perm, dtype=np.float64)

    for start in range(0, n_perm, batch_size):
        end = min(start + batch_size, n_perm)
        pos = np.sort(sample_matrix[start:end, :k_size], axis=1)
        w = abs_weights[pos]
        nr = np.sum(w, axis=1, keepdims=True, dtype=np.float64)
        zero_nr = (nr <= 1e-15).ravel()
        safe_nr = np.where(nr <= 1e-15, 1.0, nr)
        w_norm = w / safe_nr

        cum_after = np.cumsum(w_norm, axis=1, dtype=np.float64)
        cum_before = cum_after - w_norm

        hb = block_id[pos]
        l_b = block_start[hb].astype(np.float64)
        m_b = block_len[hb].astype(np.float64)
        if k_size > 1:
            same_prev = hb[:, 1:] == hb[:, :-1]
            is_first = np.concatenate([np.ones((end - start, 1), dtype=bool), ~same_prev], axis=1)
            is_last = np.concatenate([~same_prev, np.ones((end - start, 1), dtype=bool)], axis=1)
        else:
            is_first = np.ones((end - start, 1), dtype=bool)
            is_last = np.ones((end - start, 1), dtype=bool)

        rs_enter = np.where(is_first, cum_before - (l_b - j_idx) / n_miss, np.inf)
        rs_exit = np.where(is_last, cum_after - ((l_b + m_b) - j_plus_1) / n_miss, -np.inf)

        max_pos = np.maximum(0.0, np.max(rs_exit, axis=1))
        min_neg = np.minimum(0.0, np.min(rs_enter, axis=1))
        es_batch = np.where(max_pos >= -min_neg, max_pos, min_neg)
        es_batch[zero_nr] = 0.0
        out[start:end] = es_batch
    return out


def run_explicit_background_preranked_gsea(
    *,
    target_id: str,
    target_type: str,
    lineage: str,
    gene_scores: Mapping[str, float],
    background_genes: Sequence[str],
    collection: PathwayCollection,
    n_perm: int = DEFAULT_GSEA_PERMUTATIONS,
    min_set_size: int = DEFAULT_MIN_PATHWAY_SIZE,
    max_set_size: int = DEFAULT_MAX_PATHWAY_SIZE,
    fdr_threshold: float = DEFAULT_FDR_THRESHOLD,
    shared_sample_matrix: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Run deterministic pre-ranked GSEA (`B=10,000`) over explicit background `U`.

    Strictly uses `make_numpy_rng("fgsea", target_id)` per Part 06 §2.1 & `configs/rng_adapters.yaml`,
    reusing `shared_sample_matrix` across the 3 frozen collections when supplied by the suite runner.
    """
    bg_set = frozenset(str(g) for g in background_genes if str(g))
    if not bg_set:
        raise ValueError("Explicit background_genes universe must be non-empty.")

    # Restrict strictly to explicit background U and keep finite scores
    ranked_items: List[Tuple[str, float]] = []
    for g in bg_set:
        if g in gene_scores:
            val = float(gene_scores[g])
            if math.isfinite(val):
                ranked_items.append((g, val))

    if len(ranked_items) < 2:
        return pd.DataFrame(columns=list(GSEA_COLUMNS))

    # Deterministic descending score, tie-broken ascending by gene symbol (tie blocks neutralized in ES!)
    ranked_items.sort(key=lambda item: (-item[1], item[0]))
    ranked_genes = [item[0] for item in ranked_items]
    signed_scores = np.asarray([item[1] for item in ranked_items], dtype=np.float64)
    n_total = len(ranked_genes)
    gene_to_rank = {g: idx for idx, g in enumerate(ranked_genes)}
    abs_weights = np.abs(signed_scores)
    block_id, block_start, block_len = _build_tie_blocks(signed_scores)

    # Filter pathways strictly within ranked explicit background
    eligible_pathways: List[Tuple[str, np.ndarray]] = []
    for pw_name, raw_genes in sorted(collection.gene_sets.items()):
        hits = sorted(gene_to_rank[g] for g in raw_genes if g in gene_to_rank)
        k_sz = len(hits)
        if k_sz < int(min_set_size) or k_sz > int(max_set_size) or k_sz >= n_total:
            continue
        eligible_pathways.append((pw_name, np.asarray(hits, dtype=np.int64)))

    if not eligible_pathways:
        return pd.DataFrame(columns=list(GSEA_COLUMNS))

    b_perm = max(1, int(n_perm))
    k_max = max(int(h.size) for _, h in eligible_pathways)

    if shared_sample_matrix is not None and shared_sample_matrix.shape[0] == b_perm and shared_sample_matrix.shape[1] >= k_max:
        sample_matrix = shared_sample_matrix
    else:
        # Program-level deterministic RNG per Part 06 §2.1: make_numpy_rng("fgsea", target_id)
        rng = make_numpy_rng("fgsea", str(target_id))
        sample_matrix = np.empty((b_perm, k_max), dtype=np.int32)
        for b in range(b_perm):
            sample_matrix[b] = rng.choice(n_total, size=k_max, replace=False)

    # Group pathways by exact size k and compute exact vectorized null distribution ONCE per size k
    by_size: Dict[int, List[Tuple[str, np.ndarray]]] = {}
    for pw_name, hits in eligible_pathways:
        by_size.setdefault(int(hits.size), []).append((pw_name, hits))

    rows: List[Dict[str, Any]] = []
    for k_sz in sorted(by_size.keys()):
        null_es = _compute_batch_null_es(
            sample_matrix,
            k_sz,
            abs_weights,
            n_total,
            block_id=block_id,
            block_start=block_start,
            block_len=block_len,
        )
        abs_null_sorted = np.sort(np.abs(null_es))
        null_sorted = np.sort(null_es)

        pos_null = null_es[null_es > 0.0]
        neg_null = null_es[null_es < 0.0]
        abs_mean_all = float(np.mean(np.abs(null_es)))
        pos_denom = float(np.mean(pos_null)) if pos_null.size > 0 else abs_mean_all
        neg_denom = float(np.mean(np.abs(neg_null))) if neg_null.size > 0 else abs_mean_all
        n_pos_null = int(pos_null.size)
        n_neg_null = int(neg_null.size)

        for pw_name, hits in by_size[k_sz]:
            es_obs, peak_idx, is_est = _compute_single_es_and_peak(
                hits,
                abs_weights,
                n_total,
                block_id=block_id,
                block_start=block_start,
                block_len=block_len,
            )
            if not is_est:
                nes = 0.0
                p_val = 1.0
                p_same = 1.0
                le_genes = []
            else:
                if es_obs >= 0.0:
                    denom = pos_denom
                    le_genes = [ranked_genes[int(p)] for p in hits if peak_idx >= 0 and int(p) <= peak_idx]
                    ge_cnt = int(b_perm - np.searchsorted(null_sorted, es_obs - 1e-12, side="left"))
                    p_same = float(1 + ge_cnt) / float(1 + max(n_pos_null, 1)) if n_pos_null > 0 else 1.0
                    p_same = min(1.0, p_same)
                else:
                    denom = neg_denom
                    le_genes = [ranked_genes[int(p)] for p in hits if peak_idx >= 0 and int(p) >= peak_idx]
                    le_cnt = int(np.searchsorted(null_sorted, es_obs + 1e-12, side="right"))
                    p_same = float(1 + le_cnt) / float(1 + max(n_neg_null, 1)) if n_neg_null > 0 else 1.0
                    p_same = min(1.0, p_same)

                nes = (es_obs / denom) if denom > 1e-12 else 0.0
                n_ext = int(b_perm - np.searchsorted(abs_null_sorted, abs(es_obs) - 1e-12, side="left"))
                p_val = float(1 + n_ext) / float(b_perm + 1)

            rows.append(
                {
                    "target_id": str(target_id),
                    "target_type": str(target_type),
                    "lineage": str(lineage),
                    "collection_id": str(collection.collection_id),
                    "pathway_name": str(pw_name),
                    "background_size": int(n_total),
                    "pathway_size_in_bg": int(k_sz),
                    "n_perm": int(b_perm),
                    "es": float(es_obs),
                    "nes": float(nes),
                    "p_value": float(p_val),
                    "p_value_same_sign": float(p_same),
                    "fdr_bh": 1.0,
                    "significant_fdr05": False,
                    "n_leading_edge": len(le_genes),
                    "leading_edge_genes": ";".join(le_genes),
                    "evidence_layer": EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION,
                }
            )

    q_vals = benjamini_hochberg_full_family([r["p_value"] for r in rows])
    for row, qv in zip(rows, q_vals):
        row["fdr_bh"] = float(qv)
        row["significant_fdr05"] = bool(qv < float(fdr_threshold))

    df = pd.DataFrame(rows, columns=list(GSEA_COLUMNS))
    df = df.sort_values(
        ["fdr_bh", "p_value", "pathway_name"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return df


def _draw_shared_program_sample_matrix(
    *,
    target_id: str,
    bg_genes: Sequence[str],
    collections: Mapping[str, PathwayCollection],
    ontology_ids: Sequence[str],
    n_perm: int,
    min_set_size: int,
    max_set_size: int,
) -> Optional[np.ndarray]:
    """Draw ONE deterministic `make_numpy_rng('fgsea', target_id)` stream reused across all frozen collections."""
    bg_set = frozenset(str(g) for g in bg_genes if str(g))
    n_total = len(bg_set)
    if n_total < 2:
        return None
    k_max = 0
    for col_id in ontology_ids:
        col = collections[col_id]
        for raw_genes in col.gene_sets.values():
            k_sz = len(raw_genes & bg_set)
            if int(min_set_size) <= k_sz <= int(max_set_size) and k_sz < n_total:
                if k_sz > k_max:
                    k_max = k_sz
    if k_max == 0:
        return None
    b_perm = max(1, int(n_perm))
    rng = make_numpy_rng("fgsea", str(target_id))
    mat = np.empty((b_perm, k_max), dtype=np.int32)
    for b in range(b_perm):
        mat[b] = rng.choice(n_total, size=k_max, replace=False)
    return mat


def run_m7_pathway_enrichment_suite(
    *,
    repo_root: Path,
    nominated_candidates: Sequence[Mapping[str, Any]],
    program_full_loadings_df: Optional[pd.DataFrame],
    paired_bg_mil_attributions_df: Optional[pd.DataFrame],
    measured_nuclear_genes: Optional[Iterable[str]] = None,
    ontology_ids: Sequence[str] = CANONICAL_GMT_ONTOLOGY_IDS,
    n_perm: int = DEFAULT_GSEA_PERMUTATIONS,
    min_set_size: int = DEFAULT_MIN_PATHWAY_SIZE,
    max_set_size: int = DEFAULT_MAX_PATHWAY_SIZE,
    fdr_threshold: float = DEFAULT_FDR_THRESHOLD,
    stage: str = "M7_M8",
    allowed_ontologies_path: Optional[Path] = None,
    gate_axis_path: Optional[Path] = None,
    strict_canonical_inputs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], List[Path]]:
    """Run full M7 explicit-`G_gate` ORA + pre-ranked GSEA across frozen candidates and PairedBgMIL (PCA-32) attributions."""
    bg_genes, bg_path = load_explicit_g_gate_background(
        repo_root,
        stage=stage,
        gate_axis_path=gate_axis_path,
        measured_nuclear_genes=measured_nuclear_genes,
    )
    bg_set = frozenset(bg_genes)
    collections, ont_paths = load_verified_gmt_collections(
        repo_root,
        stage=stage,
        ontology_ids=ontology_ids,
        allowed_ontologies_path=allowed_ontologies_path,
    )
    accessed = [bg_path, *ont_paths]

    ora_frames: List[pd.DataFrame] = []
    gsea_frames: List[pd.DataFrame] = []

    # 1. Frozen M5 nominated candidates: top-30 ORA + full 5-fold consensus loading w_bar_r pre-ranked GSEA
    loading_gene_col = "gene"
    if strict_canonical_inputs and len(nominated_candidates) > 0:
        if program_full_loadings_df is None or loading_gene_col not in program_full_loadings_df.columns:
            raise ValueError(
                "Canonical M7 pathway enrichment requires M3 'program_full_loadings.parquet' with column 'gene'."
            )
        present_loading_genes = set(program_full_loadings_df[loading_gene_col].astype(str).tolist())
        missing_bg = sorted(bg_set - present_loading_genes)
        if missing_bg:
            raise ValueError(
                f"M3 program_full_loadings.parquet is missing {len(missing_bg)} G_gate background gene(s) "
                f"(sample={missing_bg[:5]})."
            )

    for cand in nominated_candidates:
        cid = str(cand.get("candidate_id", cand.get("program_id", "CAND")))
        pid = str(cand.get("program_id", cid))
        lin = str(cand.get("lineage", ""))
        top_genes = [str(g) for g in cand.get("top_genes", ())]

        score_map: Dict[str, float] = {}
        if (
            program_full_loadings_df is not None
            and loading_gene_col in program_full_loadings_df.columns
            and pid in program_full_loadings_df.columns
        ):
            genes_arr = program_full_loadings_df[loading_gene_col].astype(str).tolist()
            vals_arr = pd.to_numeric(program_full_loadings_df[pid], errors="coerce").to_numpy(dtype=np.float64)
            for g, v in zip(genes_arr, vals_arr):
                if math.isfinite(float(v)):
                    score_map[g] = float(v)
            if strict_canonical_inputs:
                miss_fin = [g for g in bg_genes if g not in score_map]
                if miss_fin:
                    raise ValueError(
                        f"Nominated program '{pid}' has non-finite/missing loadings on {len(miss_fin)} G_gate gene(s)."
                    )
        elif strict_canonical_inputs:
            raise ValueError(
                f"Canonical M7 pathway enrichment requires column '{pid}' in M3 program_full_loadings.parquet; "
                f"refusing fallback to top_gene_weights."
            )
        else:
            raw_w = cand.get("top_gene_weights", {})
            for g in bg_genes:
                score_map[g] = float(raw_w.get(g, 0.0))

        cand_bg = [g for g in bg_genes if g in score_map]
        shared_mat = _draw_shared_program_sample_matrix(
            target_id=pid,
            bg_genes=cand_bg,
            collections=collections,
            ontology_ids=ontology_ids,
            n_perm=n_perm,
            min_set_size=min_set_size,
            max_set_size=max_set_size,
        )
        for col_id in ontology_ids:
            col = collections[col_id]
            ora_df = run_explicit_background_ora(
                target_id=pid,
                target_type="M5_CANDIDATE_CONSENSUS_LOADING",
                lineage=lin,
                query_genes=top_genes,
                background_genes=cand_bg,
                collection=col,
                min_set_size=min_set_size,
                max_set_size=max_set_size,
                fdr_threshold=fdr_threshold,
            )
            if len(ora_df) > 0:
                ora_frames.append(ora_df)

            gsea_df = run_explicit_background_preranked_gsea(
                target_id=pid,
                target_type="M5_CANDIDATE_CONSENSUS_LOADING",
                lineage=lin,
                gene_scores=score_map,
                background_genes=cand_bg,
                collection=col,
                n_perm=n_perm,
                min_set_size=min_set_size,
                max_set_size=max_set_size,
                fdr_threshold=fdr_threshold,
                shared_sample_matrix=shared_mat,
            )
            if len(gsea_df) > 0:
                gsea_frames.append(gsea_df)

    # 2. PairedBgMIL (PCA-32) gene attributions: embed EACH outer fold on full fixed `bg_genes` (`G_gate`)
    #    with `0.0` contribution for unselected genes BEFORE averaging across all 5 outer folds!
    req_cols = {
        "protocol",
        "outer_fold",
        "lineage",
        "representation",
        "model_name",
        "gene",
        "diff_attr_LM_minus_PT",
    }
    if strict_canonical_inputs:
        if paired_bg_mil_attributions_df is None or len(paired_bg_mil_attributions_df) == 0:
            raise ValueError("Canonical M7 pathway enrichment requires non-empty M4 gene_attributions.parquet.")
        miss_attr_cols = sorted(req_cols - set(paired_bg_mil_attributions_df.columns))
        if miss_attr_cols:
            raise ValueError(
                f"M4 gene_attributions.parquet is missing required columns {miss_attr_cols}."
            )

    if paired_bg_mil_attributions_df is not None and len(paired_bg_mil_attributions_df) > 0:
        if not req_cols.issubset(set(paired_bg_mil_attributions_df.columns)):
            miss_attr_cols = sorted(req_cols - set(paired_bg_mil_attributions_df.columns))
            raise ValueError(
                f"PairedBgMIL attribution DataFrame missing required columns {miss_attr_cols}."
            )
        sub_attr = paired_bg_mil_attributions_df[
            (paired_bg_mil_attributions_df["protocol"].astype(str) == "JointDev_5Fold")
            & (paired_bg_mil_attributions_df["model_name"].astype(str) == "PairedBgMIL")
            & (paired_bg_mil_attributions_df["representation"].astype(str) == "PCA-32")
        ].copy()
        if strict_canonical_inputs and len(sub_attr) == 0:
            raise ValueError(
                "M4 gene_attributions.parquet contains 0 rows for JointDev_5Fold / PairedBgMIL / PCA-32."
            )
        expected_canonical_folds = {f"outer_{i}" for i in range(5)}
        if strict_canonical_inputs:
            present_lins = set(sub_attr["lineage"].astype(str).unique().tolist())
            miss_lins = sorted({"T_NK", "Myeloid", "B_Plasma"} - present_lins)
            if miss_lins:
                raise ValueError(
                    f"M4 PairedBgMIL (PCA-32) attributions missing canonical lineage(s): {miss_lins}"
                )

        for lin, grp in sub_attr.groupby("lineage", sort=True):
            folds_seen = sorted(grp["outer_fold"].astype(str).unique().tolist())
            if strict_canonical_inputs and set(folds_seen) != expected_canonical_folds:
                raise ValueError(
                    f"M4 PairedBgMIL (PCA-32) lineage '{lin}' must provide all 5 outer folds "
                    f"{sorted(expected_canonical_folds)}; got {folds_seen}."
                )
            n_folds = len(folds_seen)
            if n_folds == 0:
                continue

            # Sum within (outer_fold, gene) if needed, then divide by n_folds across full fixed G_gate (`0.0` for unselected!)
            fold_gene_mean = (
                grp.assign(_val=pd.to_numeric(grp["diff_attr_LM_minus_PT"], errors="coerce"))
                .dropna(subset=["_val"])
                .groupby(["outer_fold", "gene"], sort=True)["_val"]
                .mean()
            )
            sum_by_gene = fold_gene_mean.groupby("gene", sort=True).sum()
            attr_scores: Dict[str, float] = {g: 0.0 for g in bg_genes}
            for g, s_val in sum_by_gene.items():
                gs = str(g)
                if gs in attr_scores and math.isfinite(float(s_val)):
                    attr_scores[gs] = float(s_val) / float(n_folds)

            if len(bg_genes) < 2:
                continue
            target_id = f"PairedBgMIL_PCA32_{lin}"
            sorted_attr = sorted(attr_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            top_pos = [g for g, v in sorted_attr[:50] if v > 0.0]
            top_neg = [g for g, v in reversed(sorted_attr[-50:]) if v < 0.0]

            shared_mat_attr = _draw_shared_program_sample_matrix(
                target_id=target_id,
                bg_genes=bg_genes,
                collections=collections,
                ontology_ids=ontology_ids,
                n_perm=n_perm,
                min_set_size=min_set_size,
                max_set_size=max_set_size,
            )
            for col_id in ontology_ids:
                col = collections[col_id]
                gsea_df = run_explicit_background_preranked_gsea(
                    target_id=target_id,
                    target_type="PAIREDBGMIL_PCA32_GENE_ATTRIBUTION",
                    lineage=str(lin),
                    gene_scores=attr_scores,
                    background_genes=bg_genes,
                    collection=col,
                    n_perm=n_perm,
                    min_set_size=min_set_size,
                    max_set_size=max_set_size,
                    fdr_threshold=fdr_threshold,
                    shared_sample_matrix=shared_mat_attr,
                )
                if len(gsea_df) > 0:
                    gsea_frames.append(gsea_df)

                for dir_label, q_list in (("LM_UP", top_pos), ("PT_UP", top_neg)):
                    if not q_list:
                        continue
                    ora_df = run_explicit_background_ora(
                        target_id=f"{target_id}_{dir_label}",
                        target_type="PAIREDBGMIL_PCA32_GENE_ATTRIBUTION",
                        lineage=str(lin),
                        query_genes=q_list,
                        background_genes=bg_genes,
                        collection=col,
                        min_set_size=min_set_size,
                        max_set_size=max_set_size,
                        fdr_threshold=fdr_threshold,
                    )
                    if len(ora_df) > 0:
                        ora_frames.append(ora_df)

    all_ora = pd.concat(ora_frames, ignore_index=True) if ora_frames else pd.DataFrame(columns=list(ORA_COLUMNS))
    all_gsea = pd.concat(gsea_frames, ignore_index=True) if gsea_frames else pd.DataFrame(columns=list(GSEA_COLUMNS))

    summary = {
        "schema_version": "2.7.0",
        "evidence_layer": EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION,
        "explicit_background_size": len(bg_genes),
        "n_perm": int(n_perm),
        "fdr_threshold": float(fdr_threshold),
        "verified_ontologies": {
            cid: {
                "name": col.name,
                "version": col.version,
                "local_rel_path": col.local_rel_path,
                "sha256": col.sha256,
                "n_gene_sets_raw": len(col.gene_sets),
            }
            for cid, col in collections.items()
        },
        "n_candidates_evaluated": len(nominated_candidates),
        "n_ora_rows": int(len(all_ora)),
        "n_ora_significant_fdr05": int(all_ora["significant_fdr05"].sum()) if len(all_ora) > 0 else 0,
        "n_gsea_rows": int(len(all_gsea)),
        "n_gsea_significant_fdr05": int(all_gsea["significant_fdr05"].sum()) if len(all_gsea) > 0 else 0,
    }
    return all_ora, all_gsea, summary, accessed


__all__ = [
    "CANONICAL_GMT_ONTOLOGY_IDS",
    "DEFAULT_FDR_THRESHOLD",
    "DEFAULT_GSEA_PERMUTATIONS",
    "DEFAULT_MAX_PATHWAY_SIZE",
    "DEFAULT_MIN_PATHWAY_SIZE",
    "EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION",
    "GSEA_COLUMNS",
    "ORA_COLUMNS",
    "PathwayCollection",
    "benjamini_hochberg_full_family",
    "load_explicit_g_gate_background",
    "load_verified_gmt_collections",
    "parse_gmt_text",
    "run_explicit_background_ora",
    "run_explicit_background_preranked_gsea",
    "run_m7_pathway_enrichment_suite",
]
