"""Lazy on-demand deduplicated mmap embedding cache keyed by (train_axis_k_sha, representation_spec_sha).

Implements V2.7 Part 04 §2:
- Avoids pre-generating 65 redundant fold copies on disk/RAM.
- Stores each unique `(train_axis_k_sha, representation_spec_sha)` store as:
    - `manifest.json`: store metadata (axis sha, spec sha, embedding dim, dtype)
    - `embeddings.npy`: single contiguous float32 matrix opened read-only via `np.load(..., mmap_mode='r')`
    - `bag_slices.parquet`: per-bag row offsets `[start_row, end_row)`, `bag_expr_sha256`,
      12-tuple `cell_cache_keys_sha256`, and vocab/coverage gate status.
- When two folds or protocols share the exact same `train_axis_k_sha` (e.g., all 25 inner folds
  of `JointDev_5Fold` or all folds of `Dev245_5Fold` / `LOCO_245_to_164`), they automatically
  share ONE read-only `.npy` file on disk without recomputation!
- Verifies `bag_expr_sha256` on lookup so expression perturbations (e.g., Test 2) never hit stale entries.
- Every disk read/write goes strictly through `crlm_v2.infra.firewall.{guarded_open,validate_path_access}`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.encoders.scgpt_deterministic import ScGPTBagEncodeResult, ScGPTDeterministicEncoder
from crlm_v2.infra.firewall import guarded_open, validate_path_access


SLICE_COLUMNS: Tuple[str, ...] = (
    "bag_key",
    "cohort_id",
    "donor_uid",
    "tissue_type",
    "lesion_uid",
    "library_uid",
    "lineage",
    "bag_expr_sha256",
    "start_row",
    "end_row",
    "n_cells",
    "gate_passed",
    "abstain_reason",
    "n_measured_vocab_genes",
    "n_fold_effective_vocab_genes",
    "vocab_cov_fraction",
    "cell_cache_keys_sha256",
    "device_used",
    "created_utc",
)


def compute_representation_spec_sha(spec: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(dict(spec), sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MmapSliceEntry:
    bag_key: str
    bag_expr_sha256: str
    start_row: int
    end_row: int
    n_cells: int
    gate_passed: bool
    abstain_reason: Optional[str]
    n_measured_vocab_genes: int
    n_fold_effective_vocab_genes: int
    vocab_cov_fraction: float
    cell_cache_keys_sha256: Optional[str]
    device_used: str
    cache_hit: bool
    embeddings: Optional[np.ndarray]  # read-only mmap view (n_cells, dim) float32 when gate_passed=True


class LazyMmapEmbeddingCache:
    """On-demand deduplicated read-only mmap embedding cache."""

    def __init__(
        self,
        cache_root: Path,
        *,
        stage: str = "M4_TIER0_TIER1",
        repo_root: Optional[Path] = None,
    ) -> None:
        self.cache_root = Path(cache_root).resolve()
        self.stage = str(stage)
        self.repo_root = repo_root.resolve() if repo_root is not None else None
        self.cache_root.mkdir(parents=True, exist_ok=True)
        # In-process cache of open read-only mmap arrays keyed by (store_dir, mtime_ns, size)
        self._mmap_handles: Dict[Path, Tuple[Tuple[int, int], np.ndarray]] = {}
        self.stats: Dict[str, int] = {"hits": 0, "misses": 0, "cells_encoded": 0}
        self.accessed_store_paths: set[Path] = set()

    def _record_store_access(self, *paths: Path) -> None:
        for p in paths:
            if p.is_file():
                self.accessed_store_paths.add(p.resolve())

    @staticmethod
    def _indexed_row_count(df: pd.DataFrame) -> int:
        if len(df) == 0:
            return 0
        valid_mask = df["gate_passed"].astype(bool) & (df["end_row"].astype(int) > 0)
        if not bool(valid_mask.any()):
            return 0
        sub = df.loc[valid_mask, ["start_row", "end_row"]].sort_values("start_row")
        expected = 0
        for sr, er in zip(sub["start_row"].astype(int), sub["end_row"].astype(int)):
            if sr < 0 or er < sr:
                raise RuntimeError(f"Corrupted bag_slices.parquet interval [{sr}, {er})")
            if sr != expected:
                raise RuntimeError(
                    f"Non-contiguous bag_slices.parquet interval [{sr}, {er}) expected start {expected}"
                )
            expected = er
        return expected

    def store_dir(self, train_axis_k_sha: str, representation_spec_sha: str) -> Path:
        key_name = f"axis_{train_axis_k_sha[:16]}__spec_{representation_spec_sha[:16]}"
        return self.cache_root / key_name

    def _load_slices_df(self, slices_path: Path) -> pd.DataFrame:
        if not slices_path.is_file():
            return pd.DataFrame(columns=list(SLICE_COLUMNS))
        resolved = validate_path_access(
            slices_path, stage=self.stage, mode="rb", repo_root=self.repo_root, compute_sha256=False
        )
        return pd.read_parquet(resolved)

    def _get_mmap_array(self, npy_path: Path) -> np.ndarray:
        resolved = validate_path_access(
            npy_path, stage=self.stage, mode="rb", repo_root=self.repo_root, compute_sha256=False
        )
        st = resolved.stat()
        sig = (st.st_mtime_ns, st.st_size)
        cached = self._mmap_handles.get(resolved)
        if cached is not None and cached[0] == sig:
            return cached[1]
        arr = np.load(resolved, mmap_mode="r")
        self._mmap_handles[resolved] = (sig, arr)
        return arr

    def _atomic_write_npy(self, target_path: Path, arr: np.ndarray) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = validate_path_access(
            target_path, stage=self.stage, mode="wb", repo_root=self.repo_root
        )
        fd, tmp_name = tempfile.mkstemp(dir=str(resolved.parent), prefix=".emb_", suffix=".npy")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.save(fh, arr)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, resolved)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        self._mmap_handles.pop(resolved, None)

    def _atomic_write_parquet(self, target_path: Path, df: pd.DataFrame) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = validate_path_access(
            target_path, stage=self.stage, mode="wb", repo_root=self.repo_root
        )
        fd, tmp_name = tempfile.mkstemp(dir=str(resolved.parent), prefix=".slices_", suffix=".parquet")
        os.close(fd)
        try:
            df.to_parquet(tmp_name, index=False)
            os.replace(tmp_name, resolved)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _write_manifest(
        self,
        manifest_path: Path,
        *,
        train_axis_k_sha: str,
        representation_spec_sha: str,
        emb_dim: int,
        total_rows: int,
        n_bags: int,
    ) -> None:
        payload = {
            "schema_version": "2.7.0",
            "train_axis_k_sha": train_axis_k_sha,
            "representation_spec_sha": representation_spec_sha,
            "emb_dim": int(emb_dim),
            "dtype": "float32",
            "total_rows": int(total_rows),
            "n_bags": int(n_bags),
            "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with guarded_open(manifest_path, "w", stage=self.stage, repo_root=self.repo_root, encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")

    def get_or_encode_scgpt_bags(
        self,
        bags: Sequence[BagExpressionInput],
        *,
        encoder: ScGPTDeterministicEncoder,
        train_axis_genes: Sequence[str],
        train_axis_k_sha: str,
        scale_factor: float = 10000.0,
        batch_size: Optional[int] = None,
    ) -> Dict[str, MmapSliceEntry]:
        """Fetch bags from read-only mmap cache on hit, or encode ONLY missing bags on demand."""
        spec_sha = encoder.representation_spec_sha256()
        sdir = self.store_dir(train_axis_k_sha, spec_sha)
        sdir.mkdir(parents=True, exist_ok=True)
        npy_path = sdir / "embeddings.npy"
        slices_path = sdir / "bag_slices.parquet"
        manifest_path = sdir / "manifest.json"

        df = self._load_slices_df(slices_path)
        indexed_rows = self._indexed_row_count(df)
        if npy_path.is_file():
            existing_ro = self._get_mmap_array(npy_path)
            npy_rows = int(existing_ro.shape[0])
            if npy_rows < indexed_rows:
                raise RuntimeError(
                    f"Corrupted mmap cache {sdir.name}: embeddings.npy has {npy_rows} rows < indexed {indexed_rows}"
                )
            if npy_rows > indexed_rows:
                # Immediately reconcile physical rows to committed indexed rows EVEN on hit-only reopens!
                trimmed = np.array(existing_ro[:indexed_rows], dtype=np.float32, copy=True)
                self._atomic_write_npy(npy_path, trimmed)
                del trimmed
            self._record_store_access(npy_path, slices_path, manifest_path)
        elif indexed_rows > 0:
            raise RuntimeError(
                f"Corrupted mmap cache {sdir.name}: bag_slices.parquet indexes {indexed_rows} rows but embeddings.npy missing"
            )

        existing_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if len(df) > 0:
            for row in df.to_dict(orient="records"):
                existing_lookup[(str(row["bag_key"]), str(row["bag_expr_sha256"]))] = row

        bag_hashes: Dict[str, str] = {}
        missing_bags: list[BagExpressionInput] = []
        hit_rows: Dict[str, Dict[str, Any]] = {}

        for bag in bags:
            bhash = bag.content_sha256()
            bag_hashes[bag.bag_key] = bhash
            key = (bag.bag_key, bhash)
            if key in existing_lookup:
                hit_rows[bag.bag_key] = existing_lookup[key]
                self.stats["hits"] += 1
            else:
                missing_bags.append(bag)
                self.stats["misses"] += 1

        if missing_bags:
            # Process missing bags in checkpointed chunks so long runs persist progress cleanly on disk
            flush_every = 16
            t_miss_start = time.perf_counter()
            cells_done_this_call = 0
            for chunk_start in range(0, len(missing_bags), flush_every):
                chunk_bags = missing_bags[chunk_start : chunk_start + flush_every]
                # Reconcile starting row STRICTLY to committed `bag_slices.parquet` row count
                # so an interrupted previous write never leaves unindexed trailing rows in embeddings.npy!
                cur_row = self._indexed_row_count(df)
                new_blocks: list[np.ndarray] = []
                new_slice_rows: list[Dict[str, Any]] = []
                now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

                for bag in chunk_bags:
                    res: ScGPTBagEncodeResult = encoder.encode_bag(
                        bag,
                        train_axis_genes=train_axis_genes,
                        train_axis_k_sha=train_axis_k_sha,
                        scale_factor=scale_factor,
                        batch_size=batch_size,
                    )
                    if res.gate_passed and res.embeddings is not None:
                        emb = np.asarray(res.embeddings, dtype=np.float32)
                        start_r = cur_row
                        end_r = cur_row + int(emb.shape[0])
                        cur_row = end_r
                        new_blocks.append(emb)
                        self.stats["cells_encoded"] += int(emb.shape[0])
                        cells_done_this_call += int(emb.shape[0])
                    else:
                        start_r = -1
                        end_r = -1

                    row_rec = {
                        "bag_key": bag.bag_key,
                        "cohort_id": bag.cohort_id,
                        "donor_uid": bag.donor_uid,
                        "tissue_type": bag.tissue_type,
                        "lesion_uid": bag.lesion_uid,
                        "library_uid": bag.library_uid,
                        "lineage": bag.lineage,
                        "bag_expr_sha256": bag_hashes[bag.bag_key],
                        "start_row": int(start_r),
                        "end_row": int(end_r),
                        "n_cells": int(bag.n_cells),
                        "gate_passed": bool(res.gate_passed),
                        "abstain_reason": res.abstain_reason if res.abstain_reason is not None else "",
                        "n_measured_vocab_genes": int(res.n_measured_vocab_genes),
                        "n_fold_effective_vocab_genes": int(res.n_fold_effective_vocab_genes),
                        "vocab_cov_fraction": float(res.vocab_cov_fraction),
                        "cell_cache_keys_sha256": res.cell_cache_keys_sha256 or "",
                        "device_used": res.device_used,
                        "created_utc": now_iso,
                    }
                    new_slice_rows.append(row_rec)
                    hit_rows[bag.bag_key] = row_rec

                prev_indexed = self._indexed_row_count(df)
                added_rows = int(sum(int(b.shape[0]) for b in new_blocks))
                total_rows = prev_indexed + added_rows
                # Preallocate single exact target buffer and stream-copy existing indexed prefix (1x copy)
                combined = np.empty((total_rows, encoder.emb_dim), dtype=np.float32)
                if prev_indexed > 0 and npy_path.is_file():
                    existing_ro = self._get_mmap_array(npy_path)
                    if int(existing_ro.shape[0]) < prev_indexed:
                        raise RuntimeError(
                            f"Corrupted mmap cache {sdir.name}: embeddings.npy rows {existing_ro.shape[0]} < {prev_indexed}"
                        )
                    combined[:prev_indexed] = existing_ro[:prev_indexed]
                write_off = prev_indexed
                for blk in new_blocks:
                    n_b = int(blk.shape[0])
                    if n_b > 0:
                        combined[write_off : write_off + n_b] = blk
                        write_off += n_b

                self._atomic_write_npy(npy_path, combined)
                new_df = pd.DataFrame(new_slice_rows, columns=list(SLICE_COLUMNS))
                df = pd.concat([df, new_df], ignore_index=True) if len(df) > 0 else new_df
                self._atomic_write_parquet(slices_path, df)
                self._write_manifest(
                    manifest_path,
                    train_axis_k_sha=train_axis_k_sha,
                    representation_spec_sha=spec_sha,
                    emb_dim=encoder.emb_dim,
                    total_rows=int(combined.shape[0]),
                    n_bags=int(len(df)),
                )
                self._record_store_access(npy_path, slices_path, manifest_path)
                if len(missing_bags) >= 8:
                    el = max(time.perf_counter() - t_miss_start, 1e-6)
                    done_b = min(chunk_start + len(chunk_bags), len(missing_bags))
                    print(
                        f"  [mmap-cache] axis={train_axis_k_sha[:12]} | encoded {done_b}/{len(missing_bags)} missing bags "
                        f"({cells_done_this_call} cells, {cells_done_this_call / el:.1f} cells/s, store_rows={int(combined.shape[0])})",
                        flush=True,
                    )
                del new_blocks, combined

        # Return zero-copy read-only mmap views for all requested bags
        mmap_arr: Optional[np.ndarray] = self._get_mmap_array(npy_path) if npy_path.is_file() else None
        if npy_path.is_file():
            self._record_store_access(npy_path, slices_path, manifest_path)
        missing_set = {b.bag_key for b in missing_bags}
        results: Dict[str, MmapSliceEntry] = {}

        for bag in bags:
            rec = hit_rows[bag.bag_key]
            gate_ok = bool(rec["gate_passed"])
            abstain = str(rec["abstain_reason"]) if rec["abstain_reason"] else None
            s_r = int(rec["start_row"])
            e_r = int(rec["end_row"])
            emb_view: Optional[np.ndarray] = None
            if gate_ok and mmap_arr is not None and s_r >= 0 and e_r >= s_r:
                emb_view = mmap_arr[s_r:e_r]
            results[bag.bag_key] = MmapSliceEntry(
                bag_key=bag.bag_key,
                bag_expr_sha256=str(rec["bag_expr_sha256"]),
                start_row=s_r,
                end_row=e_r,
                n_cells=int(rec["n_cells"]),
                gate_passed=gate_ok,
                abstain_reason=abstain,
                n_measured_vocab_genes=int(rec["n_measured_vocab_genes"]),
                n_fold_effective_vocab_genes=int(rec["n_fold_effective_vocab_genes"]),
                vocab_cov_fraction=float(rec["vocab_cov_fraction"]),
                cell_cache_keys_sha256=str(rec["cell_cache_keys_sha256"]) or None,
                device_used=str(rec["device_used"]),
                cache_hit=bag.bag_key not in missing_set,
                embeddings=emb_view,
            )
        return results

    def store_disk_usage_mib(self, train_axis_k_sha: str, representation_spec_sha: str) -> float:
        sdir = self.store_dir(train_axis_k_sha, representation_spec_sha)
        if not sdir.is_dir():
            return 0.0
        total_bytes = sum(p.stat().st_size for p in sdir.rglob("*") if p.is_file())
        return float(total_bytes) / (1024.0 * 1024.0)
