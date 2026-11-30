"""M0 Pretrained Weight Public Availability Check for PaSCient (Genentech).

Strictly passive read-only verification against public software/model registries
(GitHub, Zenodo, HuggingFace Hub, EuropePMC). NEVER contacts or emails authors.
Writes artifacts/m0/pascient_availability.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import io
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

USER_AGENT = "CRLM-V2-M0-PaSCientCheck/1.2"

WEIGHT_EXTENSIONS = (
    ".ckpt",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".onnx",
    ".weights",
    ".h5",
    ".hdf5",
)

OFFICIAL_HF_OWNERS = ("genentech", "roche")

# Strict URL weight-file boundary regex (never false-matches substrings like "pt" inside "scripts")
URL_EXTRACT_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
WEIGHT_EXT_URL_PATH_RE = re.compile(
    r"\.(?:ckpt|pt|pth|safetensors|bin|onnx|weights|h5|hdf5)(?:/content)?$", re.I
)
OFFICIAL_HF_MODEL_URL_RE = re.compile(
    r"^https?://huggingface\.co/(?:genentech|roche)/[^/\s]*pascient", re.I
)

URLS = {
    "github_repo": "https://api.github.com/repos/Genentech/pascient",
    "github_tree": "https://api.github.com/repos/Genentech/pascient/git/trees/main?recursive=1",
    "github_releases": "https://api.github.com/repos/Genentech/pascient/releases",
    "github_issues": "https://api.github.com/repos/Genentech/pascient/issues?state=all",
    "github_issue_3_comments": "https://api.github.com/repos/Genentech/pascient/issues/3/comments",
    "github_readme": "https://raw.githubusercontent.com/Genentech/pascient/main/README.md",
    "github_license": "https://raw.githubusercontent.com/Genentech/pascient/main/LICENSE",
    "github_inference_notebook": "https://raw.githubusercontent.com/Genentech/pascient/main/pascient/notebooks/paper_figures/model_inference_example.ipynb",
    "huggingface_search": "https://huggingface.co/api/models?search=pascient",
    "zenodo_search": "https://zenodo.org/api/records?q=PaSCient",
    "zenodo_record_17372950": "https://zenodo.org/api/records/17372950",
    "zenodo_record_17372950_zip": "https://zenodo.org/api/records/17372950/files/pascient-2025-10-16.zip/content",
    "europepmc_cell_systems": "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1016/j.cels.2026.101570&resultType=core&format=json",
}


def _http_get(url: str, *, retries: int = 8, timeout: int = 30) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, method="GET", headers={"User-Agent": USER_AGENT}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                expected_len = resp.headers.get("Content-Length")
                chunks: list[bytes] = []
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                data = b"".join(chunks)
                if expected_len is not None and expected_len.isdigit():
                    if len(data) != int(expected_len):
                        raise http.client.IncompleteRead(
                            data, int(expected_len) - len(data)
                        )
                return data
        except (
            urllib.error.URLError,
            ssl.SSLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(min(1.0 * attempt, 4.0))
    raise RuntimeError(f"HTTP GET failed after {retries} attempts for {url}: {last_err}")


def extract_release_weight_assets(releases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ONLY non-empty downloadable GitHub release assets with model weight extensions."""
    weight_assets: list[dict[str, Any]] = []
    for rel in releases:
        tag = rel.get("tag_name")
        for asset in rel.get("assets", []) or []:
            name = str(asset.get("name", ""))
            size = asset.get("size")
            dl_url = asset.get("browser_download_url")
            valid_size = isinstance(size, int) and not isinstance(size, bool) and size > 0
            valid_url = isinstance(dl_url, str) and bool(re.match(r"^https?://\S+", dl_url))
            if name.lower().endswith(WEIGHT_EXTENSIONS) and valid_size and valid_url:
                weight_assets.append(
                    {
                        "release_tag": tag,
                        "asset_name": name,
                        "size_bytes": size,
                        "download_url": dl_url,
                    }
                )
    return weight_assets


def comment_has_public_weight_url(body: str) -> bool:
    """Return True ONLY if a comment contains a real checkpoint/weight file or official HF model URL."""
    for raw_url in URL_EXTRACT_RE.findall(body or ""):
        clean_url = raw_url.rstrip(".,;:")
        parsed = urllib.parse.urlparse(clean_url)
        if WEIGHT_EXT_URL_PATH_RE.search(parsed.path):
            return True
        if OFFICIAL_HF_MODEL_URL_RE.match(clean_url):
            return True
    return False


def inspect_hf_pascient_candidates(
    hf_models: list[dict[str, Any]],
    *,
    fetch_detail: Any = None,
) -> list[dict[str, Any]]:
    """Verify whether any HuggingFace PaSCient model is official and hosts weight files."""
    if fetch_detail is None:
        fetch_detail = lambda mid: json.loads(
            _http_get(
                f"https://huggingface.co/api/models/{urllib.parse.quote(mid, safe='/')}"
            ).decode("utf-8")
        )
    verified: list[dict[str, Any]] = []
    for model in hf_models:
        mid = str(model.get("id", ""))
        if "pascient" not in mid.lower():
            continue
        owner = mid.split("/", 1)[0].lower() if "/" in mid else ""
        is_official_owner = owner in OFFICIAL_HF_OWNERS
        detail = fetch_detail(mid)
        siblings = detail.get("siblings", []) or []
        weight_files = [
            str(s.get("rfilename", ""))
            for s in siblings
            if str(s.get("rfilename", "")).lower().endswith(WEIGHT_EXTENSIONS)
        ]
        if is_official_owner and weight_files and not detail.get("gated", False):
            verified.append(
                {
                    "model_id": mid,
                    "owner": owner,
                    "gated": bool(detail.get("gated", False)),
                    "weight_files": weight_files,
                }
            )
    return verified


def evaluate_pascient_status(
    *,
    repo_weight_files: list[str],
    release_weight_assets: list[dict[str, Any]],
    hf_verified_official_weights: list[dict[str, Any]],
    zen_weight_files: list[str],
    issue3_public_url_found: bool,
    author_request_required: bool,
) -> tuple[bool, str, str]:
    """Deterministically evaluate PaSCient public weight availability status."""
    public_weights_downloadable = bool(
        repo_weight_files
        or release_weight_assets
        or hf_verified_official_weights
        or zen_weight_files
        or issue3_public_url_found
    )
    if public_weights_downloadable:
        return (
            True,
            "AVAILABLE_PUBLIC_WEIGHTS",
            "INCLUDE_IN_BENCHMARK_EVALUATION",
        )
    if author_request_required:
        return (
            False,
            "UNAVAILABLE_AUTHOR_GATED",
            "OMIT_PRETRAINED_WEIGHTS_WITH_EXPLICIT_DISCLOSURE_UNAVAILABLE_AUTHOR_GATED",
        )
    return (
        False,
        "UNAVAILABLE_NOT_RELEASED",
        "OMIT_PRETRAINED_WEIGHTS_WITH_EXPLICIT_DISCLOSURE",
    )


def run_pascient_availability_check(output_json: Path | None = None) -> dict[str, Any]:
    """Check official Genentech/pascient pretrained weight public availability."""
    repo_root = Path(__file__).resolve().parents[3]
    if output_json is None:
        output_json = repo_root / "artifacts" / "m0" / "pascient_availability.json"

    repo = json.loads(_http_get(URLS["github_repo"]).decode("utf-8"))
    tree = json.loads(_http_get(URLS["github_tree"]).decode("utf-8"))
    releases = json.loads(_http_get(URLS["github_releases"]).decode("utf-8"))
    issues = json.loads(_http_get(URLS["github_issues"]).decode("utf-8"))
    issue3_comments = json.loads(_http_get(URLS["github_issue_3_comments"]).decode("utf-8"))
    readme = _http_get(URLS["github_readme"]).decode("utf-8", errors="replace")
    license_text = _http_get(URLS["github_license"]).decode("utf-8", errors="replace")
    nb = json.loads(_http_get(URLS["github_inference_notebook"]).decode("utf-8"))

    repo_blobs = [it["path"] for it in tree.get("tree", []) if it.get("type") == "blob"]
    repo_weight_files = [
        p for p in repo_blobs if p.lower().endswith(WEIGHT_EXTENSIONS)
    ]
    release_weight_assets = extract_release_weight_assets(releases)

    readme_weight_lines = [
        ln.strip()
        for ln in readme.splitlines()
        if any(tok in ln.lower() for tok in ("weight", "request", "gene.com", "checkpoint"))
    ]
    author_request_required = any(
        "upon request" in ln.lower() for ln in readme_weight_lines
    )

    nb_sources = "\n".join(
        "".join(cell.get("source", []))
        for cell in nb.get("cells", [])
        if cell.get("cell_type") == "code"
    )
    m_res = re.search(r'resources_path\s*=\s*"([^"]+)"', nb_sources)
    m_ckpt = re.search(r'checkpoint_path\s*=\s*f?"([^"]+)"', nb_sources)

    issue3 = next((it for it in issues if it.get("number") == 3), None)
    issue3_public_url_found = any(
        comment_has_public_weight_url(str(c.get("body", "")))
        for c in issue3_comments
    )

    hf_models = json.loads(_http_get(URLS["huggingface_search"]).decode("utf-8"))
    hf_pascient_matches = [
        m.get("id")
        for m in hf_models
        if "pascient" in str(m.get("id", "")).lower()
    ]
    hf_verified_official_weights = inspect_hf_pascient_candidates(hf_models)

    zen_search = json.loads(_http_get(URLS["zenodo_search"]).decode("utf-8"))
    zen_rec = json.loads(_http_get(URLS["zenodo_record_17372950"]).decode("utf-8"))
    zen_zip_bytes = _http_get(URLS["zenodo_record_17372950_zip"])
    zen_zip_md5 = hashlib.md5(zen_zip_bytes).hexdigest()
    zen_file_meta = next(
        (
            f
            for f in (zen_rec.get("files") or [])
            if f.get("key") == "pascient-2025-10-16.zip"
        ),
        {},
    )
    zen_published_checksum = str(zen_file_meta.get("checksum", ""))
    zen_published_md5 = (
        zen_published_checksum.split(":", 1)[1]
        if zen_published_checksum.startswith("md5:")
        else None
    )
    zen_md5_matches = zen_published_md5 is not None and zen_zip_md5 == zen_published_md5
    if zen_published_md5 is not None and not zen_md5_matches:
        raise RuntimeError(
            f"Zenodo archive MD5 mismatch: computed={zen_zip_md5}, published={zen_published_md5}"
        )

    with zipfile.ZipFile(io.BytesIO(zen_zip_bytes)) as zf:
        zen_entries = zf.infolist()
        zen_weight_files = [
            info.filename
            for info in zen_entries
            if info.filename.lower().endswith(WEIGHT_EXTENSIONS)
        ]

    epmc = json.loads(_http_get(URLS["europepmc_cell_systems"]).decode("utf-8"))
    pub = epmc.get("resultList", {}).get("result", [{}])[0]
    journal_title = (
        ((pub.get("journalInfo") or {}).get("journal") or {}).get("title")
        or pub.get("journalTitle")
    )
    license_declared = (
        "Apache-2.0"
        if "Apache License, Version 2.0" in license_text
        else (repo.get("license") or {}).get("spdx_id")
    )

    public_weights_downloadable, status, baseline_disposition = evaluate_pascient_status(
        repo_weight_files=repo_weight_files,
        release_weight_assets=release_weight_assets,
        hf_verified_official_weights=hf_verified_official_weights,
        zen_weight_files=zen_weight_files,
        issue3_public_url_found=issue3_public_url_found,
        author_request_required=author_request_required,
    )

    report: dict[str, Any] = {
        "schema_version": "crlm_v2.7_m0_pascient_availability_v1",
        "audit_timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": "PaSCient",
        "organization": "Genentech",
        "status": status,
        "public_weights_downloadable_without_author_contact": public_weights_downloadable,
        "author_request_required": author_request_required,
        "author_contact_performed": False,
        "baseline_disposition": baseline_disposition,
        "publication": {
            "title": pub.get("title"),
            "journal": journal_title,
            "doi": pub.get("doi"),
            "pmid": pub.get("pmid"),
            "pub_year": pub.get("pubYear"),
            "preprint_doi": "10.1101/2024.11.18.624166",
        },
        "checks": {
            "github_official_repo": {
                "url": repo.get("html_url"),
                "default_branch": repo.get("default_branch"),
                "pushed_at": repo.get("pushed_at"),
                "license_github_spdx": (repo.get("license") or {}).get("spdx_id"),
                "license_declared_in_file": license_declared,
                "releases_count": len(releases),
                "release_weight_assets": release_weight_assets,
                "total_repo_files": len(repo_blobs),
                "weight_files_in_repo": repo_weight_files,
                "readme_weight_statements": readme_weight_lines,
                "inference_notebook_hardcoded_resources_path": m_res.group(1) if m_res else None,
                "inference_notebook_hardcoded_checkpoint_path": m_ckpt.group(1) if m_ckpt else None,
                "issue_3_model_checkpoint": {
                    "url": issue3.get("html_url") if issue3 else None,
                    "state": issue3.get("state") if issue3 else None,
                    "title": issue3.get("title") if issue3 else None,
                    "comments": [
                        {
                            "author": (c.get("user") or {}).get("login"),
                            "created_at": c.get("created_at"),
                            "body": c.get("body"),
                        }
                        for c in issue3_comments
                    ],
                    "public_checkpoint_url_posted": issue3_public_url_found,
                },
            },
            "zenodo": {
                "search_total_hits": zen_search.get("hits", {}).get("total"),
                "record_id": zen_rec.get("id"),
                "doi": zen_rec.get("doi"),
                "resource_type": zen_rec.get("metadata", {}).get("resource_type", {}).get("type"),
                "publication_date": zen_rec.get("metadata", {}).get("publication_date"),
                "archive_file": "pascient-2025-10-16.zip",
                "archive_bytes": len(zen_zip_bytes),
                "archive_md5_computed": zen_zip_md5,
                "archive_md5_published": zen_published_md5,
                "archive_md5_matches_published": zen_md5_matches,
                "archive_total_entries": len(zen_entries),
                "weight_files_in_archive": zen_weight_files,
                "finding": (
                    f"Archive contains {len(zen_weight_files)} model checkpoint/weight file(s): {zen_weight_files}."
                    if zen_weight_files
                    else "Software-only snapshot of Genentech/pascient source code and notebooks; contains 0 model checkpoint/weight files."
                ),
            },
            "huggingface_hub": {
                "search_url": URLS["huggingface_search"],
                "total_returned_models": len(hf_models),
                "pascient_model_matches": hf_pascient_matches,
                "verified_official_ungated_weight_repos": hf_verified_official_weights,
            },
        },
        "primary_source_urls_checked": URLS,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify public availability of official Genentech PaSCient pretrained weights."
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    report = run_pascient_availability_check(output_json=args.output_json)
    print(
        json.dumps(
            {
                "status": report["status"],
                "public_weights_downloadable_without_author_contact": report[
                    "public_weights_downloadable_without_author_contact"
                ],
                "author_request_required": report["author_request_required"],
                "author_contact_performed": report["author_contact_performed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
