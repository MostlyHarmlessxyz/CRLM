# CRLM V2 M0 External Metadata, Identity Traceability & Feasibility Audit Report

- **Audit Timestamp (UTC)**: `2026-11-29T15:01:25Z`
- **Boundary Enforcement**: `STRICTLY_ENFORCED_ZERO_EXPRESSION_AND_ZERO_ASSAY_NUMERIC_DECODE` (HTTP HEAD only on raw tar archives and count/h5ad expression matrices with HEAD preserved across redirects; public metadata tables, clinical supplement pages [13, 14, 15] only via header-strip location, and supplementary code ZIP directory listing downloaded; binary byte-slice TSV scan decodes ONLY identity columns with zero expression or numeric assay/QC columns decoded)
- **Gate Decision (`recommended_route`)**: **`DUAL_SOURCE_FEASIBLE`**

---

## 1. Executive Summary & Gate Decision

- **GSE225857 4-Level Traceability**: **6 / 7** date-like metadata codes (`s0107, s0115, s0813, s0920, s1125, s1231`) are classified **`TRACEABLE_UNIQUE`** at the patient $\leftrightarrow$ CNSA donor/date $\leftrightarrow$ physical BD Rhapsody immune cartridge level; within-cartridge `SampleTagXX -> organ` disambiguation (`CCL` vs `LCL` sharing cartridge `*_3_4`, and normal/blood tags sharing `*_5_7`/`*_1_2`/`*_5_6`) is **conditional on the authors' deposited `organs` column in `GSM7058754/755` `meta.txt.gz` because reconciled `sampleinfo.csv` rows are unavailable**. Untraceable code(s) (`s0816`) are classified **`UNTRACEABLE_CODE_ONLY`** and excluded from primary clinical-cohort inference.
- **Verified Sampling Ceilings (conditional on author GEO meta organs)**: `GSE225857` contributes `N_pair_max = 6` PT–LM pairs and `N_Q_max = 5` 4-tissue quartets; `GSE315534` contributes `N_pair_max = 3` pairs and `N_Q_max = 0` quartets. Combined `Ext-E1` provides **`N_pair_max = 9`** (minimum exact one-sided sign-flip `p = 2^-9 = 0.001953125`, 3-candidate Holm `p = 0.005859375 < 0.05`) and **`N_Q_max = 5`**.
- **Raw Per-Library Feature Tables (`GSE225857`)**: **`False`** (0/12 traceable immune cartridges covered; `CONSERVATIVE_SINGLE_LIBRARY_UNKNOWN_ZERO_MASK_REQUIRED (m_g(b)=0 whenever library-level sum x_cg == 0; per CRLM V2.7 §1.1)`).
- **Operational Risk Flags**: `F2_ATTRITION_RISK_HIGH_AT_MODERATE_ETA`, `RAW_PER_LIBRARY_FEATURES_ABSENT_OR_INCOMPLETE_MANDATORY_UNKNOWN_ZERO_MASK`, `RAW_SAMPLEINFO_CSV_UNRECONCILED_WITHIN_CARTRIDGE_ORGANS_CONDITIONAL`, `UNREPORTED_CODE_S0816_MUST_BE_EXCLUDED_IN_M6`.
- **Rationale**: Primary metadata from BioStudies S-EPMC10275599 Tables S2-S4, official CNSA CNP0002540 public metadata TSVs, GitHub jalon9358/LianLab_CRCLM, and GEO GSM7058754/755 identity-only metadata close the patient <-> CNSA donor/sampling-date <-> date-code <-> physical BD Rhapsody cartridge chain for 6 clinical patients (s0107, s0115, s0813, s0920, s1125, s1231). Because reconciled sampleinfo.csv rows are unavailable (sampleinfo_csv_present_in_repository=False, all_traceable_sampleinfo_reconciled=False), within-cartridge SampleTagXX -> organ disambiguation (CCL vs LCL sharing *_3_4, and CNL/LNL/PBL sharing the normal/blood cartridge) is conditional on the authors' deposited organs column in GSM7058754/755 meta.txt.gz (6/6 clinical patients match Table S4 CD45+ organ sets and 6/6 match CD45- organ sets; 0 row inconsistencies and 0 sampletag conflicts across GEO metadata, though a hypothetical within-cartridge tag swap cannot be independently refuted without reconciled sampleinfo.csv or controlled FASTQs). Untraceable code(s) (s0816) are excluded. GSE225857 contributes N_pair_max=6 and N_Q_max=5, and GSE315534 contributes N_pair_max=3 and N_Q_max=0, yielding combined Ext-E1 N_pair_max=9 (exact one-sided sign-flip p_min = 2^-9 = 0.001953125, 3-candidate Holm p = 0.005859375 < 0.05) and N_Q_max=5, making Level-1 structurally reachable subject to quartet attrition risk and mandatory unknown-zero masking.

---

## 2. GSE225857 4-Level Identity Traceability Chain & Scope Boundary

### Independently Verified vs. Conditional Evidence

- **Independently verified across primary sources**: Clinical patient (P0107..P1231) <-> CNSA donor & sampling date (CNS0502040/042..046, 20190813..20200115) <-> date code (s0107..s1231) <-> physical BD Rhapsody immune cartridge (*_3_4, *_5_7, *_1_2, *_5_6) & Table S4 organ-set counts.
- **Within-cartridge organ assignment scope**: CONDITIONAL_ON_AUTHOR_DEPOSITED_GEO_META_ORGANS: CCL (PT) and LCL (LM) share cartridge *_3_4 (and CNL/LNL/PBL share the normal/blood cartridge). Without parsed and reconciled sampleinfo.csv rows, within-cartridge SampleTagXX -> organ assignments rely on the authors' deposited organs column in GSM7058754/755 meta.txt.gz (a hypothetical within-cartridge tag swap cannot be independently refuted without reconciled sampleinfo.csv or controlled-access CNSA SMK FASTQs).

Primary sources cross-verified (strictly identity/sample/tissue/batch columns only; zero assay/expression measurements decoded):

1. **BioStudies `S-EPMC10275599` (`sciadv.adf5464_sm.pdf`, full text extracted ONLY on clinical table pages `[13, 14, 15]`)**: 6 scRNA-seq clinical patients (P0107, P0115, P0813, P0920, P1125, P1231) with 27 `CD45+` and 10 `CD45-` checkmarks.
2. **Official CNSA `CNP0002540` Public Metadata TSVs (`https://ftp.cngb.org/pub/CNSA/data7/public_info/CNP0002540`)**: `metadata_CNP0002540_sample_Human_sample.tsv` lists 7 donors; `metadata_CNP0002540_experiment.tsv` (93 runs) explicitly prefixes physical cartridges with `Pxxxx_` IDs.
3. **Upstream GitHub `jalon9358/LianLab_CRCLM` (`data_import_and_filter.R`)**: Lists 13 immune cartridges (13/13 matching GEO `GSM7058754` `batch`) and 6 non-immune cartridges (6/6 matching CNSA `experiment.tsv`; GEO `GSM7058755_non_immune_meta` `batch` stores date codes `['s0107', 's0115', 's0813', 's0920', 's1231']` rather than cartridge suffixes), confirms union zero-padding (`L79: gene_insert=setdiff(gene_union,rownames(immune_merge[[i]]))`), and references local `L115: sampleinfo=read.csv("/Users/jalon/Desktop/analysis/wangfei_CRC_sc/sampleinfo.csv")`.
4. **GEO `GSM7058754_immune_meta.txt.gz` (196,473 cells) & `GSM7058755_non_immune_meta.txt.gz` (41,892 cells)**: Binary identity-column scan finds 0 row-level inconsistencies and 0 `sampletag -> (patients, organs, batch)` conflicts across 238,365 cells; 6/6 clinical patients match Table S4 `CD45+` organ sets and 6/6 match Table S4 `CD45-` organ sets.

| Date Code | Classification | Clinical ID (S2–S4) | CNSA Accession & Date | Age / Sex / Hospital | Immune Cartridges (`GSM7058754`) | Immune Organs & Cells | Non-Immune (`GSM7058755`) | Organ Basis | PT–LM Pair | 4-Tissue Quartet |
|---|---|---|---|---|---|---|---|---|---|---|
| `s0107` | **`TRACEABLE_UNIQUE`** | `P0107` | `CNS0502045` (20200107) | 75M / The sixth affiliated hospital of Sun Yat-sen University | `s0107_3_4`, `s0107_5_7` | CCL:6307, CNL:6320, LCL:7791, LNL:7970, PBL:6592 | CCT:1604, LCT:912 | Author GEO meta | Yes | Yes |
| `s0115` | **`TRACEABLE_UNIQUE`** | `P0115` | `CNS0502046` (20200115) | 80M / The sixth affiliated hospital of Sun Yat-sen University | `s0115_3_4`, `s0115_5_7` | CCL:7126, CNL:4827, LCL:10068, LNL:5790, PBL:7437 | CCT:147, LCT:2332 | Author GEO meta | Yes | Yes |
| `s0813` | **`TRACEABLE_UNIQUE`** | `P0813` | `CNS0502040` (20190813) | 58F / The sixth affiliated hospital of Sun Yat-sen University | `s0813_3_4`, `s0813_5_7` | CCL:6317, CNL:5248, LCL:8540, LNL:4423, PBL:3069 | CCT:3091, LCT:4041 | Author GEO meta | Yes | Yes |
| `s0816` | **`UNTRACEABLE_CODE_ONLY`** | `NONE (absent S2–S4)` | `CNS0502041` (20190816) | 47M / Guangzhou first people's hospital | `s0816_2_4` | LCL:5334, LNL:615, PBL:2467 | Absent (0) | Author GEO meta | No | No |
| `s0920` | **`TRACEABLE_UNIQUE`** | `P0920` | `CNS0502042` (20190920) | 64M / The sixth affiliated hospital of Sun Yat-sen University | `s0920_3_4`, `s0920_5_7` | CCL:5825, LCL:8213, LNL:6905, PBL:5286 | CCT:8437, LCT:10466 | Author GEO meta | Yes | No |
| `s1125` | **`TRACEABLE_UNIQUE`** | `P1125` | `CNS0502043` (20191125) | 41F / The sixth affiliated hospital of Sun Yat-sen University | `s1125_1_2`, `s1125_3_4` | CCL:7545, CNL:8172, LCL:7295, LNL:12122 | Absent (0) | Author GEO meta | Yes | Yes |
| `s1231` | **`TRACEABLE_UNIQUE`** | `P1231` | `CNS0502044` (20191231) | 58M / The sixth affiliated hospital of Sun Yat-sen University | `s1231_3_4`, `s1231_5_6` | CCL:6854, CNL:6385, LCL:8230, LNL:7400 | CCT:2177, LCT:8685 | Author GEO meta | Yes | Yes |

### `sampleinfo.csv` & `s0816` Audit Notes

- `sampleinfo.csv` repository presence: `present=False`, `rows_reconciled_all_traceable=False`, by repo: `{"GEO_GSE225857": false, "BioStudies_S-EPMC10275599": false, "GitHub_jalon9358_LianLab_CRCLM": false, "CNSA_CNP0002540_public_info": false}`.
- `s0816` (`CNS0502041`, 47M, Guangzhou First People's Hospital, `liver+PBMC` only) has distinct CNSA accession and `(age, sex)` from all 6 Table S2–S4 patients, is absent from Tables S2–S4 and `GSM7058755_non_immune_meta.txt.gz`, and has 0 PT/NC organs. In `myeloid_cells_analysis.R`, `L58: myeloid.combined=subset(myeloid.combined,subset=patients_organ%in%levels(myeloid.combined$patients_organ)[-c(15,22,29)])` removes numeric positions `[15, 22, 29]`, which correspond to `['LCL_s0816', 'LNL_s0816', 'PBL_s0816']` under alphabetical ordering of the 30 `patients_organ` values (explicit alphabetical re-sorting appears on L60–61).

---

## 3. GSE225857 Raw Per-Library Feature Table Availability

- **Complete raw per-library feature tables publicly available for all traceable cartridges?**: **`False`** (covered `0/12` traceable immune cartridges; any repo file found=`False`).
- **GEO `GSE225857`**: `contains_raw_per_library_scrna_features=False` — non-Visium files checked: `['GSM7058754_immune_counts.txt.gz', 'GSM7058754_immune_meta.txt.gz', 'GSM7058755_non_immune_counts.txt.gz', 'GSM7058755_non_immune_meta.txt.gz']` (plus 54 unpaired Visium files).
- **CNSA `CNP0002540`**: `contains_raw_per_library_scrna_features=False` — `select_control = Controlled` (`2.38 TB`, 93 paired-end FASTQ runs, DAC portal `http://db.cngb.org/data_access/`); `public_info/` lists `['metadata_CNP0002540_experiment.tsv', 'metadata_CNP0002540_sample_Human_sample.tsv', 'metadata_CNP0002540_singlecell.tsv']`, and processed `CSE0000084` lists only post-merge `immune_counts.txt` & `non_immune_counts.txt`.
- **BioStudies `S-EPMC10275599` & GitHub `LianLab_CRCLM`**: PDF/code only (`L79: gene_insert=setdiff(gene_union,rownames(immune_merge[[i]]))`, `L108: immune_object=CreateSeuratObject(RNA_matrix,min.cells = 50)`).
- **M6 Masking Policy**: `CONSERVATIVE_SINGLE_LIBRARY_UNKNOWN_ZERO_MASK_REQUIRED (m_g(b)=0 whenever library-level sum x_cg == 0; per CRLM V2.7 §1.1)`.

---

## 4. Public Download Availability, URLs & Byte Sizes (HEAD-Only Verified)

| Cohort | Role | Publicly Downloadable | Artifact / File | Exact Byte Size | Human Size | Verified URL |
|---|---|---|---|---:|---:|---|
| `GSE315534` | `Ext-E1a` | `True` | `GSE315534_RAW.tar` (15× 10x MTX, 45 files) | 879,063,040 | 0.879 GB | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE315nnn/GSE315534/suppl/GSE315534_RAW.tar |
| `GSE225857` | `Ext-E1b` | `True` | `GSE225857_RAW.tar` (4 scRNA + 54 Visium) | 636,508,160 | 0.637 GB | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225857/suppl/GSE225857_RAW.tar |
| `GSE225857` | `Ext-E1b` | `True` | `GSM7058754_immune_counts.txt.gz` | 224,338,701 | 224.34 MB | https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058754/suppl/GSM7058754_immune_counts.txt.gz |
| `GSE225857` | `Ext-E1b` | `True` | `GSM7058754_immune_meta.txt.gz` | 10,089,020 | 10.09 MB | https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058754/suppl/GSM7058754_immune_meta.txt.gz |
| `GSE225857` | `Ext-E1b` | `True` | `GSM7058755_non_immune_counts.txt.gz` | 90,363,024 | 90.36 MB | https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058755/suppl/GSM7058755_non_immune_counts.txt.gz |
| `GSE225857` | `Ext-E1b` | `True` | `GSM7058755_non_immune_meta.txt.gz` | 1,979,260 | 1.98 MB | https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058755/suppl/GSM7058755_non_immune_meta.txt.gz |
| `E-MTAB-11536` | `Ext-E1c` | `True` | `global.h5ad` | 5,131,003,648 | 5.131 GB | https://cellgeni.cog.sanger.ac.uk/pan-immune/global.h5ad |
| `E-MTAB-11536` | `Ext-E1c` | `True` | `CountAdded_PIP_global_object_for_cellxgene.h5ad` | 10,233,316,828 | 10.233 GB | https://cellgeni.cog.sanger.ac.uk/pan-immune/CountAdded_PIP_global_object_for_cellxgene.h5ad |

- `GSE315534` design verified from GEO (`GSM9430352..GSM9430366`) & `PMC13139463` (`Signal transduction and targeted therapy`, `DOI: 10.1038/s41392-026-02732-2`): 6 treatment-naive patients = 3 CRLM (`P1, P2, P3`, each `NC+PT+LM`) + 3 non-metastatic CRC (`P4, P5, P6`, each `NC+PT`), 0 NL, 0 quartets, `N_pair_max = 3` (`p_min_1s = 0.125` alone).
- `E-MTAB-11536`: 8 gene-expression `.h5ad` files HEAD-verified; 3 additional V(D)J receptor-only `.h5ad` URLs appear in the portal inventory outside gene-expression scope.

---

## 5. Exact Analytical Binomial Quartet Survival Table (`N_Q_max = 5`, `N_pair_max = 6` in GSE225857 / `9` in Ext-E1)

| Single-Tissue Attrition `eta` | Quartet Survival `q = (1 - eta)^4` | `P(n_Q >= 3)` | `P(n_Q >= 3)` (%) | `E[n_Q]` | Pair Survival `(1 - eta)^2` | `E[pairs GSE225857]` | `E[pairs Ext-E1]` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.814506 | 0.952616 | **95.26%** | 4.0725 | 0.9025 | 5.4150 | 8.1225 |
| 0.10 | 0.656100 | 0.774225 | **77.42%** | 3.2805 | 0.8100 | 4.8600 | 7.2900 |
| 0.15 | 0.522006 | 0.541208 | **54.12%** | 2.6100 | 0.7225 | 4.3350 | 6.5025 |
| 0.20 | 0.409600 | 0.334158 | **33.42%** | 2.0480 | 0.6400 | 3.8400 | 5.7600 |
| 0.25 | 0.316406 | 0.185452 | **18.55%** | 1.5820 | 0.5625 | 3.3750 | 5.0625 |

---

## 6. Primary Sources Verified

- `biostudies_epmc10275599_code_zip`: https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/599/S-EPMC10275599/Files/sciadv.adf5464_supplementary_code.zip
- `biostudies_epmc10275599_files`: https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC10275599/files?pageSize=50
- `biostudies_epmc10275599_info`: https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC10275599/info
- `biostudies_epmc10275599_sm_pdf`: https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/599/S-EPMC10275599/Files/sciadv.adf5464_sm.pdf
- `cnsa_cnp0002540_experiment_tsv`: https://ftp.cngb.org/pub/CNSA/data7/public_info/CNP0002540/metadata_CNP0002540_experiment.tsv
- `cnsa_cnp0002540_project`: https://db.cngb.org/cnsa/ajax/project/public_view/?q=CNP0002540
- `cnsa_cnp0002540_public_info_dir`: https://ftp.cngb.org/pub/CNSA/data7/public_info/CNP0002540/
- `cnsa_cnp0002540_sample_tsv`: https://ftp.cngb.org/pub/CNSA/data7/public_info/CNP0002540/metadata_CNP0002540_sample_Human_sample.tsv
- `cnsa_cnp0002540_singlecell_tsv`: https://ftp.cngb.org/pub/CNSA/data7/public_info/CNP0002540/metadata_CNP0002540_singlecell.tsv
- `cnsa_cnp0002540_singlecell_view`: https://db.cngb.org/cnsa/ajax/singlecell_tableview/?q=CNP0002540&draw=1&start=0&length=25
- `cnsa_cnp0003321_project`: https://db.cngb.org/cnsa/ajax/project/public_view/?q=CNP0003321
- `cnsa_cnp0003321_sample_tsv`: https://ftp.cngb.org/pub/CNSA/data7/public_info/CNP0003321/metadata_CNP0003321_sample_Human_sample.tsv
- `emtab11536_b_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/b-cells.h5ad
- `emtab11536_biostudies_files`: https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-11536/files?pageSize=25
- `emtab11536_biostudies_info`: https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-11536/info
- `emtab11536_countadded_b_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/CountAdded_PIP_B_object_for_cellxgene.h5ad
- `emtab11536_countadded_global_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/CountAdded_PIP_global_object_for_cellxgene.h5ad
- `emtab11536_countadded_myeloid_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/CountAdded_PIP_myeloid_object_for_cellxgene.h5ad
- `emtab11536_countadded_t_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/CountAdded_PIP_T_object_for_cellxgene.h5ad
- `emtab11536_global_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/global.h5ad
- `emtab11536_idf`: https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/536/E-MTAB-11536/Files/E-MTAB-11536.idf.txt
- `emtab11536_myeloid_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/myeloid.h5ad
- `emtab11536_portal`: https://www.tissueimmunecellatlas.org/
- `emtab11536_sdrf`: https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/536/E-MTAB-11536/Files/E-MTAB-11536.sdrf.txt
- `emtab11536_t_h5ad`: https://cellgeni.cog.sanger.ac.uk/pan-immune/t-cells.h5ad
- `github_lianlab_data_import`: https://raw.githubusercontent.com/jalon9358/LianLab_CRCLM/main/data_import_and_filter.R
- `github_lianlab_myeloid`: https://raw.githubusercontent.com/jalon9358/LianLab_CRCLM/main/myeloid_cells_analysis.R
- `github_lianlab_read_bd`: https://raw.githubusercontent.com/jalon9358/LianLab_CRCLM/main/functions/read_BDdata.R
- `github_lianlab_repo`: https://api.github.com/repos/jalon9358/LianLab_CRCLM
- `github_lianlab_tree`: https://api.github.com/repos/jalon9358/LianLab_CRCLM/git/trees/main?recursive=1
- `gse225857_filelist`: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225857/suppl/filelist.txt
- `gse225857_gsm_soft`: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225857&targ=gsm&form=text&view=full
- `gse225857_immune_counts`: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058754/suppl/GSM7058754_immune_counts.txt.gz
- `gse225857_immune_meta`: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058754/suppl/GSM7058754_immune_meta.txt.gz
- `gse225857_non_immune_counts`: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058755/suppl/GSM7058755_non_immune_counts.txt.gz
- `gse225857_non_immune_meta`: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7058nnn/GSM7058755/suppl/GSM7058755_non_immune_meta.txt.gz
- `gse225857_raw_tar`: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225857/suppl/GSE225857_RAW.tar
- `gse225857_series_soft`: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225857&targ=self&form=text&view=full
- `gse315534_europepmc`: https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42082451&resultType=core&format=json
- `gse315534_filelist`: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE315nnn/GSE315534/suppl/filelist.txt
- `gse315534_gsm_soft`: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE315534&targ=gsm&form=text&view=full
- `gse315534_raw_tar`: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE315nnn/GSE315534/suppl/GSE315534_RAW.tar
- `gse315534_series_soft`: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE315534&targ=self&form=text&view=full
