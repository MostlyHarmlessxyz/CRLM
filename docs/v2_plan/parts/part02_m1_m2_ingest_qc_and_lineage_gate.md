# Part 02（M1–M2）：多源数据适配、单库掩码、对称质控、三值谱系门控与真实损耗盘点详规

> **所属阶段**：`M1–M2`（执行顺序第 2 步，`M0` 放行后立即执行）  
> **前置依赖**：[Part 01 (M0)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part01_m0_infra_isolation_and_identity.md)  
> **上级总纲**：[00_master_specification.md](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md) §1.1, §1.2, §4.1  
> **核心目标**：固化开发集患者级分层切分，统一实现单库独立测量掩码、跨组织对称质控、基于三值逻辑（`TRUE / FALSE / UNKNOWN`）的大谱系闭合门控，并精确盘点本套冻结门控后真实剩余的细胞、病灶、完整配对与四组织人数及逐条件损耗账本。

---

## 1. 模块边界与拟建代码清单

```text
src/crlm_v2/
├── io/
│   ├── readers.py                     # 统一四格式只读加载器 (MTX / H5 / CSV.gz+meta / backed H5AD)
│   ├── hgnc_aligner.py                # HGNC 标准符号归一与重复基因精确合并（计数求和 / CP10k 线性求和）
│   └── library_mask.py                # 单库独立测量掩码 m_g(b) 生成器（含合并补零未知零置 m_g=0）
├── splits/
│   └── donor_splitter.py              # 仅读临床表生成 JointDev_5Fold / Dev245_5Fold / LOCO
└── qc/
    ├── kleene_predicates.py           # 三值逻辑谓词引擎 (TRUE / FALSE / UNKNOWN)，共用于 M2 与 M3
    ├── library_qc.py                  # 单物理捕获库对称质控、derive_seed32 Scrublet 与解离热休克评分
    ├── lineage_gate_m2.py             # 静态 G_gate 上的四步三值大谱系门控（含独立 NK 分支）
    └── attrition_auditor.py           # 逐队列×谱系×组织真实剩余量与逐条件拒判损耗统计器

scripts/
├── m1_build_splits_and_qc.py
└── m2_build_lineage_bags_and_audit.py

tests/
├── test_04_library_mask_invariance.py # 对应总纲 Test 4（M1–M2 必须实跑通过）
└── test_05_three_valued_gates.py      # 对应总纲 Test 5（涵盖 M2 与 M3 负标志缺测三值逻辑验证）
```

---

## 2. 确定性输入—处理—输出规格

### 2.1 第一步：仅凭临床元数据固化供体分折（`donor_splitter.py`）
不读任何表达矩阵，解析 `GSE245552`（16 人）与 `GSE164522`（10 人）临床表，建立四级主键 `cohort_id → donor_uid → tissue_type (PT/LM/NC/NL) → lesion_uid → library_uid`，使用 `make_numpy_rng("donor_splits")` 一次性写出 `artifacts/m1/donor_splits.json`（含 `JointDev_5Fold`、`Dev245_5Fold`［显式标注 `Pt18` 所属外折与内折］、`LOCO_245_to_164`、`LOCO_164_to_245`）。

### 2.2 第二步：单物理库 HGNC 对齐与独立测量掩码 $m_g(b)$
将合并矩阵先按元数据拆回最小物理捕获文库 `library_uid`：
1. **HGNC 重复行归并**：整数计数库按行精确相加；`GSE164522` 先恢复线性量 $u_{cr} = \operatorname{expm1}(x_{cr})$ 相加后再供子集重归一化（严禁四舍五入伪造整数 UMI）。
2. **单库独立掩码 $m_g(b) \in \{0, 1\}$**：有可追溯原始单库特征表时 $m_g(b) = \mathbb{I}(g \in \text{raw\_features}(b))$；仅有并集补零合并矩阵且无原始表时，本库总和 $\sum_{c \in b} c_{cg} > 0 \implies m_g(b)=1$，本库全零 $\sum_{c \in b} c_{cg} = 0 \implies m_g(b)=0$（`UNKNOWN_ZERO_MASKED_OUT`）。

### 2.3 第三步：跨组织对称单库质控（`library_qc.py`）
1. **门控轴覆盖初检**：单库实测交集比例 $|\mathcal{G}_{\text{gate}} \cap \{g: m_g(b)=1\}| / |\mathcal{G}_{\text{gate}}| < 0.80$ 时，整库标 `ABSTAIN_GATE_AXIS_LOW_COV`。
2. **对称质控与 32 位种子 `Scrublet`**：
   - **`GSE245552` 全 39 库**：统一在共同 29,569 核基因上执行 `n_genes_nuclear >= 250`、单库双侧 `MAD <= 4.0`、极端 `pct_stress` 剔除，并在单库原始整数计数上运行 `Scrublet(..., random_state=derive_seed32("scrublet", library_uid))`（严格传入 32 位种子；主流程不对正常库单独启用 `pct_mt <= 20%`）。
   - **`GSE164522`**：不跑 `Scrublet`、不造伪 `log_UMI`，执行同口径 `n_genes >= 250`、单库 `MAD <= 4.0` 与极端 `pct_stress` 过滤。
   - 全组织实测 `MT-` 的外部整数计数队列（`M6` 复用）：额外对称执行线性全计数 `pct_counts_mt <= 20.0%`。

### 2.4 第四步：三值逻辑谓词引擎与四步大谱系门控（`kleene_predicates.py`, `lineage_gate_m2.py`）
1. **三值门控谓词公理（共用于 `M2` 大谱系与 `M3` 细亚群，彻底杜绝缺测误判阴性！）**：
   对任意标志物集合 $M$ 及所需最少实测基因数 $k_{\min}(M) = \min(2, |M|)$，记 $M_{\text{obs}}(b) = \{g \in M : m_g(b)=1\}$：
   - 若 $|M_{\text{obs}}(b)| < k_{\min}(M)$：可测状态 `measurable = False`，均值分记 `NaN`，且**无论正向谓词 $\operatorname{Geq}(M, \tau)$ 还是负向排除谓词 $\operatorname{Lt}(M, \tau)$ 一律返回 `UNKNOWN`**（绝不令 $-\infty < \tau$ 返回 `TRUE`！）；
   - 若 $|M_{\text{obs}}(b)| \ge k_{\min}(M)$：在门控归一化输入 $x_c^{\text{gate}}$ 上算算术均值 $S_M(c) \in \mathbb{R}_{\ge 0}$，$\operatorname{Geq}(M, \tau)$ 与 $\operatorname{Lt}(M, \tau)$ 正常返回 `TRUE` 或 `FALSE`。
   - 三值逻辑与运算：`TRUE ∧ UNKNOWN = UNKNOWN`，`FALSE ∧ UNKNOWN = FALSE`。
2. **四步大谱系判定规则**：
   - 八分支定义见总纲 §1.2；$S_{\text{T\_NK}}(c) = \operatorname{nanmax}(S_{\text{T}}(c), S_{\text{NK}}(c))$。若三大目标谱系任一出现 $\operatorname{isnan}(S_\ell)$，整库对该谱系返回 `ABSTAIN_GATE_UNMEASURABLE`。
   - **步 1**：实测有效非 `NaN` 分支中最高分 $< 0.50 \implies$ `low_signal_unassigned`；
   - **步 2**：五大主室 $\{S_{\text{TNK}}^{\text{veto}}, S_{\text{Mye}}, S_{\text{B}}, S_{\text{Epi}}, S_{\text{StrEndo}}\}$ 的实测非 `NaN` 分支中任两项 $\ge 1.00 \implies$ `doublet_veto`；
   - **步 3**：实测有效分支最高类 $k^*(c) \in \{\text{Epi, StrEndo, Mast, Neu}\}$（或 $\operatorname{Geq}(S_{\text{Neu}}, 1.00) == \text{TRUE} \land \operatorname{Lt}(S_{\{\text{HLA-DRA,CD74}\}}, 0.50) == \text{TRUE}$——注意当 `{HLA-DRA,CD74}` 缺测返回 `UNKNOWN` 时不触发该附加规则，仅凭 `argmax` 公平竞争）$\implies$ 剔除；
   - **步 4**：$\ell = k^*(c) \in \{\text{T\_NK, Mye, B}\}$ 唯一计入候选池 $\mathcal{P}_{b,\ell}^{\text{cand}}$，相对其余实测类最高分 $S_{(2)}(c)$（无其余实测类置 `0`）满足 $S_\ell - S_{(2)} \ge 0.25$ 入纯谱系袋 $\mathcal{B}_{b,\ell}$，否则标 `ambiguous_<ell>`；空池时 $u_{b,\ell}=\text{NaN}$，纯袋 $N_b < 50$ 标 `ABSTAIN_LOW_CELL_COUNT`。
3. **四张真实门控留存与排斥诊断表**：按原规格完整输出 `cell_fate_ledger.csv`（条码总和精确守恒）、`lesion_bag_survival.csv`、`donor_pair_quartet_counts.csv`（逐折列出真实门控后七集合人数，不借用原作者标签计数）与 `gate_exclusion_diagnostic.csv`（`164` 作者标签对比隔离存放至 `M4` 锁定后只读诊断）。

---

## 3. `M1–M2` 当期必过测试与放行门禁

- 调用 `crlm-v2 verify-stage --target M1_M2`，确保 `{Test 1, 4, 5, 16}` 100% 实跑通过（其中 `Test 5` 同时验证 `M2` 规则与 `Part 03` 细亚群三值逻辑的两个针对性负标志缺测反例：`NK` 阳性可测但 `CD3` 排除标志缺测、`CD4` 阳性可测但 `FOXP3/IL2RA` 排除标志缺测，均准确返回 `UNKNOWN / SUBPOP_UNMEASURABLE`！）。
