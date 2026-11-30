# Part 06（M7–M8）：显式背景通路富集、一致分母细胞通讯、Xenium 占据代理掩膜空间检验与溯源报告详规

> **所属阶段**：`M7–M8`（**执行顺序第 7 步**，在 `M6` 外部评估完成后执行；空间模块在此阶段通过 `Test 15` 并合拢全部 16 项测试）  
> **前置依赖**：[Part 05 (M5–M6)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part05_m5_m6_freeze_external_and_stats.md)  
> **上级总纲**：[00_master_specification.md](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md) §3, §4.1, §4.2  
> **核心目标**：完成显式核基因背景通路富集、**彻底剔除单库回退分母的主家族 LIANA+ 检验**、明确坐标对齐与排除自身邻居的 `GSE335552` Xenium 细胞占据代理掩膜空间检验、可证伪湿实验卡片及 `verify_v2_integrity.py` 全仓哈希闭环。

---

## 1. 模块边界与拟建代码清单

```text
src/crlm_v2/
├── mechanism/
│   ├── pathway_enrichment.py          # 显式 G_gate 背景 GSEA + 超几何 ORA (Hallmark / Reactome / GO:BP)
│   ├── liana_frozen_family.py         # 严格冻结分母 G_lr_denom = hk200 U L U R（缺基因即 NE，禁回退混入主表）
│   ├── xenium_h5_spatial.py           # H5 + cells.parquet.gz 对齐、r!=s 去自身、互斥亚群与占据代理掩膜置换
│   └── wetlab_hypothesis_spec.py      # 结构化可证伪功能实验协议生成器
└── reporting/
    ├── build_tables_and_figures.py    # 100% 由冻结 JSON/CSV 程序化生成图表与统计键值表
    └── verify_v2_integrity.py         # 全仓 DAG SHA-256 重算比对、孤儿文件拦截与 16 项测试终检

scripts/
├── m7_run_mechanism_and_spatial.py
└── m8_verify_and_package_report.py

tests/
└── test_15_xenium_coords_and_proxy_mask.py # 对应总纲 Test 15（M7 必须实跑通过）
```

---

## 2. 四大下游分析与溯源实现详规

### 2.1 显式可测背景的功能通路富集（`pathway_enrichment.py`）
对 `M5` 冻结候选程序的五折原表达坐标合成载荷向量 $\bar{w}_r \in \mathbb{R}^{|\mathcal{G}_{\text{gate}}|}$ 及 `PairedBgMIL (PCA-32)` 基因归因权重，在冻结离线库（`MSigDB Hallmark, Reactome, GO:BP`）上以 **$\mathcal{G}_{\text{gate}}$ 为显式背景集** 执行超几何 ORA 与预排序 GSEA（使用 `make_numpy_rng("fgsea", program_id)` 10,000 次置换），报告 BH `FDR < 0.05` 通路（定性为功能生物学注释层）。

### 2.2 严格一致分母的冻结家族 LIANA+ 细胞通讯（根除回退分母 `100→50` 伪差！）
1. **输入冻结家族**：直接读取 `FREEZE_LOCK.json` 中由 `Part 05` `nominate_lr_family_from_dev()` 生成的 $\mathcal{F}_{\text{LR}}$（$0\text{–}30$ 条；若为空列表则直接输出空家族合规报告）。
2. **主检验严禁单库分母回退**：
   对每条冻结轴 $a = (G_{\text{send}}, G_{\text{recv}}, L, R, \text{dir}_{\text{LR}})$，其**唯一合法主分母清单在 `M5` 已锁死为 $\mathcal{G}_{\text{lr\_denom}}(a) \equiv \mathcal{G}_{\text{hk200}} \cup L \cup R$**。对任意病灶 $(i,t,\ell)$：
   - **状态 1（面板或参考基因缺测 $\implies$ `NE`）**：只要 $\mathcal{G}_{\text{lr\_denom}}(a)$ 中**存在哪怕 1 个基因满足 $m_g(i,t,\ell) = 0$**（包括配受体亚基缺测或 `hk200` 中任一参考基因缺测/未知全零），**主检验直接将该病灶该轴记为 `NE_INCOMPLETE_LR_DENOM`（值 `NaN`），绝对禁止回退至单库 $\mathcal{G}_{\text{gate},b}$ 分母混入主检验**！（防止两侧真实配受体均为 10 计数却因一侧回退分母从 1000 跳至 2000 制造 `100 → 50` 的 50% 伪下降；任何基于单库分母的计算仅允许写入完全隔离的探索性文件 `exploratory_lr_single_lib_fallback.csv`，绝不参与主家族统计）。
   - **状态 2（亚群细胞不足 $\implies$ `NE`）**：$\mathcal{G}_{\text{lr\_denom}}(a)$ 全测，但 $|G_{\text{send}}(i,t,\ell)| < 10$ 或 $|G_{\text{recv}}(i,t,\ell)| < 10$，记 `NE_LOW_SUBPOP`（值 `NaN`）。
   - **状态 3（同分母有效定量）**：全基因 $m_g = 1$ 且双端细胞均 $\ge 10$（且每细胞在 $\mathcal{G}_{\text{lr\_denom}}(a)$ 总和 $>0$），在**完全同一集合 $\mathcal{G}_{\text{lr\_denom}}(a)$** 线性归一化至 $10^4$ 后计算亚群均值与几何平均 $C_{i,t,\ell}(a) = \sqrt{(\min_{g \in L}\bar{x}_{\text{send},g})(\min_{h \in R}\bar{x}_{\text{recv},h})}$（实测零表达得 `0.0`，保留在家族内）。
3. **全家族占位检验**：同组织病灶等权平均得 $\bar{C}_{i,t}(a)$，对完整 $\mathcal{F}_{\text{LR}}$ 执行与 $\text{dir}_{\text{LR}}(a)$ 同向的单侧精确符号翻转检验（附双侧 $p$）与全家族 BH 校正（无非零可评对的不可估轴保留原行并以校正专用 $p=1.0$ 占位；`0` 条通过 `FDR < 0.05` 为合法正式结果）。

### 2.3 `GSE335552` Xenium 坐标对齐、自身排除与细胞占据代理掩膜空间检验（`xenium_h5_spatial.py`）
1. **双文件配对读取与 `cell_id` 对齐**：
   对四份样本（`GSM9815454_tumor1_M242T`、`GSM9815455_tumor2_M131T`、`GSM9815456_tumor3_M397T`、`GSM9815457_AdjNormal_M131N`）：
   - 用 `h5py` 读取 `*_cell_feature_matrix.h5` 中 `feature_type == b"Gene Expression"` 的计数矩阵与 `barcodes`（校验基因数 `462 / 462 / 319 / 462`，交集 `309`）；
   - 用 `pyarrow.parquet` 读取配对的 `*_cells.parquet.gz`，提取微米级质心坐标 `(cell_id, x_centroid, y_centroid)`，**执行严格双射对齐断言 `assert list(h5_cell_ids) == list(parquet_cell_ids)`**（顺序不同但集合相同时按 `cell_id` 精确索引重排，存在缺失 `cell_id` 则直接报错中断）！
2. **实测标志物分区命名**：肝实质标为 `UNESTIMABLE_NO_MARKERS`（`ALB/ASGR1/TTR` 全为 `0/3`）；按 `EPCAM` 与 `ACTA2` 划分 `EPCAM+` 上皮富集区与 `EPCAM- / ACTA2+` 间质富集区，并在正常肝 `M131N` 中显式注明正常胆管上皮天然表达 `EPCAM`。
3. **细胞占据代理掩膜（Cell-Occupancy Proxy Mask）与几何包含规格**：
   - 切片按 $150\,\mu\text{m} \times 150\,\mu\text{m}$ 划分网格图块（局部坐标 $[0, 150]^2\,\mu\text{m}$）。将每个 $15\,\mu\text{m} \times 15\,\mu\text{m}$ 子格是否至少包含 1 个质控合格细胞定义为**“$15\,\mu\text{m}$ 细胞占据代理掩膜”**——**在报告与结论中严格使用该代理掩膜名称，只宣称交换前后满足 $15\,\mu\text{m}$ 粗网格细胞占据支持，绝不越界声称已证明真实组织零微观坏死孔洞**（若未来补入配准 H&E/IMC 组织分割掩膜，可作为升级项接入）。
   - 发送中心限取图块正中央 **$60\,\mu\text{m} \times 60\,\mu\text{m}$ 核心区（$[45, 105]^2\,\mu\text{m}$）** 内的发送细胞 $s \in \mathcal{S}_{\text{int}}$，其 $30\,\mu\text{m}$ 邻域圆盘完全落在图块中央 **$120\,\mu\text{m} \times 120\,\mu\text{m}$ 支撑框（$[15, 135]^2\,\mu\text{m}$）** 内；仅保留支撑框内 $8 \times 8 = 64$ 个 $15\,\mu\text{m}$ 子格细胞占据代理掩膜覆盖率 $= 100\%$ 且接收细胞数 $\ge 5$ 的图块进入交换池。
4. **显式排除自身邻居（`r != s`）与互斥亚群置换规则**：
   - 本模块聚焦**细胞间旁分泌空间共定位（Intercellular Colocalization）**：对内部发送细胞 $s$，其 $30\,\mu\text{m}$ 接收邻域严格定义为**排除自身 `cell_id`** 的接收细胞集合：
     $$\mathcal{N}_{30}(s) = \big\{r \in G_{\text{recv}} : \text{cell\_id}(r) \neq \text{cell\_id}(s) \;\land\; \|x_r - x_s\|_2 \le 30\,\mu\text{m}\big\}$$
     当 $|\mathcal{N}_{30}(s)| > 0$ 时 $R_{30}(s) = \frac{1}{|\mathcal{N}_{30}(s)|}\sum_{r \in \mathcal{N}_{30}(s)} x_{r,R}$，否则 $R_{30}(s) = 0.0$；切片统计量 $T_{\text{sp}} = \frac{1}{|\mathcal{S}_{\text{int}}|}\sum_{s \in \mathcal{S}_{\text{int}}} x_{s,L} R_{30}(s)$（$|\mathcal{S}_{\text{int}}| < 20$ 标 `SLIDE_SPATIAL_NE`）。
   - **重叠亚群处理**：刚性接收图块置换检验（按 `EPCAM+` 比例三分位 × 接收细胞数三分位匹配，同层 $\ge 8$ 块时用 `make_numpy_rng("xenium_perm", slide_id, axis_id)` 跑 $B=1,000$ 次整块置换，报告 `Monte Carlo p = (b+1)/1001` 与全切片 BH）**仅对发送群与接收群严格互斥（$G_{\text{send}} \cap G_{\text{recv}} = \emptyset$，如跨大谱系或同谱系互斥细亚群）的轴执行**！若某待检轴发送群与接收群存在细胞重叠（如同群自分泌/同型互作或 `All_Myeloid` 对 `Macrophage_Core`），不执行接收场独立换块置换，单列 `homotypic_or_nested_descriptive_ring_summary.csv` 仅做排除自身（$0 < d \le 30\,\mu\text{m}$ vs $30 < d \le 100\,\mu\text{m}$）的描述性邻域对比。

### 2.4 可证伪湿实验假设与 `M8` 全仓溯源终检
按原规格输出带明确阴性证伪判据的功能实验方案，并运行 `verify_v2_integrity.py` 与 `crlm-v2 verify-stage --target M7_M8`，确认无孤儿文件、无盘后手工改表、报告数字 100% 源键绑定，且**全部 16 项自动化验收测试 100% 实跑通过**。
