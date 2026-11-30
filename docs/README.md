# CRLM V2 项目文档中心（总纲、分部开发详规与审计档案）

本文档目录采用三层结构化组织，将**原始需求基准**、**历史独立审计档案**与**现行零歧义开发规格（主纲 V2.7 + Part 01–06 分部详规）**物理分离，已完成跨模块接口、种子位宽、三值门控逻辑、原表达坐标还原与执行依赖顺序（`M0 → M1–M2 → M4 → M3 → M5 → M6 → M7–M8`）的全量一致性校准。

---

## 1. 结构化文档目录树

```text
docs/
├── README.md                                                     # 本文件：文档总索引与实际执行依赖顺序表
├── source_brief/                                                 # 【只读】原始研究任务与目标基准
│   ├── 说明.md                                                   # 最高科学目标：可复现免疫状态/程序发现与背景检验
│   ├── CRLM实验方案.md                                           # 四组件模型、八维指标与七类对比方法框架
│   └── 预学习内容.txt                                            # 数据集角色脉络与预训练/基线清单
├── v2_plan/                                                      # 【现行权威规格】V2.7 接口与跨 Part 一致性收口版
│   ├── 00_master_specification.md                                # 顶层总纲与跨模块契约 (V2.7-PRE-REVIEW)
│   └── parts/                                                    # 按功能职责拆分的 6 份自包含实施详规
│       ├── part01_m0_infra_isolation_and_identity.md             # Part 01 (M0)：OS隔离、225857前置核验、seed32/64与显式DAG验收
│       ├── part02_m1_m2_ingest_qc_and_lineage_gate.md            # Part 02 (M1–M2)：多源读取、单库掩码、对称质控、三值门控与人数盘点
│       ├── part03_m3_subpop_and_program_spec.md                  # Part 03 (M3，在M4后运行)：三值细亚群、NMF坐标还原、作用域回退与hk200
│       ├── part04_m4_pilot_pairedbgmil_and_baselines.md          # Part 04 (M4，在M2后运行)：单折资源小试→核心三模型→全基线、mmap与model.eval()
│       ├── part05_m5_m6_freeze_external_and_stats.md             # Part 05 (M5–M6)：Dev L-R家族生成器、密码学冻结、双工作点与中性证据树
│       └── part06_m7_m8_mechanism_spatial_and_report.md          # Part 06 (M7–M8)：一致分母L-R、Xenium坐标/去自身/占据代理掩膜与DAG报告
└── audits/                                                       # 【只读归档】设计期独立对抗审计记录
    └── codex_v2_design_rounds/
        ├── round1_audit.md .. round5_audit.md                    # CODEX 五轮数学反例与防泄露核验报告
```

---

## 2. 实际执行调度顺序与显式依赖测试集（`stage_test_dag.yaml`）

> **注意调度次序**：因 `M3` 候选排序需读取 `M4` 锁定的模型基因归因，实际开发与运行次序固定为 **`M0 → M1–M2 → M4 → M3 → M5 → M6 → M7–M8`**，测试运行器按显式依赖集合检查而非按阶段编号数字大小比较。

| 执行步序 | 里程碑与对应 Part | 前置阶段依赖 | 核心交付与放行门禁 | 累计必过真实测试集合 |
|---:|---|---|---|---|
| **1** | **`M0`** · [Part 01](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part01_m0_infra_isolation_and_identity.md) | 无 | OS 挂载/权限隔离；`derive_seed32()`/`derive_seed64()`；三值门控静态 YAML；前置核验 `GSE225857` 身份链与单库表头 | `{1, 16}` |
| **2** | **`M1–M2`** · [Part 02](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part02_m1_m2_ingest_qc_and_lineage_gate.md) | `M0` | `donor_splits.json`；单库未知零置 `m_g=0`；`245` 对称无 `MT-` 质控；三值大谱系门控与真实剩余人数全账本 | `{1, 4, 5, 16}` |
| **3** | **`M4`** · [Part 04](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part04_m4_pilot_pairedbgmil_and_baselines.md) | `M1–M2` | **Tier-0 单代表折资源小试**（实测耗时/内存与 `model.eval()` 确定性）$\to$ **Tier-1 全折核心三模型** $\to$ **Tier-2 双表全基线**（惰性 `mmap` 缓存），锁定外层预测 | `{1..9, 11, 16}` |
| **4** | **`M3`** · [Part 03](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md) | `M1–M2, M4` | 三值逻辑细亚群门控；20 次 `seed32` NMF **乘回 $\sigma_f$ 还原原表达坐标**后五折对齐；作用域交集 `<5` 回退；`hk200` 阶梯构造与 `Dev` 五级损耗实演 | `{1..12, 16}` |
| **5** | **`M5`** · [Part 05](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part05_m5_m6_freeze_external_and_stats.md) | `M3, M4` | 提名 `0–3` 候选（注明 `All_<Lineage>` 含内部细类构成变化可能）；运行 `nominate_lr_family_from_dev()` 冻结 $\le 30$ 条 L–R；训练 `P_M5 = fit(D_all)` 并签发 `FREEZE_LOCK.json` | `{1..14, 16}`（共 15 项全绿） |
| **6** | **`M6`** · [Part 05](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part05_m5_m6_freeze_external_and_stats.md) | `M5` | 有条件开盲外部队列；输出双支路瀑布、`ΔAUROC` 整群 Bootstrap、零点+75%同敏感度双表及中性标签唯一证据等级 | `{1..14, 16}` |
| **7** | **`M7–M8`** · [Part 06](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part06_m7_m8_mechanism_spatial_and_report.md) | `M6` | 显式背景 GSEA/ORA；**无单库回退的一致分母 L–R 主检验**；对齐 `cells.parquet.gz`、排除自身 `r != s` 的 Xenium 占据代理掩膜检验；`verify_v2_integrity.py` 全仓哈希闭环 | `{1..16}`（全部 16 项全绿） |

---

## 3. 本轮跨 Part 接口与一致性修复核对点

1. **`derive_seed32()` vs `derive_seed64()` 与 `model.eval()`** $\rightarrow$ [Part 01 §2.3](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part01_m0_infra_isolation_and_identity.md#L75-L92)、[Part 03 §3](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md#L79-L83)、[Part 04 §3.1](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part04_m4_pilot_pairedbgmil_and_baselines.md#L53-L68)
2. **正负标志物统一三值逻辑（`TRUE / FALSE / UNKNOWN`，杜绝缺测误判阴性）** $\rightarrow$ [Part 02 §2.4](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part02_m1_m2_ingest_qc_and_lineage_gate.md#L64-L74)、[Part 03 §2](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md#L27-L68)
3. **NMF 跨折匹配前乘回 $\sigma_f$ 还原共同 `log1p_cp10k` 原表达坐标** $\rightarrow$ [Part 03 §3](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md#L84-L93)
4. **作用域交集不足 `<5` 固定优先级回退、`hk200` 不足 200 退化处理与 `All_<Lineage>` 解释边界** $\rightarrow$ [Part 03 §2.1, §3, §4.1](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md#L38-L118)
5. **统一调度次序 `M0→M1–M2→M4→M3→M5→M6→M7–M8`、显式测试依赖集与全仓统一亚群枚举名** $\rightarrow$ [总纲 §2.1, §4.1](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md#L101-L160)、[Part 01 §2.4](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part01_m0_infra_isolation_and_identity.md#L94-L106)
6. **`nominate_lr_family_from_dev()` 完整生成规则与主检验剔除单库回退分母** $\rightarrow$ [Part 05 §2.5](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part05_m5_m6_freeze_external_and_stats.md#L48-L59)、[Part 06 §2.2](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part06_m7_m8_mechanism_spatial_and_report.md#L39-L51)
7. **Xenium `cells.parquet.gz` 坐标对齐、排除自身 `r != s`、互斥亚群限制与“细胞占据代理掩膜”准确表述** $\rightarrow$ [Part 06 §2.3](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part06_m7_m8_mechanism_spatial_and_report.md#L53-L73)
8. **`M4` 拆分为三层（单代表折资源小试 → 核心三模型闭环 → 全基线）与按需惰性 `mmap` 缓存** $\rightarrow$ [Part 04 §2, §4](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part04_m4_pilot_pairedbgmil_and_baselines.md#L42-L96)
