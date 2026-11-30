# Part 05（M5–M6）：`Dev` 通讯家族生成器、密码学冻结、外部有条件确认与统计推断详规

> **所属阶段**：`M5–M6`（**执行顺序第 5–6 步**，在 `M4` 模型评估与 `M3` 程序发现全部完成后运行；满足前置 15 项测试全绿与身份核验条件后方可开盲 `M6`）  
> **前置依赖**：[Part 01 (M0)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part01_m0_infra_isolation_and_identity.md), [Part 03 (M3)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md), [Part 04 (M4)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part04_m4_pilot_pairedbgmil_and_baselines.md)  
> **上级总纲**：[00_master_specification.md](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md) §0.1, §0.2, §2.1, §2.2, §3.1, §4.1  
> **核心目标**：完成 `0–3` 个候选提名、由确定性算法 `nominate_lr_family_from_dev()` 生成待检通讯家族、训练全开发集部署模型 `P_M5 = fit(D_all)` 并签发 `FREEZE_LOCK.json`，随后按严格解释边界执行外部队列评测与中性证据定级。

---

## 1. 模块边界与拟建代码清单

```text
src/crlm_v2/
├── freeze/
│   ├── candidate_nominator.py         # Z_Q(Q_shared) 同谱系择优（0-3项）与面板绑定
│   ├── lr_family_nominator.py         # nominate_lr_family_from_dev() 确定性生成 <=30 条冻结 L-R 轴
│   ├── power_simulator_2d.py          # 二维联合 (D_T, D_N) + 经验/二项损耗仿真功效表
│   └── freeze_lock_builder.py         # 校验 stage_test_dag[M5_FREEZE] 全绿 + 写出 FREEZE_LOCK.json
└── evaluation/
    ├── confirmatory_scorer.py         # 固定分母 G_conf_denom (hk200 U P_p) 与 hk400 敏感性评分
    ├── branched_waterfall.py          # F1 与 F2 物理分叉损耗瀑布统计器
    ├── stats_f1_f2.py                 # 闭区间上尾符号翻转检验、二项符号检验与乘法式 F2
    ├── method_comparisons.py          # C1/C3 ΔAUROC 分层整群Bootstrap + 可交换说明；C2双工作点
    ├── metrics_eight_dims.py          # 八维完整评价表、校准曲线图与效率汇总器
    └── evidence_tree.py               # 严格自上而下 if/elif/else 唯一中性证据定级机

scripts/
├── m5_freeze_models_and_candidates.py
└── m6_unseal_and_evaluate_external.py

tests/
├── test_13_branched_f2_and_tree.py    # 对应总纲 Test 13
└── test_14_boot_c1_meta_c2_route.py   # 对应总纲 Test 14
```

---

## 2. `M5` 密码学冻结硬门禁与 `nominate_lr_family_from_dev()` 完整契约

在写出 `artifacts/m5/FREEZE_LOCK.json` 时，依次执行以下五项不可跳过步骤：

1. **显式依赖集测试校验**：调用 `crlm-v2 verify-stage --target M5_FREEZE`，断言 `{Test 1..14, 16}` 共 15 项测试 100% 真实通过（`0 failed, 0 skipped`）。
2. **候选程序提名与参考分母冻结（`0–3` 项）**：
   - 按 `Part 03` 与总纲 §2.1.2 在每个谱系内至多提名 1 项代表，全研究合计 $M_{\text{cand}} \in \{0, 1, 2, 3\}$（允许 $M_{\text{cand}}=0$ 空家族）；若 `Part 03` 返回 `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES`，则 $M_{\text{cand}}=0$。
   - 对每个候选 $j$ 锁死 $(\ell_j, G_j, P_j, \text{dir}_j)$（其中 $G_j$ 严格使用 `Part 03 §2.2` 标准枚举名）、30 基因权重 $\{\tilde{w}_g^{(j)}\}$、主分母 $\mathcal{G}_{\text{conf\_denom}}^{(j)} = \mathcal{G}_{\text{hk200}} \cup P_j$ 与敏感性分母 $\mathcal{G}_{\text{sens\_denom}}^{(j)} = \mathcal{G}_{\text{hk400}} \cup P_j$，以及 `known_225857_lit_dir: bool`。
3. **全开发集部署模型拟合**：对 `JointDev`（26 人）与 `Dev245`（16 人）调用 `fit(D_all)`，锁死模型权重、`(a_T, c_T)`、零点阈值 `0.0` 及开发 OOF 75% 敏感度阈值 $\tau_{\text{raw,sens75}}$。
4. **二维联合功效与可估性表**：利用 `make_numpy_rng("m5_power")` 跑 10,000 次二元 $(D_T, D_N)$ 仿真并结合 `M0` 身份上限与 `M3` `Dev` 经验损耗率输出功效表。
5. **确定性生成冻结通讯家族 `nominate_lr_family_from_dev()`（`lr_family_nominator.py`）**：
   - **空候选直通**：若 $M_{\text{cand}} = 0$，直接输出空冻结家族 $\mathcal{F}_{\text{LR}} = []$（合法交付，后续 `M7` 不补造任何事后轴）。
   - **候选配对池构建**：读取 `configs/allowed_ontologies.json` 锁定的离线 OmniPath 共识配受体对 $(L, R)$（要求全部亚基 $L \cup R \subseteq \mathcal{G}_{\text{gate}}$）。构造有序细胞群对 $(G_{\text{send}}, G_{\text{recv}})$，要求至少一侧属于本次提名的候选作用域 $\{G_j\}_{j=1}^{M_{\text{cand}}}$、另一侧属于三大主谱系全集 `{All_T_NK, All_Myeloid, All_B_Plasma}`（或另一提名亚群），且**硬性排除 $L \cup R$ 与两侧谱系门控定义基因集 $\text{GateGenes}(\ell_{\text{send}}) \cup \text{GateGenes}(\ell_{\text{recv}})$ 有任何交集的对**（杜绝门控同义反复）。
   - **一致分母下的 `Dev` 筛选规则**：对每条候选轴 $a = (G_{\text{send}}, G_{\text{recv}}, L, R)$，定义其**唯一专属冻结分母清单 $\mathcal{G}_{\text{lr\_denom}}(a) \equiv \mathcal{G}_{\text{hk200}} \cup L \cup R$**。在 `Dev (245 + 164)` 上按该精确分母计算线性 `CP10k` 与病灶几何平均通讯分 $C_{i,t,\ell}(a)$，要求同时满足：
     ① `Dev` 合格样本池内发送端对 $L$ 各亚基、接收端对 $R$ 各亚基的单细胞非零检出率均 $\ge 10\%$；
     ② `Dev` 具备完整四组织有效值（四侧均双端细胞 $\ge 10$ 且 $\mathcal{G}_{\text{lr\_denom}}(a)$ 全测）的患者数 $|Q_{\text{dev}}(a) \cap \text{GSE164522}| \ge 5$；
     ③ `245` 与 `164` 肿瘤配对均值同向且合并非零对同向率 $\ge 70\%$，由此唯一锁定预期方向 $\text{dir}_{\text{LR}}(a) = \operatorname{sign}(\mu_{\text{dev}}(a)) \in \{+1, -1\}$（零均值丢弃），并锁定外部主检验为**与 $\text{dir}_{\text{LR}}(a)$ 同向的单侧精确符号翻转检验**（附报双侧 $p$ 值）；
     ④ `Dev` 四组织满足 $\sum_{Q_{\text{dev}}} D_T^{\text{LR}}(a) > 0$ 且 $\sum_{Q_{\text{dev}}}|D_N^{\text{LR}}(a)| < 0.50 \sum_{Q_{\text{dev}}} D_T^{\text{LR}}(a)$。
   - **超过 30 条时的唯一全序截断**：若通过上述四条门槛的轴数 $= 0$，冻结空家族 $\mathcal{F}_{\text{LR}} = []$；若 $> 30$ 条，先在共同合格的 `GSE164522` 四组织患者集（若不足 5 人则用各自 $Q_{\text{dev}}(a)$）计算 $Z_Q^{\text{LR}}(a)$，按严格全序元组 **`(Z_Q_LR(a), |mu_dev(a)|, -lex_rank(axis_id))`** 降序截取前 **30 条**写入 `FREEZE_LOCK.json`！

---

## 3. `M6` 外部评测、结果解释收紧与中性证据定级

1. **主终点与 `All_<Lineage>` 结果解释边界**：
   - 主终点统一表述为：**“预定义门控群 $G_j$ 内、相对于冻结参考面板 $\mathcal{G}_{\text{conf\_denom}}^{(j)}$ 的平均程序表达分数变化 $\Delta_{\text{State}}^{(j)}$”**。
   - 凡 $G_j \in \{\text{All\_T\_NK}, \text{All\_Myeloid}, \text{All\_B\_Plasma}\}$，其谱系内比例恒为 $1$（$\Delta\text{Prop} \equiv 0$），正文与表注强制附带解释说明：**该大谱系平均程序分变化可能同时反映内部细亚群构成比例改变与细亚群内转录状态改变**，并同步输出各细亚群的比例与内部状态描述分解附表。
2. **身份准入、双支路瀑布与 C1–C3 协议**：
   - 仅纳入 `M0` 核实为 `TRACEABLE_UNIQUE` 的 `GSE225857` 个体记录入主推断（无可核配对则自动关闭双来源 `Level-1`，降为代码级描述与 `315534` 单源评估）；
   - 输出 F1/F2 并行分叉损耗瀑布表；
   - C1/C3 以来源分层供体整群配对 Bootstrap `ΔAUROC` 区间为主（伴随交换检验明确声明条件可交换性更强假设）；C2 并列输出预冻结零点表（`C2-Zero`）与预冻结开发 OOF 75% 同敏感度表（`C2-Sens75`）。
3. **中性无重叠证据定级**：严格执行总纲 §0.2 的五分支 `if / elif / else` 状态机，使用 `DUAL_POSITIVE_NOT_SIGNIFICANT` 与 `F2_BG_CRITERION_NOT_MET` 中性标签并保留独立数值诊断列。
