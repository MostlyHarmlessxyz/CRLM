# CRLM V2.7 开发与防泄露实验总纲（接口与跨 Part 一致性收口版）

> **版本状态**：`V2.7-PRE-REVIEW`（完成 `seed32/seed64`、`model.eval()`、三值门控逻辑、NMF 原表达坐标还原、作用域/参考面板退化分支、`M0→M1–M2→M4→M3→M5→M6→M7–M8` 统一依赖序、L–R 一致分母、Xenium 占据代理掩膜及三层小试修正，待用户审阅确认后正式锁定开工）  
> **基准依据**：[说明.md](file:///home/mostly_harmless/Projects/CRLM/说明.md)（最高科学目标）、[CRLM实验方案.md](file:///home/mostly_harmless/Projects/CRLM/CRLM实验方案.md)（模型与评价主干）、[预学习内容.txt](file:///home/mostly_harmless/Projects/CRLM/预学习内容.txt)（队列与基线脉络）、以及 V1 取证报告 `crlm_leakage_and_hidden_issues_audit.md`。

---

## 第 0 章：顶层科学定位、完备证据定级真值表与静态历史暴露台账

### 0.1 核心科学目标与设计取舍说明
1. **终极科学交付（对齐《说明.md》）**：找出结直肠癌原发灶（PT）与肝转移灶（LM）之间跨患者、跨独立来源可复现的免疫细胞状态与分子程序，在患者层级分别报告**目标亚群在所属谱系内的比例变化（$\Delta\text{Prop}$，次要分解终点）**与**预定义门控群 $G_p$ 内、相对于冻结参考面板 $\mathcal{G}_{\text{conf\_denom}}^{(p)}$ 的平均程序表达分数变化（$\Delta\text{State}$，唯一主外部确认终点；当 $G_p$ 选为大谱系全集 `All_<Lineage>` 时，$\Delta\text{Prop}\equiv 0$，主结果必须注明该平均变化可能同时包含内部细类构成比例变化与细类内部状态变化，并附细类分解描述表）**，检验这些变化在多大程度上超出正常结肠（NC）与正常肝脏（NL）组织背景，围绕候选解析功能通路、细胞通讯与靶向空间邻域关联，并提出**可证伪的湿实验功能假设**（本计算项目不要求完成湿实验）。
2. **分类模型的工具定位**：**患者配对器官背景约束多实例模型（`PairedBgMIL`）**预测“当前组织样本呈现的 CRLM 相关免疫状态”（非预测原发患者未来是否发生肝转移），作为筛选和检验候选免疫信息的中间定量工具，不以分类准确率替代生物学复现。
3. **第三队列角色调整披露**：原始草案拟将 `GSE225857` 作为第三开发来源提供背景约束；鉴于具备四组织采样的公开外部资源极度稀缺，V2.4 将 `GSE225857` 划为冻结后的跨平台外部复核来源，并在主结果解释中明确声明：**开发期（`Dev = GSE245552 + GSE164522`）的完整四组织约束主要来自 `GSE164522`（取样层占 10/11，旧作者髓系 ≥50 细胞下占 5/6）**。

### 0.2 候选级完备互斥证据定级真值表（100% 覆盖零值、全平局、双负与 F2 细分原因）
设 `M5` 冻结提名候选集合为 $\mathcal{H}_{\text{cand}}$，大小 $M_{\text{cand}} \in \{0, 1, 2, 3\}$。若 $M_{\text{cand}} = 0$，直接交付空确认家族。当 $M_{\text{cand}} \ge 1$ 时，**先对完整提名家族全部 $M_{\text{cand}}$ 项统一执行 F1 Holm–Bonferroni 校正（凡 F1 无非零可评对即 $m=0$ 的不可估候选，保留其在家族内的位置并赋校正输入 $p=1.0$，绝不删减家族分母！）**，再对每个具体候选 $j = (\ell_j, G_j, P_j, \text{dir}_j)$ 按其在两独立外部来源 $s \in \{1:\text{GSE315534},\ 2:\text{可追溯 GSE225857}\}$ 上的**跨来源冻结主分 $\Delta_{\text{State}}^{(j)}$** 依下述完备互斥规则赋予唯一外部确认等级（另设独立列 `aux_support` 记录 `Dev / Ext-E2 / Ext-E3` 发现或历史/局部空间支持；若方向与 `225857` 原文报道一致，强制追加后缀 `[KNOWN_225857_LIT_DIR]`）：

记来源 $s \in \{1, 2\}$ 中满足全部冻结测量条件（见第 2.1 节）的完整肿瘤配对患者数为 $n_{\text{pair},s} \ge 0$，其中非平局对数（$|\Delta_i| \ge 10^{-12}$）为 $m_s \le n_{\text{pair},s}$，在全部 $n_{\text{pair},s}$ 位合格配对患者（含平局 $\Delta_i = 0$）上的观察均值为 $\mu_s$（当 $n_{\text{pair},s}=0$ 时记 `NA`）；记与 F1 平局筛选完全独立的外部可核完整四组织人数为 $n_{Q,\text{ext}}^{(j)}$。每项候选同时记录正交状态列 `(f1_holm_p, f2_status, f2_fail_reason)`，并按以下**严格自上而下 `if / elif / else` 顺序命中唯一一个主等级**（零分支重叠）：
1. **`if` 外部四组织可估（$n_{Q,\text{ext}}^{(j)} \ge 3$）且 `F2` 未通过**（最优先背景否决，即使肿瘤全平局亦唯一命中本支；保留具体失败字段）：
   - 若 $\sum_{i \in Q_{\text{ext}}} D_{T,i}^{(j)} \le 0$ 或 $\operatorname{median}_{i \in Q_{\text{ext}}}(D_{T,i}^{(j)}) \le 0 \implies$ **`Level-4c [F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q]`**；
   - 否则 $\implies$ **`Level-4d [F2_BG_CRITERION_NOT_MET]`**（注：不越界标为“背景占主导”，因如 $D_T=1, D_N=0.6$ 时虽未过 $<0.50$ 门槛但背景仍小于肿瘤变化）。
2. **`elif` 无外部可评肿瘤配对（$n_{\text{pair},1} = 0 \land n_{\text{pair},2} = 0$）**：$\implies$ **`Level-4a [EXTERNAL_NO_ELIGIBLE_PAIRS]`**。
3. **`elif` 有实测肿瘤配对但全部平局（$m_1 + m_2 = 0$）**：$\implies$ **`Level-4b [EXTERNAL_ALL_TIES_ZERO_SHIFT]`**。
4. **`elif` 双来源均有实测肿瘤配对（$n_{\text{pair},1} \ge 1 \land n_{\text{pair},2} \ge 1$，含其中一源全平局 $\mu_s=0$ 情形）**：
   - 若 $\mu_1 > 0 \land \mu_2 > 0$（双来源观察均值均严格为正）：
     - F1 完整家族 Holm $p < 0.05$ **且** $n_{Q,\text{ext}}^{(j)} \ge 3$（此时必已过 `F2_PASS`） $\implies$ **`Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]`**（严格表述为：“两来源观察同向、患者等权合并检验通过，且在该批可核四组织患者中肿瘤变化满足预定背景幅度门槛”）；
     - F1 完整家族 Holm $p < 0.05$ **且** $n_{Q,\text{ext}}^{(j)} < 3$（`F2_NE`） $\implies$ **`Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]`**；
     - F1 完整家族 Holm $p \ge 0.05$ $\implies$ **`Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]`**（注：不归因为“功效不足”，因 $p \ge 0.05$ 亦可能源于真实效应微弱或不存在）；
   - 若 $\mu_1 \le 0 \land \mu_2 \le 0$ $\implies$ **`Level-4e [DUAL_SOURCE_REVERSED_OR_NONPOSITIVE]`**；
   - 否则（一正一非正，含一源正一源平局 $\mu=0$） $\implies$ **`Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]`**。
5. **`else`（严格对应恰有一源 $s$ 满足 $n_{\text{pair},s} \ge 1, m_s \ge 1$ 且另一源 $n_{\text{pair},3-s} = 0$，例如 `225857` 无可核临床映射导致双来源最高等级关闭）**：
   - 若 $\mu_s > 0 \implies$ **`Level-2c [SINGLE_SOURCE_POSITIVE_ONLY]`**；
   - 否则（$\mu_s \le 0$） $\implies$ **`Level-4g [SINGLE_SOURCE_REVERSED_OR_NONPOSITIVE]`**。

### 0.3 静态历史暴露台账与九队列物理契约
在 `M0` 将全部既往访问与文献方向固化为静态文件 `configs/static_exposure_ledger.json`（登记 `V(D)J` 屏蔽、`HSP` 审计与对称背景损失为 `V1-Postmortem-Informed Design Choices`；登记 `225857` 原文已知 `SPP1+` 髓系、`CXCL13+` T 细胞方向；`M0–M8` 零访问 `git main` 与 `~/.cache/crlm*`）：
1. **`GSE245552`（`Dev-D1`）**：**10x 5′ v2**，39 单库 MTX 原始整数 UMI（肿瘤固定 29,569 核基因缺全部 13 个 `MT-`；正常 29,922 基因）；16 人 = 16 PT 库（15 人）、17 LM 库（14 人）、13 对肿瘤配对（7 直肠原发，治疗未知；`Pt08` 2PT+2LM，`Pt16` 仅 LM）、5 人含正常（4 NC, 2 NL；11 人纯肿瘤）、**仅 `Pt18` 1 人四组织**。V1 全量已读；标 `NOT_IN_CONFIG_CELL_OVERLAP_UNPROVEN`；与 `178` 做临床表人口学比对及剔除敏感性。
2. **`GSE164522`（`Dev-D2`）**：10x 5′ `CD45+` 稠密 `CSV.gz` + metadata，连续 `ln(1+CP10k)`（24,662 基因）；10 人四组织（原始 `sample` 层 **PT/LM/NC/NL = 10/11/10/11**，`patient09` 含 2LM+2NL；剔除 PBMC/LN）；旧作者标签 ≥50 细胞下 T/NK、髓系、B/浆配对数 **10/8/10**、四组织数 **10/5/10**。V1 全量已读；标 `POTENTIAL_PRETRAINING_OVERLAP`。
3. **`GSE315534`（`Ext-E1a`）**：10x 整数 UMI，15 单库 MTX（~0.88 GB）；6 人全未新辅助放化疗 = **3 CRLM（3 PT + 3 LM + 3 NC，上限 3 对，单侧最小 $p=0.125$）** + **3 非转移 CRC（3 PT + 3 NC）**，无 NL/四组织。V1 仅读条码数与 1 矩阵头，未读表达；标 `POST_CUTOFF_PUBLIC_NOT_IN_CONFIG`；主 Task A 严格限 **3 CRLM PT vs 3 LM**，非转移 3 PT 单列迁移特异度。
4. **`GSE225857`（`Ext-E1b`）**：BD Rhapsody WTA + 7 AbSeq，合并文本 `GSM7058754/755`（~0.64 GB；6 张非配对 Visium 绝不并入）；补表 S2–S4 列 6 位化疗患者，**`P0920` 无 NC**；作者代码分免疫/非免疫库按基因并集补零合并，条码映射缺 `sampleinfo.csv`（7 日期码，`0816` 仅 LM/NL/血）。**取样上限：至多 6 对肿瘤、5 例四组织**。V1 已读计数前几行、元数据及原文方向；仅能确证临床个体-取样事件-样本码可追溯关系的记录入主配对推断，否则全队列按日期码做代码级描述复核。
5. **`E-MTAB-11536`（`Ext-E1c`）**：`global.h5ad`（**5.13 GB**）及 `CountAdded` 原始整数计数；12 逝世供体（7 肝 `LV`；真结肠 `CL` 仅 `A29` 1 人［髓系 10/11 细胞］，盲肠 `CA` 4 人［髓系 0–7 细胞］；≥50 细胞肝-肠髓系与 B/浆配对均为 **0**）。V1 已读 6 MB `obs`，未读 `X`；已入 CELLxGENE 与 `CellTypist`（禁作先验与注释真值）；锁定 `unstimulated` 原始计数转 `log1p_cp10k`，分列 `LV / CL / CA` 正常判阳率。
6. **`GSE178318`（`Ext-E2a`）**：10x 合并 MTX，6 对同步 PT–LM（3 未治疗 + 3 化疗），无正常组织；V1 全量已读，历史复核（单列 3+3 描述与 6 对合并）。
7. **`GSE203608`（`Ext-E2b`）**：锁定第一版 `126,014` 行注释中的体内 `SampleType ∈ {Colon,Tumor,Liver,LiverMet}` **59,661 细胞（15 人、24 患者×组织、4 对 MSS PT–LM、1 例四组织 `09`［NC 仅 11 髓系］）**，弃用第二版扩充的 `20,974` 培养/NA 行，单列含/不含冲突患者 `49` 敏感性；V1 已读，历史复核。
8. **`GSE298084`（`Ext-E2c`）**：10x 5′ `CD45+`，**3 对围瘤结肠 vs 围瘤肝**（剔除 2 PBMC 库，治疗未知）；V1 已读，仅作围瘤边界方向探索。
9. **`GSE335552`（`Ext-E3`）**：Xenium 4 张 `.h5` = **3 位患者**（`M242T [462], M131T [462], M397T [319], M131N [462]`，交集 **309**；`ALB/ASGR1/TTR` 全为 **0/3**）；仅 `M131` 1 人有肿瘤-正常配对，无 PT；仅在 `M7` 做实测标志物支持的切片内局部空间关联。

---

## 第 1 章：物理防火墙、单库未知零掩码、折内入袋与唯一算子 `fit(T)`

### 1.1 系统级挂载隔离、前置身份核验允许边界与保守未知零掩码
1. **操作系统级无挂载读隔离 + `guarded_open()` 双层防线**：由于纯 Python `guarded_open()` 无法拦截 C/HDF5 扩展库或子进程直读文件，`M1–M5` 训练与发现工作进程必须运行在操作系统级只读沙箱/命名空间包装器（`bwrap` 只绑定挂载 `Dev`、代码与静态资源目录，在内核视图下完全不挂载 `data/raw/vault_external/`；无 `bwrap` 权限时强制校验外部目录对分析运行态无读权限）内，保留 `guarded_open()` 用于内部审计日志与路径防误用检查。
   - **`M0` 外部元数据前置核验的严格允许边界**：鉴于 `GSE315534` 仅有 3 对肿瘤配对（单侧极限 $p_{\min}=2^{-3}=0.125$），若 `GSE225857` 无法建立个体映射则双来源 F1 显著性与外部四组织 F2 均结构性不可达；同时在 $N_Q \le 5$、单组织损耗率 $\eta=20\%$ 下 $P(n_Q \ge 3) = \sum_{k=3}^5 \binom{5}{k}(0.8^4)^k(1-0.8^4)^{5-k} = 33.42\%$。因此允许且要求在 **`M0` 专门执行一次不触碰任何基因表达值与候选差值的元数据及文件可获得性核验**：① 核验 `GSE225857`“临床患者—取样事件—样本码—物理文库”映射链证据；② 核验原始单库特征表是否可从 GEO/BioStudies/CNSA 获取；③ 输出可追溯肿瘤配对与四组织人数上限及解析二项损耗上限表；④ 若映射不可达，在 `M0` 即确立补资料或接受最高 `Level-2` 降级的执行路线。
2. **单库完全独立且保守处理未知零的测量掩码 $m_g(b) \in \{0, 1\}$**：
   对任意单个物理捕获文库 $b$，$m_g(b)$ **仅由可追溯的单库自身信息决定，绝不参考任何其他测试文库**：
   - 若存在可追溯的原始单库特征表（如 `10x MTX features.tsv.gz`、单库 `.h5` 或固定稠密矩阵全表 `GSE164522`）：$m_g(b) = \mathbb{I}(g \in \text{raw\_library\_feature\_list}(b))$；
   - 若仅有上游按各库基因并集补零后的合并矩阵（如 `GSE225857 GSM7058754`）且 `M6` 溯源无原始单库特征表：**本库总计数 $\sum_{c \in b} x_{cg} > 0 \implies m_g(b) = 1$（确证检出）；本库全零 $\sum_{c \in b} x_{cg} = 0$ 则测量状态不可证，在确认性程序评分与主模型推理中一律按未知保守置 `m_g(b) = 0`（`UNKNOWN_ZERO_MASKED_OUT`）**！（彻底阻断原库缺行补零基因以虚假 `0` 表达混入权重分母制造 `1.20` 伪差的路径；另附一张假定合并表头基因均已测的探索性敏感性表，但不参与 `Level-1` 评定）。单独推理单库 $b$ 与拼批推理多库，结果逐比特恒定。

### 1.2 固定门控归一化轴与逐折入袋不变性（彻底闭环 `验收项 3`）
1. **先凭临床表固化分折（`M1` 第一步）**：不读任何表达矩阵，生成 `donor_splits.json`（`JointDev_5Fold`［26 人，取样层每训练折 $\ge 8$ 四组织、$\ge 18$ 肿瘤对］、`Dev245_5Fold`［16 人，含唯一四组织 `Pt18` 留出情形］、`LOCO`［`245→164` 与 `164→245`］）。
2. **`M2` 逐细胞门控的固定独立归一化轴与完备函数（消除门控依赖训练折基因轴的隐患）**：
   - **独立固定门控轴 $\mathcal{G}_{\text{gate}}$**：在 `M0` 静态冻结一份由 `10x GRCh38` 与 `BD WTA` 共有核心管家及免疫/非免疫参考核基因组成的固定门控分母清单 $\mathcal{G}_{\text{gate}}$（不含全部 13 个 `MT-` 基因及 `245` 肿瘤缺失的那 353 个基因，约 18,000 个核基因，静态 SHA-256 锁定）。计算 `M2` 门控输入时，单细胞 $c$ 仅在单库实测子集 $\mathcal{G}_{\text{gate}} \cap \{g: m_g(b)=1\}$ 上计算门控专用 `log1p_cp10k`（要求单库实测交集比例 $|\mathcal{G}_{\text{gate}} \cap \{g: m_g(b)=1\}| / |\mathcal{G}_{\text{gate}}| \ge 0.80$，否则整库判 `ABSTAIN_GATE_AXIS_LOW_COV`）。因此，**任一文库的 `M2` 质控与谱系袋完全由该单库自身与静态 `M0` 配置决定，与任何其他供体或训练折划分 100% 物理无关**！（且对 `245` 全部 39 个肿瘤与正常文库统一执行无 `MT-` 对称主质控；`164` 禁用 `Scrublet` 与伪 `log_UMI`）。
   - **完备四步门控函数**（`M0` 静态锁定，禁止凭 `164` 作者标签回调）：
     对标志物集 $M$，记 $M_{\text{obs}}(b) = \{g \in M : m_g(b)=1\}$；采用**三值门控逻辑**（$|M_{\text{obs}}(b)| < \min(2,|M|)$ 时置 $S_M(c) = \text{NaN}$，其上任何大于或小于不等式均返回 `UNKNOWN` 而非 `TRUE/FALSE`，杜绝负标志缺测被误判为阴性！）。定义 $S_{\text{T}} = S_{\{\text{CD3D,CD3E,CD3G,TRAC,CD2}\}}$，$S_{\text{NK}} = S_{\{\text{KLRD1,KLRF1,NCAM1,GNLY,NKG7,PRF1}\}}$，$S_{\text{T\_NK}} = \operatorname{nanmax}(S_{\text{T}}, S_{\text{NK}})$，$S_{\text{Mye}} = S_{\{\text{LYZ,CSF1R,C1QA,C1QB,AIF1,HLA-DRA,CD68,FCER1A}\}}$，$S_{\text{B}} = S_{\{\text{CD79A,MS4A1,CD19,MZB1,JCHAIN,TNFRSF17}\}}$；排除类 $S_{\text{Mast}} = S_{\{\text{TPSAB1,TPSB2,CPA3,MS4A2}\}}$，$S_{\text{Neu}} = S_{\{\text{CSF3R,FCGR3B,CXCR2,CMTM2}\}}$，$S_{\text{Epi}} = S_{\{\text{EPCAM,KRT8,KRT18,KRT19}\}}$，$S_{\text{StrEndo}} = S_{\{\text{COL1A1,COL1A2,DCN,PECAM1,VWF,CLDN5}\}}$。记七类 $\mathcal{C}_7 = \{\text{T\_NK, Mye, B, Mast, Neu, Epi, StrEndo}\}$；若目标谱系 $\ell$ 满足 $\operatorname{isnan}(S_\ell)$，返回 `ABSTAIN_GATE_UNMEASURABLE`。
     ① 实测有效类中最高分 $< 0.50 \implies$ `low_signal_unassigned`；
     ② 令 $S_{\text{TNK}}^{\text{veto}} = \operatorname{nanmax}(S_{\text{T}}, S_{\{\text{KLRD1,KLRF1,NCAM1,GNLY}\}})$，在五大主室 $\{S_{\text{TNK}}^{\text{veto}}, S_{\text{Mye}}, S_{\text{B}}, S_{\text{Epi}}, S_{\text{StrEndo}}\}$ 的实测非 `NaN` 项中任两项同时 $\ge 1.00 \implies$ `doublet_veto`（覆盖 NK–B、NK–Mye 等全部双阳组合）；
     ③ 实测有效类中最高类 $k^*(c) = \arg\max_{k \in \mathcal{C}_7^{\text{obs}}} S_k(c)$（并列序 `Epi > StrEndo > Mast > Neu > T_NK > Mye > B`）落入四排除类（或 `S_Neu >= 1.00` **且 `{HLA-DRA,CD74}` 满 2 基因可测**且均值 `< 0.50`）$\implies$ 剔除；
     ④ $\ell = k^*(c) \in \{\text{T\_NK, Mye, B}\}$ 唯一归入候选池 $\mathcal{P}_{b,\ell}^{\text{cand}}$，其余实测有效类最高分为 $S_{(2)}(c)$（其余均 `NaN` 时置 $0$）：$S_\ell(c) - S_{(2)}(c) \ge 0.25$ 入纯谱系袋 $\mathcal{B}_{b,\ell}$，否则记 `ambiguous_<ell>`；当 $|\mathcal{P}_{b,\ell}^{\text{cand}}|=0$ 时置 $u_{b,\ell}=\text{NaN}$ 并触发低细胞数（$<50$）拒判。

### 1.3 唯一训练算子 `fit(T)` 的完整自包含规格（内折级特征隔离与逐内折双类核验）
`M4` 外层验证 `P_{-f} = fit(D_{-f})`（在未见的 $D_f$ 上单次评测）与 `M5` 全集冻结 `P_M5 = fit(D_all)` 调用**完全同一函数 `fit(T)`**：
1. **先划内层折 $V_k$、再在每个 $T \setminus V_k$ 内独立拟合训练轴与可估性核验（根除验证库特征表回流！）**：
   - 第一步：将 $T$ 按确定性分层规则切分为 $K=5$ 个内层供体折 $\{V_1, \dots, V_5\}$。
   - 第二步：**对每个内层折 $k \in \{1..5\}$，仅使用内层训练子集 $T_k = T \setminus V_k$ 内的文库静态实测基因取交集得到该成员专属训练特征轴 $\mathcal{G}_{\text{tr}}(T_k)$**（不含 `MT-`、`RPS/RPL`、`HBA/HBB` 及 `IGHV/IGKV/IGLV/TRAV/TRBV/TRDV/TRGV`），在 $\mathcal{G}_{\text{tr}}(T_k)$ 上计算模型输入 `log1p_cp10k`、选 512 HVG 并拟合标准化与 `PCA-32`！（内层留出集 $V_k$ 的特征表绝不参与 $\mathcal{G}_{\text{tr}}(T_k)$ 计算）。
   - **逐内折与 OOF 双类可估硬门禁**：检查**全部 5 个内层训练集 $T_k$（$k=1..5$）各自内部均同时包含 $\ge 1$ 个合格 `PT`（$y=0$）病灶袋和 $\ge 1$ 个合格 `LM`（$y=1$）病灶袋，且合并生成的内层 OOF 肿瘤病灶集合 $\mathcal{B}_{T,\text{tum}}^{\text{oof}}$ 亦同时包含正负两类**；只要任一内层折退化为单类（如 5 人中仅 1 人有 LM）或 OOF 单类，立即返回 `MODEL_NE_DEGENERATE_INNER_OR_OOF`！
2. **`scGPT` 全确定性分箱、`model.eval()` 与十二元组缓存身份**：上游 `scGPT` 的 `_digitize()` 调用全局 `np.random.rand()` 随机打破重复分位边界。V2.7 统一区分 64 位种子 `derive_seed64()`（供 `PCG64` 生成器使用）与 32 位无符号种子 `derive_seed32() ∈ [0, 2^{32}-1]`（专供 `scikit-learn / Scrublet / K-Medoids / XGBoost` 整数 `random_state`），替换分箱随机源为逐细胞独立 `PCG64(derive_seed64("digitize", cohort, library_uid, barcode, train_axis_k_sha))`；**编码与评估入口强制同时执行 `model.eval()`、`model.requires_grad_(False)`、`torch.inference_mode()`、`float32` 与 `allow_tf32=False`**；缓存身份锁定十二元组 `sha256(ckpt_sha, vocab_sha, train_gene_axis_k_sha, nonzero_only_true, nbins_51, digitize_impl_v1, digitize_cell_seed, max_seq_len_1199, truncate_seed, cls_pooling, backend_precision_id, cell_expr_sha)`（离散掩码/分箱逐位精确一致，跨后端 FP32 容差 `max_abs_diff < 1e-5`）。
3. **单折内部零分母安全的显式总目标函数**（在 $T_k = T \setminus V_k$ 上，每步整折全供体前向，固定余弦退火 $S=200$ 步，门控注意力瓶颈 $M=32$，归一化防坍缩熵项 $\mathcal{R}_{\text{ent}}(a_b) = 1 + \frac{1}{\ln n_b}\sum_{c=1}^{n_b} a_{b,c}\ln\max(a_{b,c}, 10^{-12})$ 当 $n_b \ge 2$ 否则 $0$，$\lambda_{\text{ent}}=0.05$）：
   记当前内层训练子集 $T_k$ 实存七集合为 $\mathcal{D}_{\text{tum}}, \mathcal{P}_{\text{tum}}, \mathcal{P}_{\text{norm}}, \mathcal{C}_{\text{norm}} = \{c: |\mathcal{D}_{c,\text{NC}}|>0 \land |\mathcal{D}_{c,\text{NL}}|>0\}, \mathcal{D}_{\text{NC}}, \mathcal{D}_{\text{NL}}, \mathcal{Q}_{\text{tr}}$（全训练袋集为 $\mathcal{B}_{\text{tr}}$），定义 $\operatorname{SafeMean}(S, g) = \frac{1}{|S|}\sum_{u \in S} g(u)$（$|S|>0$）否则 `0.0`：
   - $\mathcal{L}_{\text{cls}} = \operatorname{SafeMean}\!\big(\mathcal{D}_{\text{tum}},\, i \mapsto \frac{1}{|T_i|}\sum_{t \in T_i}\frac{1}{|\mathcal{L}_{i,t}|}\sum_{\ell \in \mathcal{L}_{i,t}} \operatorname{BCEWithLogits}(s_{i,t,\ell}, y_t)\big)$（与 Task A 病灶权重 $w_{i,t,\ell} = \frac{1}{|\mathcal{D}_{\text{tum}}||T_i||\mathcal{L}_{i,t}|}$ 严格同层）；
   - $\mathcal{L}_{\text{pair}} = \operatorname{SafeMean}\!\big(\mathcal{P}_{\text{tum}},\, i \mapsto \operatorname{softplus}(1.0 - (\bar{s}_{i,\text{LM}} - \bar{s}_{i,\text{PT}}))\big)$（$\bar{s}_{i,t}$ 为同组织病灶原始分等权均值）；
   - $\mathcal{L}_{\text{bg-shift}} = \operatorname{SafeMean}\!\big(\mathcal{P}_{\text{norm}},\, i \mapsto (\bar{s}_{i,\text{NL}} - \bar{s}_{i,\text{NC}})^2\big) + \operatorname{SafeMean}\!\big(\mathcal{C}_{\text{norm}},\, c \mapsto (\mu_{c,\text{NL}}^{\text{tr}} - \mu_{c,\text{NC}}^{\text{tr}})^2\big)$；
   - **病灶级单双器官兼容正常铰链项**：令 $\phi_{\text{norm}}(i, t) = \frac{1}{|\mathcal{L}_{i,t}|}\sum_{\ell \in \mathcal{L}_{i,t}} \operatorname{softplus}(s_{i,t,\ell} + 0.5)$，当 $\mathcal{D}_{\text{NC}}, \mathcal{D}_{\text{NL}}$ 均非空时取 $\frac{1}{2}[\operatorname{SafeMean}(\mathcal{D}_{\text{NC}}, \phi_{\text{norm}}) + \operatorname{SafeMean}(\mathcal{D}_{\text{NL}}, \phi_{\text{norm}})]$，仅一侧非空时取该侧 `SafeMean`（权重 `1.0`），双空取 `0.0`；
   - $\mathcal{L}_{\text{bg-excess}} = \operatorname{SafeMean}\!\big(\mathcal{Q}_{\text{tr}},\, i \mapsto \operatorname{softplus}(0.5 - D_{T,i} + |D_{N,i}|)\big)$；
   - **显式总训练损失**：$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + \lambda_{\text{pair}}\mathcal{L}_{\text{pair}} + \lambda_{\text{shift}}\mathcal{L}_{\text{bg-shift}} + \lambda_{\text{hinge}}\mathcal{L}_{\text{bg-hinge}} + \lambda_{\text{excess}}\mathcal{L}_{\text{bg-excess}} + \lambda_{\text{ent}}\operatorname{SafeMean}(\mathcal{B}_{\text{tr}}, \mathcal{R}_{\text{ent}}) + \lambda_{\ell_2}\|\theta\|_2^2$。
4. **先筛敏感度可行域的超参全序择优与同分布 Platt 拟合**：
   - 在 32 组网格 $\Gamma = \{0.25,0.50\}^3 \times \{0.0,0.25\} \times \{10^{-3},10^{-2}\}$ 上收集内层单模型 OOF 分 $s_\gamma^{\text{oof}}(b) = h_{k(b),\gamma}(b)$。先筛可行集 $\Gamma_{\text{feas}} = \{\gamma \in \Gamma : \operatorname{Sens}_{\text{LM}}^{\text{oof}}(\gamma; s \ge 0) \ge 0.50\}$（若为空则标告警并取最大敏感度子集），在其上最小化 $J(\gamma) = \mathcal{L}_{\text{cls}}^{\text{oof}} + 0.25\mathcal{L}_{\text{pair}}^{\text{oof}} + 0.25\mathcal{L}_{\text{bg-shift}}^{\text{oof}} + 0.25\operatorname{PosRate}_{\text{norm}}^{\text{oof}}(s \ge 0)$；在 $\Gamma_{\text{tie}} = \{\gamma : J(\gamma) \le J_{\min} + 10^{-9}\}$ 内按 `(-lambda_l2, lambda_excess, lambda_hinge, lambda_shift, lambda_pair)` 字典序唯一选定 $\gamma^*$。
   - 在非空双类肿瘤内层 OOF 病灶行 $\mathcal{B}_{T,\text{tum}}$ 上（由第 1 步保证必含正负两类，加权阳性率 $\bar{y}_{T,\text{wt}} = \sum_{b \in \mathcal{B}_{T,\text{tum}}} w_b y_b \in (0, 1)$ 严格良定义），最小化 $\sum_{b \in \mathcal{B}_{T,\text{tum}}} w_b \operatorname{BCE}(a s_{\gamma^*}^{\text{oof}}(b) + c, y_b) + 10^{-3}((a-1)^2 + c^2)$（$a \in [0.05, 20.0], c \in [-10, 10]$；若 $\operatorname{sd}(s^{\text{oof}}) < 10^{-8}$ 回退 $a=0, c=\operatorname{logit}(\bar{y}_{T,\text{wt}})$）得共享 $(a_T, c_T)$。
5. **完整继承的部署预测式与同工作点消融**：
   对新病灶袋 $x$，要求全部 5 个折成员同时满足覆盖门槛（`PCA-32`: $r_{\text{cov},k} \ge 0.95 \land \sigma_{\min}(V_{k,O}^\top V_{k,O}) \ge 0.50$，全测走 $V_k^\top z$，缺测走 $A_{k,O} = (V_{k,O}^\top V_{k,O} + 10^{-3}I_{32})^{-1}V_{k,O}^\top$ 且基因归因用 $A_{k,O}^\top W_{\text{proj}}^\top \beta$；`scGPT-512`: 实测交集词表基因 $\ge 8,000$ 且占训练折有效词表 $\ge 0.80$），任一成员不达标则整袋拒判。达标时**完整输出三项**：
   $$\bar{s}_T(x) = \frac{1}{5}\sum_{k=1}^5 h_{k,\gamma^*}(x), \qquad p_T(x) = \frac{1}{5}\sum_{k=1}^5 \sigma\!\big(a_T h_{k,\gamma^*}(x) + c_T\big), \qquad \hat{y}_T(x) \equiv \mathbb{I}\!\big(\bar{s}_T(x) \ge 0\big)$$
   `PairedBgMIL` 与无背景对照 `Paired-ABMIL` 在消融中**强制共用同一原始零点工作点 $\hat{y}_T(x) = \mathbb{I}(\bar{s}_T(x) \ge 0)$**、同一训练供体与同一基础超参（零点表结论严格限定为“在各自预先冻结的零点规则下正常判阳率降低”）；**同时增设一张开发内层 OOF 同目标敏感度辅助对比表**：在各模型开发 OOF 上分别锁定达到相同目标 `LM` 敏感度（`75%`）的原始分阈值并随 `M5` 冻结，在外部测试集上同步报告实际达成的 `LM` 敏感度与正常判阳率（绝不在外部集重调阈值），排除仅靠整体预测更保守压低正常判阳率的混杂。
6. **全谱对比基线清单、公平性与 `MixMIL` 精确上游对值（完整对标《CRLM实验方案.md》七类基线并闭环 `验收项 5`）**：
   - **完整基线覆盖与双表分流**：表 T1（`Dev245_5Fold` 同供体整数计数轨）与表 T2（`JointDev_5Fold` 连续轨）在完全相同供体折与 M2 谱系袋上运行：① 传统强基线 `ElasticNet, LinearSVM (内层OOF Platt), RandomForest, XGBoost`（`PCA-32` 与 `scGPT-512` 袋均值）；② 阶梯消融 `MeanPool-Linear, Linear-ABMIL, Gated-ABMIL, PairedMLP, Paired-ABMIL, PairedBgMIL, PairedBgMIL-PanImmune`；③ 结构化与层级 MIL `MixMIL`、`Hierarchical MIL (HA & CTA)`（细亚群质心严格折内拟合，全量外推）；④ 前沿单细胞方法：`scPanel`（单变量初筛、标准化、SVM-RFE 选 $k$ 与患者汇总 **100% 封装在每个内层供体折内** + 内层 OOF Platt + 面板稳定性 Jaccard）、真原版整数计数 `AENB-scMILD`（含 `Optimizer + GMM-OPL + StudentBranch` 亚群归因稳定性对比，**仅入表 T1**）、`Continuous-scMILD-Adapter`（**仅入表 T2**，显式异名）、`PaSCient`（`M0` 核查权重授权，未公开则如实登记 `UNAVAILABLE_AUTHOR_GATED`）；⑤ 协议与组成负对照 `Composition-Only, Technical-Only, MissingMask-Only`。封装统一冻结推理入口 `crlm-v2 predict`（原生支持 `10x MTX`、`.h5`、合并 `CSV.gz/TXT.gz + meta` 与 `backed` `.h5ad`，单患者输出状态分、校准概率、零点判别、可加细胞贡献 $\phi_{b,c}=a_{b,c}(\beta^\top u_{b,c})$、实际算子基因归因与拒判/不确定度提示）。
   - **`MixMIL` 严格区分正方差上游对值与本地零方差回退**：在正方差常规情形（$\sigma_{r,\text{tr}} > 0$，采用与上游一致的样本标准差自由度定义）下，官方 `MixMIL.predict(X_bag)` 返回纯袋随机效应项 $z_{\text{bag}}(b) = \hat{\alpha}_{\text{bag}}(r_b - \mu_{r,\text{tr}})/\sigma_{r,\text{tr}}$（其中 $r_b = \tilde{z}_b^\top \hat{\mu}_z,\ \tilde{z}_b = \sum_c \operatorname{softmax}_c(h_{b,c}^\top \hat{\mu}_u) h_{b,c}$），单元测试在 $\sigma_{r,\text{tr}} > 0$ 下将 $z_{\text{bag}}(b)$ 与官方 `MixMIL.predict()` 逐袋比对至误差 $<10^{-12}$；另单设本地安全回测断言当有限 $\sigma_{r,\text{tr}} = 0$（上游未拦截除零）时本实现安全返回 $z_{\text{bag}}(b)=0.0$；最终加上固定截距得完整 logit $s_{\text{mixmil}}(b) = \hat{\beta}_0 + z_{\text{bag}}(b)$。
   - **多病灶 Task B 两方法共同病灶配对规则**：比较任意两方法 $A, B$ 的 Task B 差值时，**先在每个患者每侧组织内取两方法共同未拒判的病灶交集 $\mathcal{L}_{i,t}^{A \cap B}$**，仅保留两侧均满足 $|\mathcal{L}_{i,\text{PT}}^{A \cap B}| \ge 1 \land |\mathcal{L}_{i,\text{LM}}^{A \cap B}| \ge 1$ 的患者，在完全同一批病灶上重算两方法的 $\bar{s}_{i,t}$ 与 $D_{T,i}$！

---

## 第 2 章：M5 唯一固定分母清单、独立分支瀑布与统计协议

### 2.1 目标细亚群规格 `SubpopulationSpec`、程序发现规格 `ProgramDiscoverySpec` 与参考面板稳定性
1. **细亚群与稳定程序完整确定性生成规则**（详规见 [Part 03](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md)，全仓枚举名严格统一）：
   - **`SubpopulationSpec`（$G_p$）**：在 `M0` 静态冻结每个大谱系下的**规范谱系发生标志物细亚群词典**（全仓唯一标准枚举名：`T_NK → {All_T_NK, CD8_T, CD4_Conv, Treg_FOXP3, NK_CD3neg}`；`Myeloid → {All_Myeloid, Macrophage_Core, Monocyte_Core, cDC_Core}`；`B_Plasma → {All_B_Plasma, B_Cell_MS4A1, Plasma_MZB1}`）。**所有正、负标志物谓词统一采用三值逻辑（`TRUE / FALSE / UNKNOWN`）**：只要某细亚群所需的正向标志物或负向排除标志物（如 `NK_CD3neg` 的 `CD3` 集、`CD4_Conv` 的 `FOXP3/IL2RA` 或 `CD8` 集）测量不足，谓词返回 `UNKNOWN`，该文库对该细亚群判 `SUBPOP_UNMEASURABLE`（绝不把缺测误判为阴性！）。提取状态程序 $P_p$ 时硬性剔除本谱系门控基因；同一程序多作用域达标而共同四组织交集 $<5$ 人时，按预冻结优先级（`All_<Lineage>` 优先，否则按固定细亚群序）确定唯一 $G^*$，全部作用域不达标则丢弃该程序。
   - **`ProgramDiscoverySpec`（$P_p, \text{dir}_p$）**：在 `M4` 外层预测全锁定后执行：外层训练折内每 `(供体, 组织)` 上限抽样 500 细胞 $\to$ 选 2,000 供体等权 HVG 并除以折内标准差 $\sigma_{f,g}$ 缩放 $\to$ 20 次 `derive_seed32()` 独立种子 Frobenius NMF（$R=10$）经折内共识聚类筛轮廓系数 $\ge 0.70$ 因子 $\to$ **先逐基因乘回该折 $\sigma_{f,g}$ 还原至共同 `log1p_cp10k` 原表达坐标并做 L1 归一化**，再嵌入全门控核基因空间匈牙利对齐第 1 折（5/5 折最小余弦 $\ge 0.75$）$\to$ 五折平均载荷取前 30 基因 L1 归一得 $\{\tilde{w}_g^{(p)}\}$ $\to$ 由 `Dev` 配对均值符号唯一确定 $\text{dir}_p \in \{+1, -1\}$。
   - **参考分母面板 $\mathcal{G}_{\text{hk200}}$ 构造与退化规则**：在 `Dev` 内按阶梯单细胞检出率（`35%→25%→15%→10%`，保持全库检出 100%）选跨四组织患者内绝对偏移和最小的前 200 个核基因构成 $\mathcal{G}_{\text{hk200}}$（不足 200 个时直接返回 `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES` 终止程序确认；另冻结 `hk400` 或全部达标基因为敏感性面板，跨组织偏移记录为只读诊断指标，不设主观“接近 0”门禁）；在 `Dev` 实跑五级完整门槛损耗预演。
   - **F1、F2 及全部外部来源 100% 使用同一清单 $\mathcal{G}_{\text{conf\_denom}}^{(p)}$**：
     对任意参评病灶 $(i,t,\ell)$（须满足 $|G_p(i,t,\ell)| \ge 20$），**硬性要求 $\forall g \in \mathcal{G}_{\text{conf\_denom}}^{(p)},\, m_g(i,t,\ell) = 1$ 且 $L_c = \sum_{g \in \mathcal{G}_{\text{conf\_denom}}^{(p)}} c_{cg} > 0$**（缺测任一基因或含未知补零全零基因则记 `CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL`）。达标时统一计算 $x_{cg} = \ln(1 + 10^4 c_{cg}/L_c)$（`164` 由 `expm1` 在同一子集内重归一至 $10^4$ 后 `log1p`，原始细胞缩放常数精确抵消，严禁当作恢复原始 UMI 总数）及 $E_{i,t,\ell}^{(p)} = \frac{1}{|G_p(i,t,\ell)|}\sum_{c \in G_p(i,t,\ell)} \sum_{g \in P_p} \tilde{w}_g^{(p)} x_{cg}$，同组织病灶平均得 $\bar{E}_{i,t}^{(p)}$，再算 $\Delta_{\text{State},i}^{(p)} = \text{dir}_p(\bar{E}_{i,\text{LM}}^{(p)} - \bar{E}_{i,\text{PT}}^{(p)})$；组成比例为 $\text{Prop}_{i,t,\ell}^{(p)} = |G_p(i,t,\ell)| / |\mathcal{B}_{i,t,\ell_p}|$。
2. **零值良定义的 $Z_Q$ 公式与同谱系共同供体排序**：
   - 在 `Dev` 提名时，每个候选 $p$ 先求满足上述完整分母清单的四组织合格患者集 $Q_p$，要求 $|Q_p \cap \text{GSE164522}| \ge 5$、$\sum_{i \in Q_p} D_{T,i}^{(p)} > 0$、$\sum_{i \in Q_p}|D_{N,i}^{(p)}| < 0.50 \sum_{i \in Q_p} D_{T,i}^{(p)}$ 及患者内深度/核糖体/热休克差分 $|\rho| < 0.50$。
   - **零均值零方差完备定义的 $Z_Q$ 公式**：给定患者集 $S$（$|S| \ge 5$），记 $u_i^{(p)} = D_{T,i}^{(p)} - |D_{N,i}^{(p)}|$、均值 $\bar{u}_S^{(p)}$、无偏样本标准差 $\hat{\sigma}_S^{(p)}$：
     $$Z_Q^{(p)}(S) = \begin{cases} \bar{u}_S^{(p)} / \hat{\sigma}_S^{(p)}, & \hat{\sigma}_S^{(p)} > 10^{-8} \\ 0.0, & \hat{\sigma}_S^{(p)} \le 10^{-8} \land |\bar{u}_S^{(p)}| \le 10^{-12} \\ +\infty \cdot \operatorname{sign}(\bar{u}_S^{(p)}), & \hat{\sigma}_S^{(p)} \le 10^{-8} \land |\bar{u}_S^{(p)}| > 10^{-12} \end{cases}$$
   - 在每个谱系 $\ell$ 内部，先取该谱系全部达标候选共同合格的 `Dev` 四组织交集 $Q_{\ell,\text{shared}} = \bigcap_{p \in \mathcal{C}_\ell} Q_p$：若 $|Q_{\ell,\text{shared}}| \ge 5$，按 `(Z_Q^{(p)}(Q_{\ell,shared}), |NES_model_attr|, -lex_rank(id))` 选该谱系至多 1 名代表（全研究总计 $\le 3$ 项）；若 $<5$ 人，仅用 `(|NES_model_attr|, -lex_rank(id))` 择一。

### 2.2 分支独立的损耗瀑布、显式尾部不等式的 F1 与联合功效模型
1. **F1 与 F2 物理分叉的损耗瀑布表**：
   公共干路 `①临床表上限 → ②临床个体可追溯人数 → ③纯谱系袋≥50人数 → ④目标亚群≥20且固定分母清单全测人数` 后分叉为互不干扰的双支路：**支路 A（F1）** 生成 `⑤A 完整肿瘤配对数 n_pair → ⑥A1 平局数 n_tie + ⑥A2 非平局数 m`；**支路 B（F2）** 由第 ④ 步直接提取全部完整四组织患者构成 $Q_{\text{ext}}^{(j)}$（人数 $n_{Q,\text{ext}}^{(j)}$，平局患者 100% 留在 F2 内）。
2. **显式包含等值尾部的 F1 精确统计量、F2 与二维联合功效参数**：
   - **F1 显式翻转统计量与闭区间尾部规则**：对 $m = m_1 + m_2$ 位非平局患者差值 $\Delta_1, \dots, \Delta_m$，观测统计量为 $T_{\text{obs}} = \frac{1}{m}\sum_{i=1}^m \Delta_i$；在 $H_0^{\text{sym}}$（独立患者差值各自关于 0 条件对称）下遍历全部 $\boldsymbol{\varepsilon} \in \{-1, +1\}^m$ 计算 $T(\boldsymbol{\varepsilon}) = \frac{1}{m}\sum_{i=1}^m \varepsilon_i \Delta_i$，**单侧精确 $p$ 值将大于及等于观测值的配置一律计入上尾**：
     $$p_{\text{F1}}^{\text{1s}} = \frac{1}{2^m}\sum_{\boldsymbol{\varepsilon} \in \{-1,+1\}^m} \mathbb{I}\!\big(T(\boldsymbol{\varepsilon}) \ge T_{\text{obs}} - 10^{-15}\big)$$
     （并列免对称假设的单侧精确二项符号检验 $p$ 值；完整 $M_{\text{cand}}$ 家族做 Holm，$m=0$ 项以 $p=1.0$ 占位）。
   - **F2**：要求 $n_{Q,\text{ext}}^{(j)} \ge 3$、$\sum_{Q_{\text{ext}}} D_{T,i}^{(j)} > 0$、$\operatorname{median}_{Q_{\text{ext}}}(D_{T,i}^{(j)}) > 0$、$>50\%$ 患者满足 $D_{T,i}^{(j)} > |D_{N,i}^{(j)}|$、且 $\sum_{Q_{\text{ext}}}|D_{N,i}^{(j)}| < 0.50 \sum_{Q_{\text{ext}}} D_{T,i}^{(j)}$。
   - **二维联合 $(D_T, D_N)$ 功效模拟模型（`M5` 必交表）**：显式生成四组织患者二元随机向量 $(D_{T,i}, D_{N,i}) \sim \mathcal{N}_2\!\big((\delta_T, \delta_N),\, \Sigma(\sigma_T=1, \sigma_N=0.5, \rho)\big)$（覆盖 $\delta_T \in \{0.8, 1.0, 1.5\}$、背景均值 $\delta_N \in \{0.0, 0.25\delta_T\}$、患者内相关系数 $\rho \in \{0.0, 0.3\}$ 及右偏对数正态变体），叠加单组织独立损耗率 $\eta \in \{10\%, 20\%\}$（配对存活 $(1-\eta)^2$、四组织存活 $(1-\eta)^4$），经 10,000 次仿真报告 F1 Holm 通过率、F2 可估且通过率及 `Level-1` 联合达成功效。
3. **方法学三项对比的统计解释边界与重叠折说明**：
   - **样本路由与 C1/C3 零假设澄清**：C1（`PairedBgMIL vs MeanPool`）与 C3（`scGPT vs PCA`）在 `Ext-E1` 共同可评肿瘤病灶集上以 **`ΔAUROC` 及其来源分层、供体整群配对 Bootstrap 95% CI** 为主估计对象（诚实披露小样本区间宽度）；若并报整位供体预测交换置换 $p$ 值，明确声明其依赖比 $H_0:\text{AUROC}_A=\text{AUROC}_B$ 更强的**患者内预测对条件可交换性假设**（Chung & Romano, 2013），绝不笼统称为一般等 AUROC 零假设下的严格精确检验。**C2（`PairedBgMIL vs Paired-ABMIL` 正常判阳率）** 在 `Ext-E1` 共同可评正常供体集上并列报告零点规则与开发 OOF 同敏感度（`75%`）冻结阈值两套结果。
   - **M4 交叉验证对比的统计限定**：援引 Grandvalet & Bengio (JMLR 2004) 指出——因 `JointDev_5Fold` 各外层折共享部分训练供体，跨折预测存在相关性，`M4` 置换结果仅作近似参考，正式对比以 `M6` 独立外部供体为准。
4. **八维评价指标与概率/区间边界全表固化（完整落实《CRLM实验方案.md》L133–153）**：
   - 固定输出八大维度（按 `队列×谱系` 全量展示并附三谱系等权宏平均，严禁挑樱桃只报最优谱系）：① 病灶加权 `AUROC`；② 标准阶梯加权 `Average Precision (AP)` 及使用**同一病灶权重 $w_{i,t,\ell}$ 计算的加权阳性样本比例**；③ 任务 B 独立分表的患者配对 `(胜, 平, 负)`、半胜一致率 `(胜+0.5×平)/n_pair` 与非平局精确同向率 `胜/m`；④ 原始零点边界 $\bar{s}_T \ge 0$ 下的加权 `Balanced Accuracy, MCC, Sensitivity, Specificity` 与 **`F1`**；⑤ 肿瘤连续校准概率 $p_T(x)$ 的加权 `Brier Score`、校准斜率/截距与**代码自动绘制的可靠性校准曲线图（Reliability Plot）**；⑥ 病灶级与 `供体×器官` 级双层正常组织判阳率、`Normal AUROC` 及有符号/绝对幅度四组织背景比；⑦ **全方法运行效率总表**（训练耗时［s］、单样本推理耗时［ms］、可训练参数量、CPU 峰值 RSS［MB］、GPU/XPU 峰值显存［MB］）；⑧ 样本覆盖率与双支路损耗瀑布表。
   - **置信区间严格分界**：一切带小数病灶权重的指标统一采用 `B=10,000` 次**整位供体整群 Bootstrap**；一切未加权整数独立供体比例（如 `胜/m`、`供体×器官` 正常判阳数 `k/N_donor`）无条件直接报告**双侧 95% 精确 Clopper–Pearson 二项区间**（`0/N` 另附单侧 95% 上界）。

---

## 第 3 章：通路富集、复合物完整的 LIANA+、无空洞空间检验与湿实验假设（闭环 `验收项 7`）

0. **系统通路富集与可证伪功能实验假设**：对冻结候选程序及 `PairedBgMIL` 基因归因排序，以实际可测核基因全集为显式背景，在冻结版非 CRLM 通用库（`MSigDB Hallmark, Reactome, GO:BP`）上执行预排序 GSEA 与超几何 ORA（BH `FDR < 0.05`，明确归属开发解释层）；在 `M7` 针对获外部支持的候选制定包含明确细胞来源、阻断/扰动靶点、定量读出与**证伪判据**的体外共培养实验方案。

1. **`Dev` L–R 家族前置生成与一致分母硬约束（消除回退分母伪差）**：
   - 在 `M5` 由确定性函数 `nominate_lr_family_from_dev()` 基于 `Dev` 与已提名候选亚群从冻结 OmniPath 资源生成 $\le 30$ 条带冻结方向 $\text{dir}_{\text{LR}}$ 的待检轴（无合格轴则冻结空家族）。
   - 对每条轴 $a = (G_{\text{send}}, G_{\text{recv}}, L, R)$，**主检验强制全程使用全局唯一冻结分母 $\mathcal{G}_{\text{lr\_denom}}(a) \equiv \mathcal{G}_{\text{hk200}} \cup L \cup R$**！在病灶 $(i,t,\ell)$ 中，**只要 $\mathcal{G}_{\text{lr\_denom}}(a)$ 中任一基因满足 $m_g(i,t,\ell) = 0$（未测或未知全零），或发送/接收亚群细胞数 $<10$，主检验通讯分一律记 `NaN`（`NE`），绝不在主检验中回退至单库 $\mathcal{G}_{\text{gate},b}$ 分母**（单库回退值仅允许单独写入探索性附表，不进入冻结家族主检验）！全部达标时在线性 `CP10k`（基于 $\mathcal{G}_{\text{lr\_denom}}(a)$）上算 $C_{i,t,\ell}(L, R) = \sqrt{(\min_{g \in L}\bar{x}_{\text{send},g})(\min_{h \in R}\bar{x}_{\text{recv},h})}$，同组织病灶等权平均得 $\bar{C}_{i,t}(L, R)$，在全部冻结家族（外部低表达不剔除，不可估轴以校正 $p=1.0$ 留位）上执行与 $\text{dir}_{\text{LR}}$ 同向的单侧精确符号翻转检验与全家族 BH 校正。
2. **`GSE335552` Xenium 坐标对齐、自身排除与细胞占据代理掩膜**：
   - 同时读取 `.h5` 表达矩阵与对应 `cells.parquet.gz` 微米质心坐标并按 `cell_id` 严格一一对齐；肝实质 ROI 标为 `UNESTIMABLE_NO_MARKERS`，`EPCAM+` 区按实测标志命名为 `EPCAM+` 上皮富集区（声明 `M131N` 正常胆管上皮可表达 `EPCAM`）。
   - 将切片划分为 $150\,\mu\text{m} \times 150\,\mu\text{m}$ 网格图块，用 **$15\,\mu\text{m}$ 子格至少含 1 个质控合格细胞定义“细胞占据代理掩膜（Cell-Occupancy Proxy Mask）”**（结论严格表述为满足代理掩膜占据支持，不宣称排除微观坏死空隙）；发送中心限取中央 $60\,\mu\text{m} \times 60\,\mu\text{m}$ 核心区（$[45, 105]\,\mu\text{m}$），其 $30\,\mu\text{m}$ 邻域圆盘精确落在中央 $120\,\mu\text{m} \times 120\,\mu\text{m}$ 支撑区（$[15, 135]\,\mu\text{m}$）内，仅保留支撑区 $15\,\mu\text{m}$ 代理掩膜覆盖率 $= 100\%$ 且接收细胞 $\ge 5$ 的图块入交换池。**计算细胞间邻域均值 $R_{30}(s)$ 时显式排除自身 `cell_id(r) != cell_id(s)`，且图块置换检验仅对发送与接收亚群严格互斥（$G_{\text{send}} \cap G_{\text{recv}} = \emptyset$）的跨群轴执行**（重叠/同群轴仅报描述性邻域统计）。在同层 $\ge 8$ 个可比图块间刚性交换接收场（Monte Carlo $B=1,000,\ p=(b+1)/1001$），$<8$ 块时仅报描述值。

---

## 第 4 章：分阶段实施门禁、小试先行策略与模块绑定验收制

### 4.1 统一真实执行顺序（`M0 → M1–M2 → M4 → M3 → M5 → M6 → M7–M8`）与显式依赖集验收制
- **消除编号倒挂**：由于 `M3` 候选排序需引用 `M4` 锁定的模型基因归因，**全仓统一实际调度顺序为：`1. M0 → 2. M1–M2 → 3. M4 → 4. M3 → 5. M5 → 6. M6 → 7. M7–M8`**。测试验收器 `crlm-v2 verify-stage --target <STAGE>` 严格按 `configs/stage_test_dag.yaml` 显式声明的任务前置依赖集合检查（禁止按阶段数字大小机械比较；严禁空桩测试）：
  - **步骤 1 · `M0`（[Part 01](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part01_m0_infra_isolation_and_identity.md)）**：OS 级隔离、三值逻辑细亚群/谱系静态门控 YAML、`derive_seed32/64`、`GSE225857` 身份链前置核验；必过 `{Test 1, 16}`。
  - **步骤 2 · `M1–M2`（[Part 02](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part02_m1_m2_ingest_qc_and_lineage_gate.md)）**：`donor_splits.json`、单库掩码、对称质控、固定门控入袋与真实剩余人数全账本；必过 `{Test 1, 4, 5, 16}`。
  - **步骤 3 · `M4`（[Part 04](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part04_m4_pilot_pairedbgmil_and_baselines.md)，三层递进）**：采用按需惰性构建与 `mmap` 读取表征缓存——**Tier-0 先在单代表折跑核心训练与小规模 `scGPT` 编码实测耗时与峰值内存** $\to$ **Tier-1 跑通全折核心三模型闭环** $\to$ **Tier-2 展开双表全谱基线**并锁定外层预测；必过 `{Test 1..9, 11, 16}`（此时不要求 `M3` 测试通过）。
  - **步骤 4 · `M3`（[Part 03](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part03_m3_subpop_and_program_spec.md)）**：原表达坐标还原共识 NMF、`hk200` 构造、确定性作用域绑定与 `Dev` 五级损耗实演；必过 `{Test 1..12, 16}`。
  - **步骤 5 · `M5`（[Part 05](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part05_m5_m6_freeze_external_and_stats.md)）**：提名候选、生成 `Dev` L–R 冻结家族、训练 `P_M5 = fit(D_all)`，验证 `{Test 1..14, 16}` 全绿后写 `FREEZE_LOCK.json`。
  - **步骤 6–7 · `M6 → M7–M8`（[Part 05](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part05_m5_m6_freeze_external_and_stats.md), [Part 06](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part06_m7_m8_mechanism_spatial_and_report.md)）**：有条件外部评测、一致分母 L–R、排除自身的 Xenium 占据掩膜空间检验（合拢全部 `{Test 1..16}`）与 DAG SHA-256 报告。

### 4.2 16 项自动化验收测试规格（修正测试 2 内外层精确依赖边界）
1. `test_os_mount_isolation_and_static_ledger`［`M0`］：验证分析沙箱内 `vault_external/` 物理不可见/不可读，且零访问 `~/.cache/crlm*` 与 `git`。
2. `test_outer_and_inner_holdout_exact_dependency_scope`［`M4`］（**拆分为两项精确断言**）：
   - **2A（扰动外层留出 $D_f$）**：清空缓存后篡改外层留出供体 $D_f$ 的表达、表头、标签与注释，断言**整个 `fit(D_{-f})` 的全部训练、超参选择 $\gamma^*$ 与 Platt `(a_T, c_T)` 产物逐字节不变**；
   - **2B（扰动内层留出 $V_k$）**：在固定折划分、固定 `(k, gamma)` 下篡改内层验证折 $V_k$，断言**仅第 $k$ 个折成员（训练于 $T\setminus V_k$）的专属训练轴 $\mathcal{G}_{\text{tr}}(T_k)$、预处理与训练权重逐字节不变**（明确允许包含 $V_k$ 的其他成员 $j \neq k$、OOF 预测、选中的 $\gamma^*$ 与校准器随之正常变化）。
3. `test_loco_cold_cache_without_target_files`［`M4`］：清空缓存且目标队列不可读时 LOCO `fit(T)` 正常完成。
4. `test_bd_unknown_zero_masked_and_single_library_invariance`［`M1–M2/M5`］：合并补零矩阵中单库全零基因置 `m_g=0` 拦截伪差，单库独跑与拼批逐位一致。
5. `test_m2_and_subpop_three_valued_gate_logic`［`M2`］：纯 NK 入袋、NK–B 双阳否决、**负向排除标志缺测（如 `CD3` 缺测时的 `NK_CD3neg`、`FOXP3/IL2RA` 缺测时的 `CD4_Conv`）返回 `UNKNOWN/SUBPOP_UNMEASURABLE` 而绝不误判阴性**，以及空候选池 `u=NaN`。
6. `test_fit_T_seed32_64_model_eval_and_dual_class_guard`［`M4`］：验证 `derive_seed32() <= 2^{32}-1` 可直接传入 `sklearn NMF` 不越界、`model.eval()` 关闭随机 Dropout、`M4/M5` 调同一 `fit(T)`、内折单类返回 `MODEL_NE_DEGENERATE_INNER_OR_OOF`、确定性 `_digitize()` 跨批逐位一致。
7. `test_pt18_holdout_zero_safe_and_cohort_term_active`［`M4`］：`Dev245_5Fold` 全部 25 折零 `NaN`，无 `Pt18` 时非配对队列偏移项正常激活。
8. `test_hard_sens50_feasibility_lesion_hinge_and_matched_sens_threshold`［`M4`］：可行域硬过滤淘汰全负模型；判阳正常病灶铰链惩罚 $\ge 0.9741$；验证 OOF 同目标敏感度（`75%`）冻结阈值导出。
9. `test_cpca_exact_full_and_scgpt_vocab_gate`［`M4`］：`PCA` 全测恒等、高载荷遮蔽 $\sigma_{\min}<0.50$ 拒判、缺测归因精确加回 $s_b-\beta_0$、`scGPT` `<8000` 词表拒判。
10. `test_frozen_m5_denom_eliminates_cross_source_1000_vs_1500_reversal`［`M3/M5`］：冻结 $\mathcal{G}_{\text{conf\_denom}}^{(p)}$ 拦截跨来源异分母伪正向并检出 `-0.18034` 判 `Level-4f`。
11. `test_mixmil_pos_var_exact_parity_and_zero_var_fallback`［`M4`］：$\sigma_{r,\text{tr}} > 0$ 下与官方 `MixMIL.predict()` 对值 $<10^{-12}$，$\sigma_{r,\text{tr}}=0$ 安全回退 `0.0`，多病灶 Task B 取共同病灶交集。
12. `test_nmf_expr_unscaling_subpop_disjoint_and_lr_denom`［`M3`］：复现 `v=(1,1), sigma_1=(1,10), sigma_2=(10,1)` 验证乘回 $\sigma_f$ 还原原表达坐标使跨折余弦恢复 `1.0`；验证 $P_p$ 剔除门控基因、作用域交集 `<5` 固定回退、以及 L–R 缺参考基因返回 `NE` 而无单库回退伪差。
13. `test_branched_f2_waterfall_and_unique_single_hit_evidence_tree`［`M5`］：验证平局留存 F2、`(1/32,1,1)` 占位 Holm、中性标签 `DUAL_POSITIVE_NOT_SIGNIFICANT` / `F2_BG_CRITERION_NOT_MET`，断言全边界输入唯一命中单一分支。
14. `test_weighted_cluster_boot_c1_exchangeability_meta_and_c2_routing`［`M5`］：验证加权病灶整群 Bootstrap、整数二项区间、C1/C3 条件可交换元数据标注、C2 正常供体路由及 $Z_Q(0,0)=0.0$。
15. `test_xenium_coords_self_exclusion_and_occupancy_proxy`［`M7`］：验证 `cells.parquet.gz` 质心对齐、排除自身 `r != s`、互斥亚群限制、`60 µm in 120 µm` 细胞占据代理掩膜包含关系与 `M131N` `EPCAM+` 命名。
16. `test_provenance_detects_tampering_and_orphan_csv`［`M0/M8`］：篡改 1 字节或放入孤儿 CSV 时 `verify_v2_integrity.py` 报错阻断。
