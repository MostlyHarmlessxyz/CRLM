# Part 03（M3）：三值细亚群规格 `SubpopulationSpec`、原表达坐标还原程序规格 `ProgramDiscoverySpec` 与参考面板详规

> **所属阶段**：`M3`（**执行顺序第 4 步**，在 `M1–M2` 入袋与 `M4` 外层模型预测全部锁定之后执行，供紧随其后的 `M5` 提名冻结直接调用）  
> **前置依赖**：[Part 02 (M1–M2)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part02_m1_m2_ingest_qc_and_lineage_gate.md), [Part 04 (M4)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part04_m4_pilot_pairedbgmil_and_baselines.md)  
> **上级总纲**：[00_master_specification.md](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md) §0.1, §2.1, §4.1  
> **核心目标**：用三值逻辑（`TRUE / FALSE / UNKNOWN`）消除负标志缺测误判阴性漏洞，用 `derive_seed32()` 与乘回 $\sigma_f$ 坐标转换消除跨折标准差失配，完整闭合作用域交集不足、并列排序与 `hk200` 候选不足的所有退化分支。

---

## 1. 模块边界与拟建代码清单

```text
src/crlm_v2/biology/
├── subpop_spec.py                     # 三值逻辑细亚群门控（全仓唯一标准枚举名）
├── program_discovery_nmf.py           # 500细胞均衡抽样 + seed32 NMF + 乘回 sigma_f 原表达还原 + 匈牙利对齐
├── reference_panel_hk.py              # hk200 / hk400 阶梯检索、不足200安全回退与只读诊断指标
└── dev_attrition_rehearsal.py         # 在 Dev 实跑五级完整门槛损耗预演

scripts/
└── m3_discover_programs_and_rehearse.py

tests/
├── test_10_frozen_conf_denom.py       # 对应总纲 Test 10
└── test_12_nmf_unscale_and_subpop.py  # 对应总纲 Test 12（含 sigma_1=(1,10), sigma_2=(10,1) 坐标还原反例）
```

---

## 2. `SubpopulationSpec`：三值门控逻辑与唯一标准枚举词典

### 2.1 三值逻辑门控规则（彻底修复“负标志缺测 $-\infty < \tau$ 被误判为阴性”）
复用 `Part 02` 的 `kleene_predicates.py`，对任意标志物集合 $M$（要求实测基因数 $\ge k_{\min}(M) = \min(2, |M|)$）：
1. **三值谓词表**：
   - 实测基因数 $\ge k_{\min}(M)$ 且符合不等式 $\implies$ **`TRUE`**；
   - 实测基因数 $\ge k_{\min}(M)$ 且不符合不等式 $\implies$ **`FALSE`**；
   - 实测基因数 $< k_{\min}(M)$（测量不足） $\implies$ **`UNKNOWN`**（均值记 `NaN`，**严禁参与 `< 0.25` 或 `< 0.50` 阴性比较**！）。
2. **文库级细亚群可测性前置判定**：
   每个非全集细亚群 $G \in \mathcal{G}_{\text{sub}}(\ell) \setminus \{\text{All\_}\ell\}$ 均显式声明一组**必需可测标志物集清单 $\mathcal{R}(G)$**（包含其正向纳入标志物集、负向排除标志物集、以及参与同谱系 `0.20` 边际竞争的兄弟分支正向标志物集）。在单个文库 $b$ 中，**只要 $\mathcal{R}(G)$ 中任一集合实测基因数 $< k_{\min}$，该文库对细亚群 $G$ 整库标记为 `SUBPOP_UNMEASURABLE`**（如果最终候选绑定了 $G$，该文库主分直接记 `NE`）！
   - *强制单测用例 A*：NK 阳性集 `{KLRD1, KLRF1, NCAM1, GNLY}` 全测且高表达，但排除集 `{CD3D, CD3E, TRAC}` 仅 `0` 或 `1` 个基因可测 $\implies$ 负向谓词返回 `UNKNOWN`，文库 $b$ 标 `NK_CD3neg = SUBPOP_UNMEASURABLE`（绝不误归入 `NK_CD3neg`）。
   - *强制单测用例 B*：`{CD4, CD40LG, IL7R}` 全测且高表达，但排除集 `{FOXP3, IL2RA}` 或 `{CD8A, CD8B}` 实测 $< 2$ 个基因 $\implies$ 文库 $b$ 标 `CD4_Conv = SUBPOP_UNMEASURABLE`。
3. **`All_<Lineage>` 作用域的严格科学解释边界**：
   当程序绑定到大谱系全集（`All_T_NK`、`All_Myeloid` 或 `All_B_Plasma`）时，其在自身谱系内的比例恒为 $1$（$\Delta\text{Prop} \equiv 0$）。**所有报告正文与结果表必须将主终点严格表述为“预定义门控群 $G_p$ 内、相对于冻结参考面板的平均程序表达分数变化”，并对 `All_<Lineage>` 候选显式注明：该平均变化可能同时包含内部细类构成比例变化与细类内部转录变化**（同步附各细亚群的比例与内部均值描述分解表）。

### 2.2 全仓唯一标准枚举词典与冻结优先级序（写入 `configs/frozen_subpop_gates.yaml`）
各谱系词典名称在总纲及全部 Part 中 **100% 统一如下**（括号内序号为交集不足时的**预冻结作用域优先级序**，序号越小越优先）：

1. **`T_NK` 词典**：
   - `[优先级 1]` **`All_T_NK`**：$\mathcal{B}_{b,\text{T\_NK}}$ 全体细胞；
   - `[优先级 2]` **`CD8_T`**：竞争主分 $S_{\{\text{CD8A, CD8B}\}}(c) \ge 0.50$，且前置谓词 $\operatorname{Geq}(S_{\text{T}}, 0.50) == \text{TRUE}$；
   - `[优先级 3]` **`CD4_Conv`**：竞争主分 $S_{\{\text{CD4, CD40LG, IL7R}\}}(c) \ge 0.50$，且前置谓词 $\operatorname{Geq}(S_{\text{T}}, 0.50) \land \operatorname{Lt}(S_{\{\text{FOXP3, IL2RA}\}}, 0.50) \land \operatorname{Lt}(S_{\{\text{CD8A, CD8B}\}}, 0.25) == \text{TRUE}$；
   - `[优先级 4]` **`Treg_FOXP3`**：竞争主分 $S_{\{\text{FOXP3, IL2RA, CTLA4}\}}(c) \ge 0.50$，且前置谓词 $\operatorname{Geq}(S_{\text{T}}, 0.50) \land \operatorname{Geq}(S_{\{\text{FOXP3, IL2RA}\}}, 0.50) == \text{TRUE}$；
   - `[优先级 5]` **`NK_CD3neg`**：竞争主分 $S_{\{\text{KLRD1, KLRF1, NCAM1, GNLY}\}}(c) \ge 0.50$，且前置谓词 $\operatorname{Lt}(S_{\{\text{CD3D, CD3E, TRAC}\}}, 0.25) == \text{TRUE}$。
   - *同谱系细亚群互斥消歧*：对后 4 个细亚群，若文库满足全部必需集可测，细胞须在唯一前置谓词为 `TRUE` 的候选细亚群中取得最高竞争主分 $\ge 0.50$，且高于其余三个细亚群竞争主分至少 `0.20`（否则归入 `subpop_ambiguous`）。
   - *`T_NK` 门控排除基因集*：`{CD3D, CD3E, CD3G, TRAC, CD2, CD8A, CD8B, CD4, CD40LG, IL7R, FOXP3, IL2RA, CTLA4, KLRD1, KLRF1, NCAM1, GNLY, NKG7, PRF1}`。
2. **`Myeloid` 词典**：
   - `[优先级 1]` **`All_Myeloid`**：$\mathcal{B}_{b,\text{Mye}}$ 全体细胞；
   - `[优先级 2]` **`Macrophage_Core`**：竞争主分 $S_{\{\text{C1QA, C1QB, C1QC, CD68, MRC1, MSR1}\}}(c) \ge 0.50$；
   - `[优先级 3]` **`Monocyte_Core`**：竞争主分 $S_{\{\text{FCN1, S100A8, S100A9, S100A12, VCAN}\}}(c) \ge 0.50$；
   - `[优先级 4]` **`cDC_Core`**：竞争主分 $S_{\{\text{CD1C, FCER1A, CLEC10A, CLEC9A, XCR1, LAMP3}\}}(c) \ge 0.50$。
   - *互斥消歧*：三细亚群必需集全可测时，最高分 $\ge 0.50$ 且领先次高分 $\ge 0.20$。
   - *`Myeloid` 门控排除基因集*：`{LYZ, CSF1R, C1QA, C1QB, C1QC, AIF1, HLA-DRA, CD68, FCER1A, MRC1, MSR1, FCN1, S100A8, S100A9, S100A12, VCAN, CD1C, CLEC10A, CLEC9A, XCR1, LAMP3}`。
3. **`B_Plasma` 词典**：
   - `[优先级 1]` **`All_B_Plasma`**：$\mathcal{B}_{b,\text{B}}$ 全体细胞；
   - `[优先级 2]` **`Plasma_MZB1`**：竞争主分 $S_{\{\text{MZB1, XBP1, SDC1, TNFRSF17, JCHAIN}\}}(c) \ge 0.50$；
   - `[优先级 3]` **`B_Cell_MS4A1`**：竞争主分 $S_{\{\text{MS4A1, CD19, BANK1, CD79B}\}}(c) \ge 0.50$。
   - *互斥消歧*：两细亚群必需集全可测时，最高分 $\ge 0.50$ 且领先另一方 $\ge 0.20$。
   - *`B_Plasma` 门控排除基因集*：`{CD79A, CD79B, MS4A1, CD19, BANK1, MZB1, XBP1, SDC1, TNFRSF17, JCHAIN}`。

---

## 3. `ProgramDiscoverySpec`：32 位种子、原表达坐标还原与作用域绑定闭合规则

在 `M4` 外层模型预测全部锁定之后，对每个大谱系独立执行：
1. **供体均衡抽样**：在 `JointDev_5Fold` 每个外层训练集 $D_{-f}$ 内，每 `(供体, 组织)` 用 `make_numpy_rng("nmf_sub", lineage, fold_f, donor_i, tissue_t)` 无放回至多抽取 `500` 个纯谱系细胞。
2. **2,000 HVG 与折内标准差记录**：排除 `MT-*`、`RPS*/RPL*`、`HBA*/HBB*`、`VDJ` 可变段及本谱系门控排除基因集后，在 $\mathcal{G}_{\text{gate}}$ 内选前 `2,000` 个供体等权 HVG；记录折 $f$ 抽样矩阵中各基因标准差向量 $\boldsymbol{\sigma}_f = (\sigma_{f,1}, \dots, \sigma_{f,2000})$（$\sigma_{f,g} = \max(\operatorname{sd}_c(x_{cg}), 10^{-4})$），构造缩放输入 $X_f^{\text{scaled}} = X_f \operatorname{diag}(\boldsymbol{\sigma}_f^{-1})$。
3. **`derive_seed32()` 20 次重启 NMF 与折内共识过滤**：
   - 调用 `sklearn.decomposition.NMF(n_components=10, init='random', random_state=derive_seed32("nmf_run", lineage, fold_f, run_r), solver='cd', beta_loss='frobenius', max_iter=500, tol=1e-4)`（$r=1..20$，严格 32 位无符号整数）；
   - 在折内缩放空间执行 L2 归一化、近邻离群过滤与余弦 K-Medoids（传入 `derive_seed32("kmedoids", lineage, fold_f)`），保留折内簇余弦轮廓系数 $\ge 0.70$ 的共识行向量 $h_{f,r}^{\text{scaled}} \in \mathbb{R}_{\ge 0}^{2000}$。
4. **还原至共同 `log1p_cp10k` 原表达坐标后再跨折对齐与合成（修复跨折 $\sigma_f$ 失配！）**：
   - 由 $X_f^{\text{scaled}} \approx U_f H_f \iff X_f \approx U_f (H_f \operatorname{diag}(\boldsymbol{\sigma}_f))$，**先将每个折内稳定因子逐基因乘回该折标准差 $\sigma_{f,g}$，恢复到共同的原 `log1p_cp10k` 表达坐标**：
     $$h_{f,r,g}^{\text{expr}} = h_{f,r,g}^{\text{scaled}} \cdot \sigma_{f,g}, \qquad w_{f,r} = \frac{h_{f,r}^{\text{expr}}}{\|h_{f,r}^{\text{expr}}\|_1}$$
   - 将 $w_{f,r}$ 嵌入固定全门控空间 $\mathbb{R}^{|\mathcal{G}_{\text{gate}}|}$（非本折 HVG 位置填 `0.0`），以第 1 折为基准做匈牙利最大余弦匹配，仅保留 5/5 折全部匹配且 $\min_{f=2..5}\cos(w_{1,r}, w_{f,\pi_f(r)}) \ge 0.75$ 的稳定程序；
   - 取五折算术均值 $\bar{w}_r = \frac{1}{5}\sum_{f=1}^5 w_{f,\pi_f(r)}$，按值降序（并列按基因名字典序）取前 **30 个核心基因**组成 $P_r$，重做 L1 归一得 $\tilde{w}_g^{(r)} = \bar{w}_{r,g} / \sum_{h \in P_r}\bar{w}_{r,h}$（与下游在固定面板 `log1p_cp10k` 上的加权和评分单位完全一致！）。
5. **同一程序绑定唯一作用域 $G^*$ 的完备闭合规则（含交集不足与 $+\infty$ 并列处理）**：
   对稳定程序 $P_r$，评估本谱系词典中满足全部 `Dev` 合格条件（$|Q(P_r, G) \cap \text{GSE164522}| \ge 5$、`245` 与 `164` 均值同向、非平局同向率 $\ge 70\%$、$\sum_{Q} D_T > 0$、$\sum_{Q}|D_N| < 0.50\sum_{Q} D_T$、技术混杂 $|\rho| < 0.50$）的作用域集合 $\mathcal{V}_r \subseteq \mathcal{G}_{\text{sub}}(\ell)$：
   - **分支 A（$\mathcal{V}_r = \emptyset$）**：所有作用域均不合格 $\implies$ **直接丢弃程序 $P_r$**（若全部程序均被丢弃，合法交付 `0` 候选空家族）；
   - **分支 B（$|\mathcal{V}_r| = 1$）**：直接绑定该唯一合格作用域 $G^*$；
   - **分支 C（$|\mathcal{V}_r| \ge 2$）**：求全部合格作用域的共同 `Dev` 四组织患者交集 $Q_{\text{cap}} = \bigcap_{G \in \mathcal{V}_r} Q(P_r, G)$：
     - **若 $|Q_{\text{cap}}| \ge 5$**：在共同集 $Q_{\text{cap}}$ 上计算 $Z_Q(P_r, G; Q_{\text{cap}})$。若 `All_<Lineage>` $\in \mathcal{V}_r$ 且满足 $\max_{G \in \mathcal{V}_r} Z_Q(G) < +\infty$ 且 $Z_Q(\text{All\_}\ell) \ge \max_{G \in \mathcal{V}_r} Z_Q(G) - 0.15$，选 `All_<Lineage>`；否则按严格全序元组 **`(Z_Q(G; Q_cap), mean_{Q_cap}(D_T - |D_N|), -priority_rank(G))`** 取最大者（即使多个作用域同时出现零方差 $Z_Q = +\infty$，也由第二项净超越均值和第三项静态优先级序 `1..5` 100% 唯一打破并列！）；
     - **若 $|Q_{\text{cap}}| < 5$（固定回退规则！）**：不跨异质患者集比较 $Z_Q$，直接从合格集合 $\mathcal{V}_r$ 中**选取第 2.2 节预冻结优先级序号 `priority_rank(G)` 最小者**（即合格的 `All_<Lineage>` 最优先，否则按固定细亚群序 `2 → 3 → 4 → 5` 唯一确定）！
   - 方向唯一确定为 $\text{dir}_p = +1$（当 $\mu_{\text{dev}}(P_r, G^*) > 10^{-12}$）或 $-1$（当 $< -10^{-12}$）。

---

## 4. 参考面板 $\mathcal{G}_{\text{hk200}}$ 退化分支与纯诊断定位

1. **候选池不足时的阶梯规则与硬终止条件**：
   在 $\mathcal{G}_{\text{gate}}$ 内（排除门控基因、全部跨折稳定程序基因 $\bigcup_r P_r$、`RPS/RPL` 与热休克基因）要求 `245` 全 39 库与 `164` 全四组织样本的**文库级总计数检出率 = 100%**，单细胞平均检出率按阶梯 **`35% → 25% → 15% → 10%`** 依次尝试，停在首个使候选池大小 $N_{\text{pool}} \ge 400$ 的阶梯（若到 `10%` 仍 $200 \le N_{\text{pool}} < 400$，则主面板取前 200 个，敏感性面板取全部 $N_{\text{pool}}$ 个基因；**若到 `10%` 仍 $N_{\text{pool}} < 200$，不凑数缩减面板，直接输出 `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES` 并关闭程序确认家族**）。
2. **取消主观“接近 0 必须通过”门禁，改为明确诊断指标**：
   按跨组织不稳定性 $\text{Instab}(g) = \delta_{T,g} + \delta_{N,g}$ 升序固定前 200 个基因为 $\mathcal{G}_{\text{hk200}}$（前 400 个为敏感性面板 $\mathcal{G}_{\text{hk400}}$）。将其在 `Dev` 四组织上的整体均值偏移 $\delta_T(\text{hk200}), \delta_N(\text{hk200})$ 写入只读诊断表 `artifacts/m3/hk_panel_stability_diagnostic.csv`（删除无法机械判定的“必须接近 0 审计通过”字样，依赖 `hk200` vs `hk400` 预设敏感性对照及“相对参考面板变化”的准确定义闭合解释）。
3. **完成 `Dev` 五级完整门槛损耗实演**：输出 `dev_full_gate_attrition_audit.csv` 供紧接的 `M5` 使用。

---

## 5. `M3` 验收门禁

- 运行 `crlm-v2 verify-stage --target M3`，验证 `{Test 1..12, 16}` 全绿（其中 `Test 12` 实测验证 `v=(1,1), sigma_1=(1,10), sigma_2=(10,1)` 还原原表达坐标后跨折余弦从 `0.198` 恢复至 `1.000`）。
