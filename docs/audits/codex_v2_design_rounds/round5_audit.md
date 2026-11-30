# CRLM V2.4 第五轮最终设计审计报告

**总体裁决　`REJECT - REVISION REQUIRED`。M6 继续封存。** V2.4 已修复 BD 未知零、F2 误删平局患者和候选 Holm 家族缩小的问题。仍有一项可复算的 P0：两个来源在同一归一化基因轴上方向相反，按现行公式却可获得 `Level-1`。外部数据封存规则清楚，内层交叉验证的特征拟合边界仍有缺口。

## 第四轮阻断项复核

| 第四轮阻断项 | 状态 | 第五轮核验 |
|---|---|---|
| BD 未知零掩码 | `RESOLVED` | 有原始单库特征表时按表判定。仅有并集补零矩阵时，本物理库全零即置 `m_g=0`。高权重核心基因缺测会使确认分不可估，原 `1.20` 伪差路径已关闭。[单库掩码规则](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:53) · [BD 作者补零代码](https://github.com/jalon9358/LianLab_CRCLM/blob/main/data_import_and_filter.R#L63-L86) |
| F1、F2 独立损耗瀑布 | `RESOLVED` | 两支从质控合格人群分别生成。复算第四轮五人例，两个肿瘤平局患者均留在 F2，得到 \(\sum|D_N|=2>1.5\)，正确判为 `Level-4d`。[分支与判据](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:113) |
| 冻结 30 基因、权重及 CP10k 分母 | `PARTIALLY RESOLVED` | 30 个核心基因及权重已统一，缺 6 基因的来源不能确认。患者内共用分母也消除了原 `2000→1900` 例的 `0.05031` 偏移。但 M5 冻结的是分母**候选池**，实际使用的 \(G_{i,\mathrm{denom}}\) 仍随患者及参评组织改变。[主分定义](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:98) |
| 完备证据树及完整家族 Holm | `PARTIALLY RESOLVED` | 三项中两项不可估时，输入 \((1/32,1,1)\) 得调整后 \(p=0.09375\)，占位正确。证据树仍有重叠。若来源一有一个正差、来源二有一个实测平局且 F2 不可估，第 4 条给 `Level-4f`，第 5 条括号内的条件也成立并给 `Level-2c`。若全部平局且三位四组织患者的 \(D_T=0\)，第 2、3 条也同时成立。[证据分支](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:18) |

**P0 反例。** 设两来源各有 3 位患者，30 个核心基因在每个目标细胞中各为 10 个计数，方向冻结为正。两来源均完整测到同一个覆盖候选池 90% 的面板。下表的总计数均按单细胞计算，所有覆盖门槛均通过。[评分公式](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:103)

| 来源 | 共同面板总计数 PT / LM | V2.4 实际分母总计数 PT / LM | V2.4 的 \(\Delta_{\rm State}\) | 统一到共同面板的 \(\Delta_{\rm State}\) |
|---|---:|---:|---:|---:|
| `315534` | 1000 / 1200 | 1500 / 1300 | +0.14113 | **−0.18034** |
| `225857` | 1200 / 1000 | 1200 / 1000 | +0.18034 | **+0.18034** |

令这 3 位 `225857` 患者四组织齐全且 \(D_N=0\)。按 V2.4，六个肿瘤差全正，枚举 64 种符号翻转得 \(p=1/64\)。其余两项以 1 占位时，Holm 调整后为 **0.046875**，F2 也通过，遂授予 `Level-1`。在共同面板上，两来源应判 `Level-4f`。**M5 须冻结实际用于归一化的分母基因清单，并让 F1、F2 和所有来源使用同一清单。** 某参评病灶无法完整覆盖时，按预案记不可估。

## 八项验收标准最终状态

| 验收标准 | 最终状态 | 签核依据 |
|---|---|---|
| 1　外部身份与历史暴露 | `RESOLVED` | `225857` 的临床身份追溯、日期码描述和逐候选文献方向标记已区分。6 对肿瘤、5 例四组织均明确为取样上限。[队列契约](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:35) |
| 2　供体分母 | `RESOLVED` | 已按候选和来源分别记录完整肿瘤对、平局、非零对及独立的完整四组织人数。[损耗瀑布](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:112) |
| 3　整条流水线折外 | `PARTIALLY RESOLVED` | 固定 \(G_{\rm gate}\) 和 M2 袋不变性已落实。`fit(T)` 却先用整个 \(T\) 求训练轴，再划内层 \(V_k\)，使验证库的特征表可影响成员训练。主模型的训练轴、HVG 和 PCA 须明确只用 \(T\setminus V_k\) 拟合。现有冷缓存测试只扰动外层留出供体。[训练顺序](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:69) · [测试 2](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:154) |
| 4　部署工作点 | `PARTIALLY RESOLVED` | 逐成员校准后平均概率、平均原始分以零判阳、消融共用零点均正确。入口的“双类且至少 4 位供体”不能保证五折均可拟合并产生双类有效 OOF 行。例如 5 人中仅 1 人有合格 LM，留出此人后训练集即为单类。须按实际内折及 OOF 行判定可估性。[校准与部署](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:80) |
| 5　尺度与算法公平性 | `PARTIALLY RESOLVED` | 多病灶 Task B 已先取两方法在每侧的共同病灶。MixMIL 已正确分开纯袋效应和固定截距，但上游仅处理 `std.isnan()`，有限 `std=0` 时仍执行除法。应在正方差、采用上游尺度的训练统计量时做 \(10^{-12}\) 对值，另测本地零方差回退。[基线规格](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:89) · [MixMIL 作者实现](https://github.com/AIH-SGML/mixmil/blob/main/mixmil/model.py#L108-L121) |
| 6　统计方案冻结 | `PARTIALLY RESOLVED` | C2 已正确路由至 `315534 NC`、`225857 NC/NL` 和 `E-MTAB-11536 LV/CL/CA`。M4 重叠训练折的检验已限定为近似参考。独立正文仍须写明 F1 翻转的统计量及等值如何计入尾部，F1/F2 联合功效还缺 \(D_N\) 与 \(D_T\) 的联合假设。[统计协议](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:118) · [交叉验证相关性原文](https://www.jmlr.org/papers/v5/grandvalet04a.html) |
| 7　生物学与空间 | `PARTIALLY RESOLVED` | LIANA+ 的必需亚基缺测规则及患者汇总式已明确。\(Z_Q\) 已按共同供体计算，但共同集上均值和标准差同为零时，\(+\infty\,\mathrm{sign}(0)\) 无定义。Xenium 的 90 µm 中心区与 120 µm 无洞支撑区每边仅相隔 **15 µm**，不能容纳半径 **30 µm** 的全部圆盘。保留 120 µm 支撑区时，发送中心区边长应至多 **60 µm**。[候选排序](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:105) · [通讯与空间规则](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:134) |
| 8　最终结论与证据一致 | `UNRESOLVED` | 最高等级仍可随来源所用分母改变，同一输入也可命中两个证据分支。测试 13 须断言每个输入**恰好命中一个**主等级，并保留独立的 F2 状态和失败原因。[定级验收测试](/home/mostly_harmless/Projects/CRLM/docs/CRLM_V2开发方案.md:165) |

## M0–M8 签核意见

- **M0–M2 可继续。** 固化单库身份、测量依据和门控清单，将 80% 门槛写成“单库实测交集数 / 固定门控轴基因数”。外部表达维持封存。
- **M3–M5 须在冻结前修订。** 补齐内折拟合范围、训练总损失和实际 OOF 可估条件，冻结候选亚群判定、共同分母及 \(Z_Q\) 零值规则。单来源分支应明确要求另一来源 \(n_{\rm pair}=0\)，全平局与 F2 否决应有唯一主等级。以上述六人反例验收完整的“评分 → F1/F2 → 定级”路径。
- **M6–M8 的放行条件。** M5 通过上述验收后，M6 才解封身份可核记录，并交付全部提名及两支实际分母。M7 按修正几何验证交换前后的圆盘支撑，M8 从冻结结果生成报告。

本轮已通读第四轮报告、V2.4 全文及三份原始需求，独立复算上述合成反例并核对上游源码。外部表达未读取，方案所列 16 项 `pytest` 仍属实现阶段验收。