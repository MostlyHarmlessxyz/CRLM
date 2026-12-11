# CRLM 三来源开发与独立验证

**纳入第三个开发来源后，32 名患者中发现 21 个跨折稳定的免疫表达程序。79 个程序与细胞范围组合均未通过全部提名条件，冻结候选为 0。** 三来源模型区分原发灶与肝转移灶的患者五折宏 AUROC 为 0.921。这个结果回答了病灶分类问题；要提名一个免疫状态，还需要其患者内变化跨来源同向、超过正常器官背景，并通过技术混杂等预设门槛。原两来源 V2 的 14 个稳定程序、59 个组合和零候选仍是独立记录的原研究结果。[三来源预设规则](../artifacts/extension_20261204/discovery/protocol.json) · [冻结候选](../artifacts/extension_20261204/discovery/nominated_candidates.json) · [原 V2 复盘](./CRLM项目复盘_2026-12-04.md)

## 三来源患者验证

GSE164522、GSE245552、GSE225857 共有 32 名患者、114 份组织文库和 342 个标本–谱系袋。GSE225857 的 6 名已核实患者在本轮作为开发来源。每名患者有一次联合五折留出预测和一次整来源留出预测。24 次独立拟合均以 PairedBgMIL/PCA-32 为主模型，采用 32 点开发网格、每次 200 步、5 个内折成员。核对全部 120 个成员的训练和验证名单及 684 条折外记录，训练与外层测试患者交集为零。五折产生 161,320 条逐袋基因归因。[患者划分核验](../artifacts/extension_20261204/training/verified_patient_assignments.json) · [逐袋折外预测](../artifacts/extension_20261204/training/outer_predictions.parquet) · [五折归因](../artifacts/extension_20261204/training/jointdev_bag_gene_attributions.parquet)

| 测试设置 | 可评分袋 / 全部 | T/NK AUROC | 髓系 AUROC | B／浆细胞 AUROC | 三谱系宏 AUROC [95% 区间] |
|---|---:|---:|---:|---:|---:|
| 三来源联合患者五折 | 289 / 342 | 0.959 | 0.918 | 0.885 | 0.921 [0.870, 0.966] |
| 整体留出 GSE164522 | 115 / 126 | 0.905 | 0.813 | 0.727 | 0.815 [0.695, 0.924] |
| 整体留出 GSE245552 | 106 / 117 | 0.891 | 1.000 | 0.845 | 0.912 [0.833, 0.979] |
| 整体留出 GSE225857 | 46 / 99 | 1.000 | 不可估 | 0.806 | 不可估 |

同一病灶技术重复先合并，AUROC 按患者加权，区间按来源分层、患者整群重采样。联合五折下，有肿瘤配对分数的 T/NK、髓系、B／浆细胞患者分别为 29、25、24 名；四组织均有分数者分别为 16、10、14 名。第三来源分别贡献 5、4、5 名可评分四组织患者。只在另两个来源拟合模型、整体留出 GSE225857 时，该队列髓系有 22 个袋达到细胞门控，但 33 个髓系袋最终均无分数。不同验证设置的患者和训练集有所变化，宏平均只能在三个谱系均可估时报告。[患者及谱系分母](../artifacts/extension_20261204/training/patient_counts.csv) · [基准与区间](../artifacts/extension_20261204/training/protocol_metrics.csv)

## 四组织患者读出

同一病灶的技术重复先取均值，再对同一患者同一组织的病灶等权平均。记肝转移灶减原发灶为 $D_T$，邻近正常肝减邻近正常结直肠为 $D_N$。预测命令同时输出原方案的有符号差分 `D_T_minus_D_N` 和按背景幅度扣除的 `D_T_minus_abs_D_N`。仅有肿瘤配对的患者仍可取得 $D_T$，正常背景差分留空。

冻结预测共产生 1,880 条患者配对读出，开发折外 1,224 条，外部 656 条。其中分别有 432 和 72 条四组织读出。这些条目按模型、表示、验证设置和谱系计数，同一患者可贡献多个条目。504 条可评背景差中 115 条为负，两种差分在这 115 条上给出了不同的数值。全部 96 个开发设置的配对人数、四组织人数和有符号差分均值均与既有汇总一致。[逐患者读出](../artifacts/extension_20261204/readouts/patient_paired_readouts.csv) · [开发结果对账](../artifacts/extension_20261204/readouts/development_reconciliation.csv)

## GSE225857 冻结 scGPT 的捕获级复核

hatter 的 RTX 3090 从原输入重算了 33 份标本、3 条谱系和 4 个模型臂共 396 条归档记录。各条记录的拒判状态和原因、两个阈值的判别均一致，最大绝对分数误差为 0.00000464。随后对 17 个物理捕获重做质控、基因掩码和谱系门控，再按原标本拆分，使用同一组冻结模型评分。

| PairedBgMIL 谱系 | scGPT 可评分标本，归档 → 捕获 | 新增 / 失去 | 共同可评标本判别翻转，零阈值 / 75% 阈值 | 捕获级 scGPT 肿瘤 AUROC | 捕获级共同病灶上 PCA − scGPT |
|---|---:|---:|---:|---:|---:|
| T/NK | 21 → 23 | 2 / 0 | 0 / 1 | 0.528 | +0.472 |
| 髓系 | 21 → 22 | 2 / 1 | 0 / 0 | 0.861 | 无共同可评病灶 |
| B／浆细胞 | 21 → 23 | 2 / 0 | 0 / 0 | 0.611 | +0.222 |

每个谱系有 33 份标本。捕获级处理提高了可评分覆盖，三个谱系的肿瘤 AUROC 与归档相同。T/NK 和 B／浆细胞的表示对比基于同一批 6 名患者的 12 个肿瘤病灶，PCA AUROC 分别为 1.000 和 0.833。PCA 相对 scGPT 的 AUROC 差值的患者重采样 95% 区间分别为 [0.167, 0.778] 和 [−0.250, 0.583]。髓系上，冻结 PCA 无分数，而 scGPT 有 22 份可评分标本。固定开发阈值下唯一的判别翻转发生在患者 P1231 的 T/NK 肝转移灶，由阳性变为阴性。[逐标本分数与阈值](../artifacts/extension_20261204/capture_scgpt/paired_predictions.csv) · [共同病灶比较](../artifacts/extension_20261204/capture_scgpt/common_lesion_aurocs.csv) · [拒判原因](../artifacts/extension_20261204/capture_scgpt/rejection_reasons.csv)

## 程序提名与空间验证

各谱系在五个外折的训练患者上分别拟合共识 NMF，每折 20 次初始化、每次拟合 10 个组分。沿用最低轮廓系数 0.70、跨折最低余弦相似度 0.75 和前 30 个基因的规则。来源方向条件在拟合前写定，要求至少两个来源能估计患者内肿瘤差，且全部可估来源方向一致。用 114 份组织文库的开发数据获得 200 基因主参考面板和 400 基因敏感性面板。[发现规则](../artifacts/extension_20261204/discovery/protocol.json) · [冻结参考面板](../artifacts/extension_20261204/discovery/reference_panel.json)

| 谱系 | 跨折稳定程序 | 评估的程序 × 细胞范围 | 满足全部绑定条件 | 冻结候选 |
|---|---:|---:|---:|---:|
| T/NK | 5 | 25 | 0 | 0 |
| 髓系 | 6 | 24 | 0 | 0 |
| B／浆细胞 | 10 | 30 | 0 | 0 |

79 个组合中，58 个的正常器官差幅度达到肿瘤差的 50%，另有 16 个的四组织患者定向肿瘤差之和不为正。53 个的非平局患者同向比例低于 70%，51 个至少有一项技术特征的绝对相关系数达到 0.50，48 个未满足来源同向条件，26 个在 GSE164522 的可评四组织患者不足 5 名。同一组合可触发多项条件。逐组合表保留了各来源患者数及均值、配对同向比例、背景差与技术相关系数。[79 个组合的逐项依据](../artifacts/extension_20261204/discovery/program_scope_audit.csv)

合格组合为 0，因此归因排序未产生提名。冻结通讯轴为 0，GSE335552 的 4 张切片各有 0 条可检验轴，实际空间邻域置换为 0。独立患者确认的候选集合为空，患者效应量、置信区间及 Holm 校正值无可报告项。GSE225857 已进入开发，独立确认只接受后续合格的独立患者。[冻结候选集合](../artifacts/extension_20261204/discovery/nominated_candidates.json) · [冻结通讯轴](../artifacts/extension_20261204/discovery/frozen_lr_family.json) · [逐切片可检验轴数](../artifacts/extension_20261204/discovery/spatial_eligibility.csv)

## 新验证来源与对外申请

OMIX005611 已获项目访问许可。公开条目将 OMIX005611-01 列为不可下载；获准文件的交付位置和逐标本映射尚待核实。论文的采样设计为 9 名未经治疗患者各 4 种组织，共 36 份。收到材料后需核实实际交付、患者与组织配对、与开发队列的独立性及逐谱系覆盖。作者已公开的细胞状态方向记入本轮暴露记录。[原研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC13394536/) · [OMIX 登记状态](https://ngdc.cncb.ac.cn/omix/release/OMIX005611) · [暴露记录](../artifacts/extension_20261204/external/exposure.json)

HRA000183 的作者补表 S1 可将 P1、P2、P7、P8、P9 五名供者的原发灶与肝转移灶直接配对。只有 P7 同时有正常结直肠和正常肝，后者采集 48 个细胞、保留 46 个，任何谱系都不足项目要求的 50 个纯细胞。该来源可进一步核验肿瘤变化方向；四组织背景仍依赖另一来源。项目尚未用其单细胞表达做确认。[作者补表 S1](https://springernature.figshare.com/articles/dataset/Additional_file_1_of_Single-cell_genomic_and_transcriptomic_landscapes_of_primary_and_metastatic_colorectal_cancer_tumors/20501875) · [提取的患者表](../artifacts/extension_20261204/external/HRA000183_published_patient_roster.csv) · [来源筛选](../artifacts/extension_20261204/external/cohort_screen.csv)

HRA000183 所属项目 PRJCA002751 的单细胞 RNA 分项为 HRA000376，GSA-Human 明确列为受控访问，由 BIOPIC_TangLab 数据访问委员会 HDAC000073 管理，联系人为汤富酬（tangfuchou@pku.edu.cn）。公开作者补表足以核实取材配对，项目目前未取得全基因逐细胞表达矩阵。[单细胞 RNA 访问入口](https://ngdc.cncb.ac.cn/gsa-human/browse/HRA000376)

PaSCient 作者通过申请提供预训练权重，项目尚未取得指定 checkpoint。英文权重请求列出了推理所需的 checkpoint、词表和预处理配置。OMIX005611 的数据请求材料单独留档。[PaSCient 官方说明](https://github.com/Genentech/pascient#request-model-weights) · [权重请求](../artifacts/extension_20261204/external/PaSCient_weight_request.txt) · [OMIX 申请材料](../artifacts/extension_20261204/external/OMIX005611_access_request.txt)

## 验证与局限

项目测试通过 51 项，覆盖正、负、零正常器官差、正常组织缺失和病灶技术重复聚合。患者名单与折外预测的核验覆盖全部 24 次拟合；归档重放和开发差分对账分别检查冻结推理及汇总口径。部分 NMF 初始化达到预设的 500 次迭代上限，稳定程序数按实际跨折匹配结果报告。正常组织的有效患者数和各来源判别覆盖限制了结果的外推范围。PaSCient 推理及与 PCA、scGPT 的共同病灶基准仍需取得指定权重。[项目测试记录](../artifacts/extension_20261204/readouts/verification.xml) · [冻结推理重放](../artifacts/extension_20261204/capture_scgpt/archive_replay.csv) · [患者划分核验](../artifacts/extension_20261204/training/verified_patient_assignments.json)

训练患者与外层留出患者在名单上没有重叠。开发内层折外分数同时用于选超参数、Platt 校准和确定 75% 敏感度阈值，因此开发阈值的迁移性要看留出患者表现。原研究还记录了留出平台基因表头和历史队列暴露；现有资料不足以逐细胞排除 scGPT 预训练重叠。[训练与校准实现](../src/crlm_v2/models/fit_operator.py) · [原研究的暴露记录](../configs/static_exposure_ledger.json)
