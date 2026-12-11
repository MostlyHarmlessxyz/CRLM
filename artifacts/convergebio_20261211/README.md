# ConvergeBio 冻结编码器的患者级基准

采用 ConvergeBio 公开的 Virtual Cell Patient 模型提取 512 维标本–谱系表示。该模型的架构受 PaSCient 启发，权重由 ConvergeBio 发布。Genentech 原版 PaSCient 的权重按作者申请流程获取。[ConvergeBio 模型与版本](https://huggingface.co/ConvergeBio/virtual-cell-patient/tree/cf1657235cb43a362522026e3b3cfad79691c973) · [PaSCient 官方说明](https://github.com/Genentech/pascient#request-model-weights)

| PairedBgMIL/PCA 与 Virtual Cell Patient 线性分类头 | 三谱系宏 AUROC［患者重采样 95% 区间］ | 可评分标本–谱系 / 总数 | 至少一个谱系判阳的正常供者 / 可评正常供者 |
|---|---:|---:|---:|
| ConvergeBio，两来源患者五折 | 0.832［0.764, 0.897］ | 221 / 243 | 14 / 15 |
| ConvergeBio，主要外部池 | 0.690［0.607, 0.793］ | 128 / 189 | 10 / 19 |
| 冻结 PairedBgMIL/PCA，主要外部池 | 0.777［0.733, 0.918］ | 107 / 189 | 3 / 19 |

外部池有 9 名可评分肿瘤供者。ConvergeBio 的 T/NK、髓系和 B／浆细胞 AUROC 分别为 0.765、0.728 和 0.575。各方法的总体指标取各自可评分的病灶。限制到与 PairedBgMIL/PCA 共同可评的髓系病灶后，只有 3 名患者，ConvergeBio 和 PCA 的 AUROC 分别为 0.889 和 0.778。正常供者判阳使用各自开发模型的零分数阈值。[外部指标](external_metrics.csv) · [共同病灶配对比较](common_lesions.json) · [冻结模型对照](../supplement_20261204/external_baselines/external_patient_benchmarks.csv)

## 模型与数据

开发队列为 GSE164522 和 GSE245552，主要外部池沿用原 M6 的 GSE225857、GSE315534 和 E-MTAB-11536 名单。本次补充比较在原 M6 开盲后进行。每个标本沿用 M2 的谱系门控和细胞数要求。表达在该文库的实测基因上归一化到每细胞总量 10,000 并取 log1p，再投影到模型顺序固定的 18,301 个基因，缺测基因按发布模型的输入约定填零。逐袋实测模型基因数随预测保存。[发布方输入说明](https://huggingface.co/datasets/ConvergeBio/virtual-cell-patient-example#preparing-your-own-dataset)

线性分类头使用全部合格细胞。细胞编码按至多 256 个细胞分批执行，随后在整袋细胞上做一次原模型注意力池化。每个谱系单独拟合 L2 逻辑回归（C = 1），只用训练患者的肿瘤标本拟合标准化和分类系数。同病灶的技术重复先平均，再按患者、组织、病灶分层赋权。开发结果来自原 JointDev 五折的留出患者。外部评分使用在全部开发患者上拟合的固定分类头。该任务以切除组织的原发灶和肝转移灶为标签。[开发折外预测](development_predictions.parquet) · [外部逐袋预测](external_predictions.parquet) · [开发分类头](development_heads.npz)

## 复算

从具备 M1、M2 和 M6 原评分输入的 V2.7 项目根目录执行。以下命令使用现有项目环境与 CPU。本次结果使用 Intel Arc A750，设备参数为 `--device xpu`。

```bash
uv pip install --python .venv-v2/bin/python transformers==4.57.6
revision=cf1657235cb43a362522026e3b3cfad79691c973
.venv-v2/bin/hf download ConvergeBio/virtual-cell-patient \
  --revision "$revision" --local-dir "artifacts/v2_cache/convergebio/$revision" \
  --include config.json modeling_virtual_cell.py model.safetensors gene_names.txt
.venv-v2/bin/crlm-v2 run-sandboxed --stage M4_TIER0_TIER1 -- \
  .venv-v2/bin/python scripts/supp_virtual_cell_patient.py development --device cpu
.venv-v2/bin/crlm-v2 run-sandboxed --stage M6 -- \
  .venv-v2/bin/python scripts/supp_virtual_cell_patient.py external --device cpu
```
