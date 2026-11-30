# Part 04（M4）：按需 `mmap` 缓存、`model.eval()` 确定性编码、三层递进小试与全谱基线详规

> **所属阶段**：`M4`（**执行顺序第 3 步**，紧接 `M1–M2` 之后、先于 `M3` 程序发现运行）  
> **前置依赖**：[Part 02 (M1–M2)](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/parts/part02_m1_m2_ingest_qc_and_lineage_gate.md)  
> **上级总纲**：[00_master_specification.md](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md) §1.3, §4.1, §4.2  
> **核心目标**：以按需惰性构建与 `mmap` 磁盘映射管理嵌入缓存，补齐 `model.eval()` 与逐细胞 `PCG64` 确定性分箱，严格按 **`Tier-0 单代表折资源小试 → Tier-1 全折核心三模型 → Tier-2 全谱基线`** 三层推进并锁定外层预测。

---

## 1. 模块边界与拟建代码清单

```text
src/crlm_v2/
├── encoders/
│   ├── fold_pca.py                    # T_k = T \ V_k 专属训练轴、512 HVG、精确PCA与Ridge-CPCA
│   ├── scgpt_deterministic.py         # model.eval() + 逐细胞PCG64 _digitize() + 十二元组缓存
│   └── lazy_mmap_cache.py             # 按 (train_axis_sha, repr_id) 惰性构建与 mmap 分块只读缓存
├── models/
│   ├── fit_operator.py                # 唯一算子 fit(T) -> Predictor_T（含双工作点与Platt）
│   ├── paired_bg_mil.py               # MeanPool / Linear-ABMIL / Gated-ABMIL / PairedMLP / Paired-ABMIL / PairedBgMIL / PanImmune
│   ├── classical_ml.py                # derive_seed32() ElasticNet / LinearSVM (OOF Platt) / RF / XGBoost
│   ├── mixmil_wrapper.py              # 对齐上游 qu_mu/qz_mu 袋效应缩放（正方差对值 + 零方差回退）
│   ├── hacta_wrapper.py               # 折内细聚类质心拟合的 Hierarchical MIL (HA & CTA)
│   ├── scpanel_wrapper.py             # 100% 内折隔离单变量初筛 + SVM-RFE 选 k + 内层 OOF Platt
│   ├── scmild_wrapper.py              # T1 真原版 AENB-scMILD 与 T2 显式异名 Continuous-scMILD-Adapter
│   └── shortcut_controls.py           # Composition-Only / Technical-Only / MissingMask-Only 负对照
└── cli/
    └── predict_cli.py                 # crlm-v2 predict 统一新患者冻结推理入口

scripts/
├── m4_tier0_resource_pilot.py         # Tier-0：单代表折 + 小规模 scGPT 资源实测门禁
├── m4_tier1_core_models.py            # Tier-1：全折核心三模型闭环
└── m4_tier2_full_baselines.py         # Tier-2：双表全谱基线与推理 CLI

tests/
├── test_02_holdout_dependency_scope.py# 2A (外层 D_f) 与 2B (内层 V_k 固定 (k, gamma))
├── test_03_loco_cold_cache.py
├── test_06_fit_T_eval_and_digitize.py # 含 seed32 边界、model.eval() 关闭 Dropout 与分箱重排不变
├── test_07_pt18_zero_safe_losses.py
├── test_08_sens50_and_working_points.py
├── test_09_cpca_and_scgpt_gates.py
└── test_11_mixmil_and_common_lesions.py
```

---

## 2. 惰性 `mmap` 表征缓存架构（删除未实测容量与速度承诺）

由于单份 100,000 细胞 × 512 维 `float32` 矩阵即占约 `195.3 MiB`，若在编码小试前一次性预生成全部 65 个内折副本会造成数 GB 至十余 GB 的磁盘与内存压力。因此改为**按需惰性构建 + 内存映射只读共享（`lazy_mmap_cache.py`）**：
1. **惰性去重索引**：缓存键按 `(train_axis_k_sha, representation_spec_sha)` 索引——若两个不同切分恰共享同一训练基因轴（如 `Dev245` 全同 29,569 轴下的 `scGPT` 单细胞编码！），底层物理文件自动复用同一份只读 `.npy`（`np.load(..., mmap_mode='r')`）加行偏移索引表 `bag_slices.parquet`，绝不重复编码或全量拷入常驻内存。
2. **训练激活内存控制**：32 组超参网格循环共享同一 `mmap` 句柄，不再在文档中预设未经实测的“数 MB / 百毫秒”数字，一切容量与耗时以 `Tier-0` 实测报告为准。

---

## 3. `model.eval()` 确定性编码、内外层依赖边界与双工作点

### 3.1 `model.eval()` 与逐细胞独立 `PCG64` 分箱（`scgpt_deterministic.py`）
1. **显式评估态锁定**：由于 `torch.inference_mode()` 不会自动关闭模型中的 `Dropout` 层，所有编码器（`scGPT`）及全部神经网络模型（`PairedBgMIL`, `ABMIL`, `HA/CTA`, `scMILD`）在提取嵌入或执行验证/测试前向时，**必须显式调用**：
   ```python
   model.eval()
   model.requires_grad_(False)  # 针对冻结编码器初始化时永久锁定；训练模型在 eval 阶段搭配 inference_mode()
   ```
   并在已有跨批次/打乱细胞顺序一致性检查中直接验证开启 Dropout 层的模型在 `eval()` 下输出逐位一致。
2. **逐细胞确定性分箱与截断**：使用 `make_numpy_rng("digitize_v1", cohort_id, library_uid, barcode, train_axis_k_sha)` 替代上游全局 `np.random.rand()`，用 `make_numpy_rng("trunc_v1", ...)` 处理 `>1199` 非零词表基因截断，完整写入十二元组缓存身份。

### 3.2 内外层留出扰动不变性的两级精确断言（`test_02`）
- **断言 2A（扰动外层留出 $D_f$）**：清空缓存篡改 $D_f$，整个 `fit(D_{-f})` 的全部 5 个成员、OOF 分数、$\gamma^*$ 与 `(a_T, c_T)` 逐字节不变；
- **断言 2B（扰动内层留出 $V_k$）**：固定折划分与固定 `(k, gamma)` 篡改 $V_k$，**仅第 $k$ 个成员（训练于 $T\setminus V_k$）的专属训练轴、预处理与权重逐字节不变**，其余成员 $j\neq k$、OOF 输出、$\gamma^*$ 与校准器允许正常改变。

### 3.3 零点主工作点 + 开发 OOF `75%` 同敏感度辅助工作点
在 `fit(T)` 内同时冻结：① 原始零点 $\tau_{\text{raw,0}} = 0.0$；② 开发内层 OOF 上达成加权 `LM` 敏感度 $\ge 0.75$ 的最大原始分阈值 $\tau_{\text{raw,sens75}}(T)$。外部评估严禁重调阈值，同步报告两工作点下的实际 `LM` 敏感度与正常组织判阳率。

---

## 4. 三层递进执行与门禁（`Tier-0 → Tier-1 → Tier-2`）

1. **`M4-Tier0`（真正的单折资源与编码小试——最先运行！）**：
   - **范围严格收窄**：仅取 **`JointDev_5Fold` 第 1 外层折的单个代表谱系（`Myeloid`）** 跑通 `PCA-32` 下 `MeanPool → Paired-ABMIL → PairedBgMIL` 32 网格训练，并对 **2,000 个细胞样本 + 该单折** 实测确定性 `scGPT` 编码（验证 `model.eval()` 重排恒等、缓存命中、单细胞耗时、单折磁盘占用 MiB 与 CPU/XPU 峰值内存 RSS）。
   - **Tier-0 放行门禁**：生成 `artifacts/m4/tier0_resource_pilot.json`，确认内存无溢出、推算全量编码与训练总时长合理，且 `{Test 1..9, 16}` 全部实跑通过后，才允许构建其余折缓存并进入 `Tier-1`！
2. **`M4-Tier1`（核心三模型全折闭环）**：
   在 `JointDev_5Fold`、`Dev245_5Fold` 与 `LOCO` 三谱系上跑完 `PCA-32` 与 `scGPT-512` 的核心三模型（`MeanPool-Linear → Paired-ABMIL → PairedBgMIL`），核验全折覆盖率与背景压降表现。
3. **`M4-Tier2`（全谱对比基线与 CLI 收口）**：
   展开其余全部基线（`ElasticNet/SVM/RF/XGB`、`MixMIL`、`HA/CTA`、内折隔离 `scPanel`、表 T1 原版 `AENB-scMILD`、表 T2 `Continuous-scMILD-Adapter` 及三项捷径负对照），通过 `crlm-v2 verify-stage --target M4_TIER2`（合拢 `Test 11`），锁定全部 `M4` 外层预测与基因归因供下一步 `Part 03 (M3)` 读取。
