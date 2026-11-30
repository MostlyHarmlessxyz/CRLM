# Part 01（M0）：基础设施、操作系统级隔离、外部身份前置核验、`seed32/seed64` 与显式依赖验收制详规

> **所属阶段**：`M0`（执行顺序第 1 步，可立即启动）  
> **前置依赖**：无（基于 `V2` 分支干净起点）  
> **上级总纲**：[00_master_specification.md](file:///home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md) §0.3, §1.1, §1.2, §4.1  
> **核心目标**：建立操作系统级物理读隔离沙箱，固化兼容各第三方库位宽限制的 `derive_seed32()` / `derive_seed64()` 随机源适配器与三值逻辑门控配置，提前查清 `GSE225857` 临床身份映射与可估性上限，并落地按显式任务依赖集合调度的自动化测试框架。

---

## 1. 模块边界与拟建代码/配置清单

```text
configs/
├── datasets_v2.yaml                   # 九队列物理路径、角色、静态临床上限注册表
├── static_exposure_ledger.json        # 既往访问实录、V1复盘设计项、225857已知文献方向静态表
├── rng_adapters.yaml                  # 明确各下游组件绑定 seed32 / seed64 / uint63 规则表
├── stage_test_dag.yaml                # 显式阶段前置依赖与必过测试ID集合映射（非按数字比大小）
├── hgnc_canonical_v2026.parquet       # Ensembl ID -> Approved Symbol 唯一映射与SHA-256
├── gate_axis_g_gate.txt               # M0静态冻结的 ~18,000 共有核基因门控分母清单
├── frozen_lineage_gate.yaml           # M2 大谱系四步三值逻辑门控静态规则（含独立NK分支）
├── frozen_subpop_gates.yaml           # M3 细亚群三值逻辑门控规则（唯一标准枚举名）
└── allowed_ontologies.json            # MSigDB Hallmark / Reactome / GO:BP 与 OmniPath 冻结版本哈希

src/crlm_v2/
├── infra/
│   ├── sandbox_runner.py              # bwrap / OS 权限检查包装器（内核级屏蔽 vault_external/）
│   ├── firewall.py                    # guarded_open() 应用层路径审计与运行日志
│   ├── determinism.py                 # derive_seed64() / derive_seed32() / torch_generator() 与 AST 扫描
│   ├── stage_verifier.py              # 按 stage_test_dag.yaml 显式集合校验必过测试（禁空桩）
│   ├── provenance.py                  # provenance_dag.json 记录器与 verify_v2_integrity.py 引擎
│   └── backend_probe.py               # CPU vs Intel Arc A750 (XPU) FP32 (model.eval + inference_mode) 微基准
└── audit/
    ├── m0_external_identity_audit.py  # 专职做 GSE225857 身份链/单库表头可获得性与二项损耗核算
    └── m0_pascient_check.py           # 核查 PaSCient 预训练权重公开可下载性并登记状态

scripts/
└── m0_bootstrap_infra.py              # M0 一键初始化、元数据前置核验与 M0 测试验收入口

tests/
├── conftest.py                        # 微型合成 MTX / H5 / 合并补零矩阵夹具生成器
├── test_01_os_isolation_and_ledger.py # 对应总纲 Test 1（M0 必须实跑通过）
└── test_16_provenance_integrity.py    # 对应总纲 Test 16（M0 必须实跑通过）
```

---

## 2. 核心工程与科学实现规格

### 2.1 操作系统级读隔离与 `guarded_open()` 双重边界
1. **目录物理重组**：开发集目录 `data/raw/dev/{GSE245552, GSE164522}`；外部封存目录 `data/raw/vault_external/{GSE315534, GSE225857, E-MTAB-11536, GSE178318, GSE203608, GSE298084, GSE335552}`。
2. **内核级沙箱执行器（`sandbox_runner.py`）**：
   - `M1–M5`（按实际顺序涵盖 `M1, M2, M4, M3, M5`）所有分析脚本统一通过 `crlm-v2 run-sandboxed --stage <STAGE> <cmd>` 启动：使用 `bwrap` 仅绑定挂载 `src/`、`configs/`、`data/raw/dev/` 与 `artifacts/`，在内核命名空间视图下完全不挂载 `data/raw/vault_external/`、`~/.cache/crlm*` 及 `.git/refs/heads/main`（无命名空间权限时强制校验外部目录对当前运行 UID 不可读，否则拒绝启动）。
   - 统一重定向环境变量 `XDG_CACHE_HOME`、`TORCH_HOME`、`HF_HOME`、`NUMBA_CACHE_DIR` 至 `<repo>/artifacts/v2_cache/`。
3. **应用层审计（`firewall.py`）**：`guarded_open(path, stage)` 记录每次读取的文件路径与 SHA-256，拦截越界访问或 `git` 子进程调用。

### 2.2 `M0` 专设外部身份映射与可估性前置核验协议
- **严格允许边界**：`m0_external_identity_audit.py` 仅获准检查 GEO/BioStudies 临床表（S2–S4）、细胞 `meta.txt.gz` 身份标识列、作者公开 GitHub 脚本与归档目录文件头，**严禁读取任何候选基因表达值、计算 PT–LM 差值或运行模型**。
- **四项固定输出（写入 `artifacts/m0/external_feasibility_gate.json`）**：
  1. 核验 `GSE225857`“临床患者（`P0107..P1231`）$\leftrightarrow$ 取样事件 $\leftrightarrow$ 日期型样本码（含 `0816`）$\leftrightarrow$ 物理捕获文库”证据链，逐码标记 `TRACEABLE_UNIQUE` 或 `UNTRACEABLE_CODE_ONLY`；
  2. 核验 GEO/BioStudies/CNSA 是否提供原始单库特征表；
  3. 输出可追溯肿瘤配对上限 $N_{\text{pair,max}}$、四组织上限 $N_{Q,\text{max}}$（$\le 5$）及二项存活概率表 $P(n_Q \ge 3) = \sum_{k=3}^{N_{Q,\text{max}}}\binom{N_{Q,\text{max}}}{k}q^k(1-q)^{N_{Q,\text{max}}-k},\ q=(1-\eta)^4$（含 $\eta=10\% \Rightarrow 77.42\%,\ \eta=20\% \Rightarrow 33.42\%$）；
  4. 若核实 `GSE225857` 可追溯肿瘤对 $= 0$（仅剩 `315534` 3 对，$p_{\min}^{\text{1s}}=0.125$），在 `M0` 即亮出降级预警并锁定证据降级预案。

### 2.3 兼容第三方库位宽限制的随机源接口（修复 `64-bit seed -> sklearn InvalidParameterError`）
由于 `scikit-learn`（如 `1.8.0+` 的 `NMF`）要求整数 `random_state` 严格落在 32 位无符号范围 $[0, 2^{32}-1]$（`[0, 4294967295]`），传入 64 位整数会直接触发 `InvalidParameterError`，`determinism.py` 严格拆分并提供以下固定接口（映射规则同步写入 `configs/rng_adapters.yaml`，严禁调用方临时截断种子）：
```python
def _sha256_bytes(*tokens: object, master_seed: int = 20260201) -> bytes:
    payload = f"{master_seed}::" + "::".join(str(t) for t in tokens)
    return hashlib.sha256(payload.encode("utf-8")).digest()

def derive_seed64(*tokens: object, master_seed: int = 20260201) -> int:
    """返回 [0, 2**64 - 1]，专供 numpy PCG64 生成器。"""
    return int.from_bytes(_sha256_bytes(*tokens, master_seed=master_seed)[:8], "little", signed=False)

def derive_seed32(*tokens: object, master_seed: int = 20260201) -> int:
    """固定取前 4 字节返回 [0, 4294967295]，专供 scikit-learn / Scrublet / K-Medoids / XGBoost。"""
    return int.from_bytes(_sha256_bytes(*tokens, master_seed=master_seed)[:4], "little", signed=False)

def make_numpy_rng(*tokens: object, master_seed: int = 20260201) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(derive_seed64(*tokens, master_seed=master_seed)))

def make_torch_rng(device: str, *tokens: object, master_seed: int = 20260201) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(derive_seed64(*tokens, master_seed=master_seed) & ((1 << 63) - 1))
    return gen
```
- **组件绑定契约（写入 `configs/rng_adapters.yaml`）**：
  - `scikit-learn (NMF, LogisticRegression, LinearSVC, RandomForestClassifier)`、`XGBoost`、`Scrublet`、自定义/库 `K-Medoids` $\longrightarrow$ **一律传入 `derive_seed32(...)`**；
  - 单细胞抽样、`scGPT` `_digitize()` 分箱并列打破、`scGPT` `>1199` 截断、供体整群 Bootstrap、符号翻转蒙特卡洛、Xenium 图块置换 $\longrightarrow$ **一律传入局部 `make_numpy_rng(...)`（`PCG64`）**；
  - PyTorch 权重初始化与训练期超长袋子采样 $\longrightarrow$ **一律传入局部 `make_torch_rng(...)`**。
- **推理评估态契约**：所有 PyTorch 编码与评估入口（含 `backend_probe.py`）必须同时调用 `model.eval()`、`model.requires_grad_(False)` 与 `with torch.inference_mode():`（`float32`, `allow_tf32=False`）。

### 2.4 按显式依赖集合调度的分阶段测试制度（修复 `M4` 先于 `M3` 执行的编号冲突）
废除按数字比较 `--up-to MX` 的写法，在 `configs/stage_test_dag.yaml` 中显式定义与真实执行顺序 `M0 → M1–M2 → M4 → M3 → M5 → M6 → M7–M8` 完全一致的必过测试集合（目标集合内任何 `SKIPPED` 均判 `FAILED`；未列入当前目标集合的后续测试保持 `SKIPPED`，严禁写空测试）：
- `M0`: `[1, 16]`
- `M1_M2`: `[1, 4, 5, 16]`
- `M4_TIER0_TIER1`: `[1, 2, 3, 4, 5, 6, 7, 8, 9, 16]`（不依赖尚未执行的 `M3` 测试 `10, 12`！）
- `M4_TIER2`: `[1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 16]`
- `M3`: `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16]`
- `M5_FREEZE` & `M6`: `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]`（共 15 项全绿方可生成 `FREEZE_LOCK.json`）
- `M7_M8`: `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]`（全部 16 项合拢）。

---

## 3. `M0` 准出交付产物与放行门禁

- **必须完成**：全部 `configs/` 静态文件（含修复了三值逻辑与统一枚举名的 `frozen_subpop_gates.yaml` 及 `rng_adapters.yaml`）SHA-256 锁定；`external_feasibility_gate.json` 与 `hardware_parity_report.json` 生成；`crlm-v2 verify-stage --target M0`（`Test 1, 16` 加 `derive_seed32` 边界断言）100% 实跑通过。
