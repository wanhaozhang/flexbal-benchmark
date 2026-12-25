# EP32 边界稳定性与多步梯度回归 Benchmark

这个 benchmark 与 `p50-corr`、`source-hotspot` 并列使用，面向 200B VLM EP32（256 专家、Top8、H3584、FFN1792，支持 4K `M=4096` 与 8K `M=8192`），专门复现并回归验收 256 卡整网暴露出的**两类高危稳定性问题**：

1. **反向 `507014` `DB_SEQUENCE` 漏通知死锁**（Issue #40，Owner 卡与非 Owner 卡均可能单 worker 失步，导致 `DZ_DONE` 卡在 `62/64`、全 EP32 组超时）；
2. **多步连续训练下的非确定性漂移与 ~200 步 `grad_norm` 指数爆炸至 `INF`**（涵盖 `SymmBuffer` 跨步复用、`m=0` 空槽残留、`m<=32` 极小槽 MXFP8 scale / `dP` / `dW` 数值边界与副本权重/梯度归约）。

---

## 三种压力模式

生成器 `stability_stress.py` 不依赖外部日志，直接按确定性种子构造严格合法的 `[32, M, 8]`（或 `[S, 32, M, 8]`）`int32` 路由，并内置 `routes.moon()` 副本放置与 `StagedBackwardWavePlan<256>` 离线审计：

| 模式 | 输出 shape | 覆盖边界 | 目标问题 |
|---|---|---|---|
| `tail-bidir` | `[32, M, 8]` | 同帧同时包含 **双向副本 Owner 卡**（默认 rank 17：导出跨机+机内副本、同时回流 192 行小副本）与 **非 Owner 副本接收卡**（默认 rank 18）；两卡均含 **83 行短尾主专家**（精确触发同一 AIC worker 连续满块→短尾块写 `DB_SEQUENCE`）、**连续 `m=0` 空槽**（跨专家延迟 `pendingDb` 边界）与 **`m=1/17/31` 极小专家** | 507014（B1/B3/B5）+ 单步极值 `dP/dW` 精度 |
| `borrow-hotspot` | `[32, M, 8]` | 保持与 `tail-bidir` **逐 bit 相同的全局专家直方图与完整 Top8 行多重集**，将目标短尾槽的 token **100% 集中到跨机远端 source rank**，同时保持早期大专家均匀分布以尽早产出可借用 `dW2/dW1/shared` 任务，最大化 `WaitDhpInput()` 借用与 `EVENT_ID7` 冲突概率 | 507014（B1/B2/B5） |
| `step-flip` | `[S, 32, M, 8]` | 连续 `S` 步（默认 8 步）交替切换 `tail-bidir` / `borrow-hotspot`，每步翻转主目标卡的 **Owner ↔ 非 Owner 角色**，并循环轮转同一物理槽位在 **热副本大槽 → `m=0` 空槽 → 83 行短尾槽 → 极小槽** 之间跳变，用于单 `SymmBuffer` 不重置连续复放 | 507014（B4 `Zero`/`RankFence`）+ **多步确定性与梯度稳定性（问题 2）** |

> 注：4 物理槽布局（2 home + 2 guest）上的 `G2_SEQUENCE` 槽位别名边界（已在 `7c31051` 中通过 `a.experts >= 6U` 防护）不在 EP32 E256（16 物理槽）上触发，由算子仓库的 `test_g2_sequence_slot_isolation` 单独回归。

---

## 生成压力路由

### 1. 8K（对齐 256 卡 16K/CP8 整网每卡 8K 负载）

```bash
python stability_stress.py \
  --mode tail-bidir --tokens 8192 \
  --output reference/routes/stability_tail_bidir_8k.npy \
  --report reference/meta/stability_tail_bidir_8k.json

python stability_stress.py \
  --mode borrow-hotspot --tokens 8192 \
  --output reference/routes/stability_borrow_hotspot_8k.npy \
  --report reference/meta/stability_borrow_hotspot_8k.json

python stability_stress.py \
  --mode step-flip --tokens 8192 --steps 8 \
  --output reference/routes/stability_step_flip_8k.npy \
  --split-frames reference/routes/stability_step_flip_8k_frames \
  --report reference/meta/stability_step_flip_8k.json
```

### 2. 4K（对齐 `p50-corr` 日常每卡 4K 负载）

将上述命令中的 `--tokens 8192` 替换为 `--tokens 4096` 即可。常用可选参数：

- `--tail-rows 83`：短尾余数（范围 `[1, 96]`，默认 `83`，对齐 256 卡实测 `8275 = 32*256 + 83`）；
- `--owner-rank 17` / `--non-owner-rank 18`：目标 Owner 双向卡与非 Owner 接收卡编号；
- `--seed 20261225`：随机种子。

---

## 离线校验与测试

生成前后脚本自动校验：

- `[32, M, 8]` / `[S, 32, M, 8]` `int32`、ID 在 `[0, 255]`、每 token 8 专家严格去重；
- `routes.moon()` 副本分配通过容量门禁，且同时满足 `dual_ranks >= 1`、`cross_replicas >= 1`、`small_replicas >= 1`、`zero_experts >= 4`、`tiny_experts_le32 >= 3`；
- `StagedBackwardWavePlan<256>` 精确离线重放确认目标 Owner 与非 Owner 卡均存在 **同一 worker 连续执行满块→短尾块**（`any_full_to_tail_count == 7`，且 `borrow-hotspot` 下短尾精确落于槽末 `final_full_to_tail_count == 7`）以及 **跨空槽边界**（`cross_expert_deferred_holes >= 1`）；
- `borrow-hotspot` 与 `tail-bidir` 的全局直方图与完整 Top8 行多重集逐 bit 一致，且短尾槽 `remote_blade_fraction == 1.0`；
- `step-flip` 报告精确统计 `owner_non_owner_role_flips`、`hot_to_empty_slot_flips`、`empty_to_short_tail_slot_flips`。

离线回归测试：

```bash
python -B -m unittest -v test_stability_stress test_source_hotspot test_protocol
```

---

## EP32 上机验证协议（同时验收两类问题）

生成的路由沿用 `p50-corr` 的 BF16 保存语义（`save_gmm1_output="bf16"`、`shared_gmm1_save_type="bf16"`）、FP32 `dW` / FP32 TopK (`dP`) 与 256/256 逐 bit 口径，建议按以下三项验收：

### 验收项 A：507014 死锁复现与清零对比（旧包 vs 新包）

- 在 EP32 上使用同一 `SymmBuffer` 分别在 `LAUNCH_BARRIER=0` 和 `LAUNCH_BARRIER=1` 下循环运行：
  1. `borrow-hotspot`（8K & 4K，连续 200 轮）
  2. `step-flip`（8K & 4K，8 帧循环 25 轮 = 200 步，**步间不重置 buffer**）
- **通过标准**：候选新包（含 `c84705f + 48368b8 + 42974d9 + 7c31051`）0 次 `507014` 超时、0 次 `Hang`。

### 验收项 B：多步重复逐 bit 确定性（排查前 150 步漂移）

- 连续执行两遍完全相同的 `step-flip` 8 步序列（相同初始权重/输入，单 `SymmBuffer` 复用），逐 step 记录 32 卡所有输出张量（`y`、`dx`、`dp`、`dw1`、`dw2`、`shared_dw1`、`shared_dw2`）的 SHA-256；
- **通过标准**：两遍对应 step、全部 32 卡、全部输出张量 **100% 逐 bit 一致**。若任意一遍出现漂移，立即记录首个分叉 step、rank 与张量名（重点盯 `dp`、`dw1`、`dw2`）。

### 验收项 C：边界槽位梯度精度与 200 步数值稳定性探针（排查 ~200 步 `grad_norm` 爆炸）

- 对 `step-flip` 每一步检查（对比 BF16/FP32 reference，并可同步对照 **FlexBal ON vs Native W8A8**）：
  1. **空槽无残留检查**：所有 `m == 0` 物理槽（尤其是刚从上一步热副本槽翻为空槽的物理槽）的 `dw1`、`dw2` 最大绝对值必须严格为 **`0.0`**，不得残留上一步梯度；
  2. **极小槽与 Owner 归主槽检查**：`m == 1 / 17 / 31` 极小槽与双向 Owner 归主槽的 `dp`、`dw1`、`dw2`、`dx` **0 NaN / 0 Inf**，且 `relative_l2` 满足门禁（`<= 0.02`），无单槽异常尖峰；
  3. **200 步连续探针**：循环执行 200 步 `step-flip`（可配合小步长权重更新模拟闭环），逐 step 记录 `dp_norm`、`dw1_norm`、`dw2_norm`、`dx_norm` 与 `nonfinite_count`，确认无异常尖刺或指数放大。

这个负载用于定位边界死锁与多步数值稳定性问题，不能替代常规 `p50-corr` 性能口径。
