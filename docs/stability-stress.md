# EP32 边界稳定性与多步梯度回归 Benchmark

这个 benchmark 与 `p50-corr`、`source-hotspot` 并列使用，面向 200B VLM EP32（256 专家、Top8、H3584、FFN1792，支持 4K `M=4096` 与 8K `M=8192`），专门复现并回归验收 256 卡整网及代码审查暴露出的**五类高危稳定性问题**：

1. **反向 `507014` `DB_SEQUENCE` 漏通知死锁**（Issue #40，Owner 卡与非 Owner 卡均可能单 worker 失步，导致 `DZ_DONE` 卡在 `62/64`、全 EP32 组超时）；
2. **多步连续训练下的非确定性漂移与 ~200 步 `grad_norm` 指数爆炸至 `INF`**（涵盖 `SymmBuffer` 跨步复用、`m=0` 空槽残留、`m<=32` 极小槽 MXFP8 scale / `dP` / `dW` 数值边界与副本权重/梯度归约）；
3. **稀疏按需 UDMA QP（`sparse4`）单对端突发流控与二分 peer-run 边界**（`87e55cd8`/`ebbbb38b`/`831f61db`：`sparseInFlightRows + 64 > noticeCapacity(192)` 触发波内 `flushUrmaCombine`、单对端 `sparseSinglePeer` 突发与 32 peer 超过 8-peer `pendingDx_` 窗口驱逐）；
4. **极端副本拓扑与空 Home 竞态**（整卡 8 个 home 专家全为 `m=0` 仅执行跨机客座副本、home 被全部迁空形成 `replicated_empty_home` 走 `SumTile`-from-zero 路径、单专家 4 路跨机拆分触发 `AssistSum`/`OwnerBusy`）；
5. **FP32 SwiGLU 直量化 MXFP8（`ad673704`）行/列尾块边界与 `1.15×` 旁路态↔多副本态反复翻转**（覆盖 `validRows` 奇偶、`32`/`64`/`128`/`256` 对齐边界、非 32 对齐客座副本以及单 `SymmBuffer` 上 identity bypass 与重度副本步间切换）。

---

## 十种压力模式

生成器 `stability_stress.py` 不依赖外部日志，直接按确定性种子构造严格合法的 `[32, M, 8]`（或 `[S, 32, M, 8]` / 变长 `.npz`）`int32` 路由，并内置 `routes.moon()` 副本放置、`StagedBackwardWavePlan<256>` 与稀疏/拓扑/量化边界离线审计：

| 模式 | 输出 shape | 覆盖边界 | 目标问题 |
|---|---|---|---|
| `tail-bidir` | `[32, M, 8]` | 同帧同时包含 **双向副本 Owner 卡**（默认 rank 17：导出跨机+机内副本、同时回流 192 行小副本）与 **非 Owner 副本接收卡**（默认 rank 18）；两卡均含 **83 行短尾主专家**（精确触发同一 AIC worker 连续满块→短尾块写 `DB_SEQUENCE`）、**连续 `m=0` 空槽**（跨专家延迟 `pendingDb` 边界）与 **`m=1/17/31` 极小专家** | 507014（B1/B3/B5）+ 单步极值 `dP/dW` 精度 |
| `borrow-hotspot` | `[32, M, 8]` | 保持与 `tail-bidir` **逐 bit 相同的全局专家直方图与完整 Top8 行多重集**，将目标短尾槽的 token **100% 集中到跨机远端 source rank**，同时保持早期大专家均匀分布以尽早产出可借用 `dW2/dW1/shared` 任务，最大化 `WaitDhpInput()` 借用与 `EVENT_ID7` 冲突概率 | 507014（B1/B2/B5） |
| `step-flip` | `[S, 32, M, 8]` | 连续 `S` 步（默认 8 步）交替切换 `tail-bidir` / `borrow-hotspot`，每步翻转主目标卡的 **Owner ↔ 非 Owner 角色**，并循环轮转同一物理槽位在 **热副本大槽 → `m=0` 空槽 → 83 行短尾槽 → 极小槽** 之间跳变，用于单 `SymmBuffer` 不重置连续复放 | 507014（B4 `Zero`/`RankFence`）+ **多步确定性与梯度稳定性（问题 2）** |
| `sparse-combine-burst` | `[32, M, 8]` | 在 MoonEP 激活基础上，把目标执行卡两个满 `M` 行主专家 **100% 集中到单一跨机 source rank**（4K 触发 ≥ 5 次、8K ≥ 10 次单四元组波内 `flushUrmaCombine` 与 `sparseSinglePeer` dX 突发）；同帧另设 **单 256 行 tile 覆盖全 32 个 source peer（8 行/peer）** 与 **32 行 1 行/peer** 专家，压测二分 peer-run 边界与 8-peer `pendingDx_` 窗口驱逐 | 稀疏 UDMA QP（`87e55cd8`/`ebbbb38b`/`831f61db`）流控、二分查找与 dX 窗口稳定性 |
| `all-home-empty-guest` | `[32, M, 8]` | Rank 20 **全部 8 个 home 专家严格为 `m=0`**（`min_home_rows == 0`）并承接 ≥ 4 个跨机客座副本；Rank 3 导出后产生 ≥ 3 个 **`home==0` 但远端客座 `>0` 的 `replicated_empty_home` 专家**；Rank 9 单个大专家跨 4 个远端节点 4 路拆分（`max_split_per_expert == 4`、`max_owner_copies >= 4`），4K 原生峰值 ≤ 78,080 | 空 home 范围释放、SumTile-from-zero 竞态、多槽稀疏权重 octet 拉取与 Owner `AssistSum` |
| `quant-edges` | `[32, M, 8]` | 单帧同时覆盖全部 22 个 MXFP8 列量化与 tile padding 关键行数 `{0,1,2,15,16,17,31,32,33,63,64,65,83,127,128,129,255,256,257,511,512,513}`，且 MoonEP 激活并生成 **奇数、非 32 对齐的客座副本** | FP32 SwiGLU→MXFP8 直量化（`ad673704`）奇偶行、32/64 scale 打包与尾块精度边界 |
| `bypass-flap` | `[S, 32, M, 8]` | 8 帧综合状态机循环（单 `SymmBuffer` 不重置）：`精确 1.15× identity bypass(0 副本)` → `阈值 +1 极小副本` → `all-home-empty-guest` → `sparse-combine-burst` → `精确 1.15× identity bypass(0 副本)` → `quant-edges` → `borrow-hotspot` → `tail-bidir` | 单 `SymmBuffer` 在旁路态↔重度副本态反复翻转下的 epoch、残留客座梯度与全边界综合压测 |
| `slot8-cyclic` | `[32, M, 8]` | **8/8 客座满槽饱和 + 4 机环形双向互借**：Rank 4 精确打满全部 8 个跨机客座槽（物理槽 `8..15`，`max_guest_slots == 8`）；4 个节点构成完整 `Node0→1→2→3→0` 跨机有向环（23 张双角色卡、40 个跨机副本、≥7 个 `replicated_empty_home`），4K `native_capacity <= 78,080`、8K `plan_peak <= 75,520` | 物理槽 15 off-by-one、`ForwardReplicaWindow` 3× octet GET 满载、`replicaPeers` 位图与 4 机环形流控死锁 |
| `longrun-cycle` | `[10, 32, M, 8]` | **10 步全谱系长稳循环包**（循环 100 遍即 1000 步长稳）：串联全部 8 类边界态（含 `slot8-cyclic` 与旁路态）+ 报告内置确定性 `straggler_jitter_schedule_1000`（每 25 步跨节点双慢卡 `0.5～8 ms` 抖动计划表） | 1000 步跨过历史 991 步 507014 故障门槛、SHMEM CQ rollover、慢卡错位竞态与 HBM/P99 漂移 |
| `varbs-cycle` | `.npz`（9 帧变长 `[32, M_i, 8]`） | 单 `SymmBuffer` 变长 BS 跳变序列（4K 默认 `[4096,3072,2048,4032,1024,4096,2113,63,4096]`；8K 默认 `[8192,6144,4096,8064,2048,8192,4161,63,8192]`），交错触发 active MoonEP 与 bypass，含非 64 对齐尾 batch | `bs < max_tokens` 导致 `ProgressiveFold`↔`FinalPacked` 与 `multiPeerDirect` 反复切换及 `SharedTokenQuantActivationFp32` `s.m % 64 != 0` 边界 |

> 注：4 物理槽布局（2 home + 2 guest）上的 `G2_SEQUENCE` 槽位别名边界（已在 `7c31051` 中通过 `a.experts >= 6U` 防护）不在 EP32 E256（16 物理槽）上触发，由算子仓库的 `test_g2_sequence_slot_isolation` 单独回归。

---

## 生成压力路由

### 1. 8K（对齐 256 卡 16K/CP8 整网每卡 8K 负载）

```bash
for MODE in tail-bidir borrow-hotspot sparse-combine-burst all-home-empty-guest quant-edges slot8-cyclic; do
  python stability_stress.py \
    --mode "$MODE" --tokens 8192 \
    --output "reference/routes/stability_${MODE//-/_}_8k.npy" \
    --report "reference/meta/stability_${MODE//-/_}_8k.json"
done

for MODE in step-flip bypass-flap; do
  python stability_stress.py \
    --mode "$MODE" --tokens 8192 --steps 8 \
    --output "reference/routes/stability_${MODE//-/_}_8k.npy" \
    --split-frames "reference/routes/stability_${MODE//-/_}_8k_frames" \
    --report "reference/meta/stability_${MODE//-/_}_8k.json"
done

python stability_stress.py \
  --mode longrun-cycle --tokens 8192 --steps 10 \
  --output "reference/routes/stability_longrun_cycle_8k.npy" \
  --split-frames "reference/routes/stability_longrun_cycle_8k_frames" \
  --report "reference/meta/stability_longrun_cycle_8k.json"

python stability_stress.py \
  --mode varbs-cycle --tokens 4096 \
  --output "reference/routes/stability_varbs_cycle_4k.npz" \
  --split-frames "reference/routes/stability_varbs_cycle_4k_frames" \
  --report "reference/meta/stability_varbs_cycle_4k.json"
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
- `tail-bidir` / `borrow-hotspot`：`routes.moon()` 满足 `dual_ranks >= 1`、`cross_replicas >= 1`、`small_replicas >= 1`、`zero_experts >= 4`、`tiny_experts_le32 >= 3`；`StagedBackwardWavePlan<256>` 离线重放确认目标 Owner 与非 Owner 卡均存在满块→短尾块（`any_full_to_tail_count == 7`，`borrow-hotspot` 下 `final_full_to_tail_count == 7`）与跨空槽边界（`cross_expert_deferred_holes >= 1`），且 `borrow-hotspot` 保持直方图与行多重集逐 bit 一致、`remote_blade_fraction == 1.0`；
- `sparse-combine-burst`：`max_single_peer_slot_rows == M`（4K 触发 ≥ 5 次、8K ≥ 10 次单四元组波内 `flushUrmaCombine`）、`max_distinct_peers_in_one_tile == 32`（超出 8-peer `pendingDx_` 窗口 4×）且 `one_row_per_peer_slots >= 1`；
- `all-home-empty-guest`：`min_home_rows == 0`（整卡 8 home 全空）、`max_guest_slots_on_empty_home_rank >= 4`、`replicated_empty_home_experts >= 3`（SumTile-from-zero 路径）、`max_split_per_expert >= 4`、`max_owner_copies >= 4`，4K `native_capacity <= 78080`；
- `quant-edges`：完整覆盖全部 22 个 MXFP8 列量化/对齐边界行数且 `non_32_aligned_guest_slots >= 1`；
- `step-flip` / `bypass-flap`：精确统计角色翻转、热槽→空槽/短尾槽翻转，以及 `identity-bypass (0 副本)` ↔ `active-replica` 往返翻转次数。

离线回归测试：

```bash
python -B -m unittest -v test_stability_stress test_source_hotspot test_protocol
```

---

## EP32 上机验证协议（覆盖五类高危问题）

生成的路由沿用 `p50-corr` 的 BF16 保存语义（`save_gmm1_output="bf16"`、`shared_gmm1_save_type="bf16"`，同时对 `quant-edges` 额外覆盖 `save_gmm1_output="none"` 重算路径）、FP32 `dW` / FP32 TopK (`dP`) 与 256/256 逐 bit 口径，建议按以下四项验收：

### 验收项 A：507014 死锁与单 Buffer 状态机压测

- 在 EP32 上使用同一 `SymmBuffer` 分别在 `LAUNCH_BARRIER=0` 和 `LAUNCH_BARRIER=1` 下（`on_demand` 稀疏 QP 与 `dense` 均测）执行：
  1. `borrow-hotspot`（4K & 8K，5 次预热 + 连续 200 轮正式）
  2. `step-flip`（4K & 8K，1 轮预热 + 8 帧循环 25 轮 = 200 步正式，**步间不重置 buffer**）
  3. `bypass-flap`（4K & 8K，1 轮预热 + 8 帧循环 25 轮 = 200 步正式，**步间不重置 buffer**，覆盖 1.15× 旁路态↔全空 home↔稀疏突发↔量化边界↔热点借用全切换）
- **通过标准**：0 次 `507014` 超时、0 次 `507015` 异常、0 次 `Hang`。

### 验收项 B：多步重复逐 bit 确定性（排查前 150 步漂移）

- 连续执行两遍完全相同的 `step-flip` 与 `bypass-flap` 8 步序列（相同初始权重/输入，单 `SymmBuffer` 复用），逐 step 记录 32 卡所有输出张量（`y`、`dx`、`dp`、`dw1`、`dw2`、`shared_dw1`、`shared_dw2`）的 SHA-256；
- **通过标准**：两遍对应 step、全部 32 卡、全部输出张量 **100% 逐 bit 一致**。若任意一遍出现漂移，立即记录首个分叉 step、rank 与张量名（重点盯 `dp`、`dw1`、`dw2`）。

### 验收项 C：边界槽位梯度精度与 200 步数值稳定性探针（排查 ~200 步 `grad_norm` 爆炸）

- 对 `step-flip`、`all-home-empty-guest`、`quant-edges`、`bypass-flap` 每一步检查（对比 BF16/FP32 reference，并可同步对照 **FlexBal ON vs Native W8A8**）：
  1. **空槽无残留检查**：所有 `m == 0` 物理槽（尤其是刚从上一步热副本槽翻为空槽的物理槽，以及 `all-home-empty-guest` 中全空 home 卡的 8 个 home 槽）的 `dw1`、`dw2` 最大绝对值必须严格为 **`0.0`**，不得残留上一步梯度；对于 `replicated_empty_home` 专家，归主后 `dw1`/`dw2` 必须与远端客座梯度精确一致且无晚清零竞态；
  2. **极小槽、奇数客座与 FP32 SwiGLU 直量化边界检查**：`quant-edges`（同时测 `save="bf16"` 与 `save="none"` 重算、`clamp=10.0` 与 `clamp=None`）与 `m == 1 / 17 / 31` 极小槽、奇数非 32 对齐客座槽、4 路拆分 Owner 归主槽的 `dp`、`dw1`、`dw2`、`dx` **0 NaN / 0 Inf**，且 `relative_l2` 满足门禁（`<= 0.02`），无单槽异常尖峰；
  3. **200 步连续探针**：循环执行 200 步 `step-flip` 与 `bypass-flap`（配合小步长权重更新模拟闭环），逐 step 记录 `dp_norm`、`dw1_norm`、`dw2_norm`、`dx_norm` 与 `nonfinite_count`，确认无异常尖刺或指数放大。

### 验收项 D：稀疏 UDMA QP 单对端突发与二分 peer-run 回归

- 在 `DEEPEP_MEGAMOE_UDMA_QP_MODE=on_demand`（默认 4-lane）下运行 `sparse-combine-burst`（4K & 8K，5 次预热 + 50 轮正式），并与 `DEEPEP_MEGAMOE_UDMA_QP_MODE=dense` 做逐 bit 对照；
- **通过标准**：0 次 SQ/notice 溢出或 `507014`/`507015`，`on_demand` 与 `dense` 的 32 卡 × 7 项输出/梯度 **100% 逐 bit 一致**，物理 QP 0 错误。

这个负载用于定位边界死锁、稀疏流控与多步数值稳定性问题，不能替代常规 `p50-corr` 性能口径。
