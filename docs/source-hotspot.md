# Source-rank hotspot benchmark

这个 benchmark 与 `p50-corr` 并列使用。它保留 EP32 P2 Small 的 shape、每个 rank 的 token 数和全局 TopK 专家直方图，只把包含指定专家的完整 TopK 行集中到较早的 source rank，用来暴露反向 dY Dispatch 的单源集中问题。

输入是 `[32, M, 8]` 的冻结路由数组（EP32、256 个路由专家、Top8，`M=4096` 为 4K、`M=8192` 为 8K），必须是无符号或有符号整数类型，专家 ID 在 `[0, 255]` 内，且每个 token 的 8 个专家互不重复。生成器不修改每行内部的 Top8 槽位顺序，只按完整 token 行在 source rank 之间重排。

生成压力路由：

```bash
python source_hotspot.py \
  --input reference/routes/dev_p50_corr.npy \
  --output reference/routes/source_hotspot.npy \
  --report reference/meta/source_hotspot.json \
  --hot-experts 0,1,2,3,4,5,6,7 \
  --seed 20261224
```

8K 输入使用同样的 `[32, 8192, 8]` 路由数组即可，不需要改变参数。若输入是 `.npz` 归档（例如 `p50_8k.npz` 的 `routes` 键），先将其展开为 `.npy` 数组后再传入；脚本会拒绝无法静态加载的 `.npz`。默认 `--hot-experts 0,1,2,3,4,5,6,7`，默认 `--seed 20261224`。

## 校验与输出

生成前后都会校验：

- 输入与输出必须是 `[32, M, 8]` 的 `int32`，TopK 行内去重，ID 在 `[0, 255]` 内；
- 输出与输入的全局专家直方图完全相同；
- 输出与输入的完整 TopK 行多重集完全相同（包含槽位顺序）；
- `--hot-experts` 不能为空、不能越界，且路由中必须至少有一行命中热点专家；否则直接报错，不再静默退化为全局随机打散。

报告中的统计字段：

- `hot_rows_by_source_rank`：每个 source rank 上包含任一热点专家的 token 行数（按完整 TopK 行计数）；
- `hot_rank_peak` / `hot_rank_median` / `hot_rank_mean`：上述 token 行数的峰值、中位数和均值；
- `hot_expert_entries_by_source_rank` / `hot_expert_entries_peak`：每个 source rank 上热点专家的 TopK 条目数，便于与旧报告对照；
- `global_expert_histogram`：全局 256 专家直方图。

生成的路由沿用 `p50-corr` 的 payload、镜像、容量、BF16 保存配置和计时协议，只替换 route 文件。全局专家直方图不变，因此 MoonEP/容量计算不变；变化的只是 source-rank 来源分布以及由它派生的 peer 流量矩阵。建议同时生成 source-hotspot-balanced 作为对照，保持全局专家直方图不变并把 source 行随机打散。

离线测试：

```bash
python -B -m unittest -v test_source_hotspot test_protocol
```

需要采集每个 source rank 的 dY Dispatch 字节和 GET 次数，每个 AIV worker 的 dY Dispatch 字节和 GET 次数，每个 QP 的最大在途字节，dY Dispatch 尾点和首个 dHp ready 时间，反向及配对 kernel P50/P95、MFU，以及 256/256 逐 bit 输出校验。

这个负载用于定位通信调度问题，不能替代常规 `p50-corr`。
