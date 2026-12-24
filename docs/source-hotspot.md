# Source-rank hotspot benchmark

这个 benchmark 与 `p50-corr` 并列使用。它保留 EP32 P2 Small 的 shape、每个 rank 的 token 数和全局 TopK 专家直方图，只把包含指定专家的完整 TopK 行集中到较早的 source rank，用来暴露反向 dY Dispatch 的单源集中问题。

输入是 `[32, M, 8]` 的冻结路由数组。生成压力路由：

```bash
python source_hotspot.py \
  --input reference/routes/dev_p50.npy \
  --output reference/routes/source_hotspot.npy \
  --report reference/meta/source_hotspot.json \
  --hot-experts 0,1,2,3,4,5,6,7
```

生成的路由沿用 `p50-corr` 的 payload、镜像、容量、BF16 保存配置和计时协议，只替换 route 文件。建议同时生成 source-hotspot-balanced 作为对照，保持全局专家直方图不变并把 source 行随机打散。

需要采集每个 source rank 的 dY Dispatch 字节和 GET 次数，每个 AIV worker 的 dY Dispatch 字节和 GET 次数，每个 QP 的最大在途字节，dY Dispatch 尾点和首个 dHp ready 时间，反向及配对 kernel P50/P95、MFU，以及 256/256 逐 bit 输出校验。

这个负载用于定位通信调度问题，不能替代常规 `p50-corr`。
