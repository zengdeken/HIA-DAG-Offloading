# 实证参数报告（由真实 trace 提取）

生成时间：2026-11-13。所有数字由 `extract_params.py` 从原始 CSV 计算，非引自论文文字。

## 1. 任务计算量（MR-Leo, Toczé et al., Zenodo 3974220）

- 样本：37,523 个任务，来自 15 路并发流，时长 164.5 s
- 指令数（百万）：p10 155.2 / p50 242.1 / p90 317.6 / mean 233.0 / max 564.2
- 上行数据量：恒为 41,000 bytes（30 fps 视频帧）
- 截止期：33 ms（30 fps 硬实时）
- 聚合到达率 228.15 tasks/s -> **单用户 15.21 tasks/s**（已除以 15 路并发）

## 2. 无线带宽（Raca et al., Zenodo 1219679）

- 文件数：135，采样点 174,523（1 Hz）
- DL kbps：p5 0 / p50 5,370 / p95 41,503 / 零值占比 10.5%
- UL kbps：p50 107

## 3. 边缘节点相对算力（Mehran et al., Zenodo 7311294）

微服务执行时间中位数（秒）：

| microservice | D01 (x86 12C) | Jetson Nano | RPi 4 |
|---|---|---|---|
| Encoding | 3.03 | 16.25 | 23.09 |
| Framing | 26.00 | 108.00 | 128.00 |
| Training | 47.15 | 405.95 | 470.03 |
| Inference | 0.24 | 1.22 | 1.04 |

- Jetson Nano 相对 D01 慢 **5.25×**；RPi 4 慢 **6.28×**
- 节点间 RTT：中位数 0.502 ms；链路带宽中位数 846 Mbps

## 4. 用于仿真的映射

| 合成参数 | 替换为 | 数值 |
|---|---|---|
| cycles_range（Gcycles）| MR-Leo 指令数经验分布 | p50 0.24 Gcycle @1GHz 等效 |
| input_size_range（MB）| MR-Leo 上行字节 | 0.0410 MB |
| 带宽（Mbps）| LTE DL trace 回放 | p50 5.4 Mbps |
| 任务到达率 | MR-Leo 单用户折算 | 15.21 tasks/s |
| 截止期松紧 | MR-Leo 死线 33 ms | 见配置 |
| 异构算力比 | Jetson/RPi 实测 | 1 : 0.19 : 0.16 |

## 5. 诚实限制（写入论文 Limitations）

1. 指令数取自 i7-8550U + Xeon 服务器；折算到 Jetson/RPi 依赖 IPC 假设，未在目标硬件重新 profile。
2. MR-Leo 为 15 路并发聚合，本文按 1/15 折算单用户到达率；用户间相关性未建模。
3. 节点间带宽/时延仅覆盖 D02→D01 一对 x86 节点，Jetson 与 RPi 之间无实测，该部分用千兆局域网假设。
4. LTE trace 采集自爱尔兰都柏林城区移动场景，不含 5G；时延用固定 backhaul 常数近似。
5. 未做实机部署；本工作为 trace 驱动的仿真。