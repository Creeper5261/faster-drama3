# Hardware benchmarks · 硬件实测

[Run the test](benchmark.md#run-a-local-check) · [一键测速](benchmark.zh-CN.md#本地测速) · [Read the metrics](benchmark.md#reading-the-report) · [指标说明](benchmark.zh-CN.md#指标说明)

[4060 Laptop](#rtx-4060-laptop) · [4060 Ti](#rtx-4060-ti) · [5070](#rtx-5070) · [4090](#rtx-4090)

**Hot** · `bilingual-v1` · seed 17 · compact Tower · 512 positions · default voice

VRAM is the shared budget. PCM is median time to first audio. Total combines both streams. Stalls count requests that ran out of buffered audio (200 ms). **—** means no matching result.

显存预算由各路共享。首包取中位数，双路吞吐为两路合计。卡顿按 200 ms 缓冲耗尽的请求数统计。**—** 表示无同口径数据。

## RTX 4060 Laptop

Core i7-13650HX · 48 GB DDR5-4800 · 8 GB VRAM · [`6eee1e8`](https://github.com/Creeper5261/faster-drama3/commit/6eee1e821ce16c962a8ac785a8e9d1d3005d72db) · 12 Hot requests · [Results](https://github.com/Creeper5261/faster-drama3/commit/779ada8ddc0b8228ffe55735b8693e1d7958e721) · [Method](benchmark.md#q4_k-and-q8_0-routed-experts) / [方法](benchmark.zh-CN.md#专家量化对照)

### Windows

| VRAM<br>预算 | Experts<br>专家 | 1 · Whole<br>单路整句 | 1 · Steady<br>单路稳态 | 1 · PCM<br>单路首包 | 2 · Total<br>双路吞吐 | 2 · PCM<br>双路首包 | 2 · Stalls<br>双路卡顿 |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 GiB | Q4_K | 1.99× | 2.19× | 143 ms | 2.27× | 247 ms | 0/12 |
| 4 GiB | Q8_0 | 1.37× | 1.54× | 205 ms | 1.61× | 349 ms | 12/12 |
| 6 GiB | Q4_K | 2.15× | 2.37× | 142 ms | 2.46× | 230 ms | 0/12 |
| 6 GiB | Q8_0 | 1.53× | 1.73× | 209 ms | 1.83× | 325 ms | 8/12 |

### WSL2

| VRAM<br>预算 | Experts<br>专家 | 1 · Whole<br>单路整句 | 1 · Steady<br>单路稳态 | 1 · PCM<br>单路首包 | 2 · Total<br>双路吞吐 | 2 · PCM<br>双路首包 | 2 · Stalls<br>双路卡顿 |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 GiB | Q4_K | 1.78× | 1.95× | 155 ms | 2.07× | 272 ms | 0/12 |
| 4 GiB | Q8_0 | 1.30× | 1.45× | 215 ms | 1.56× | 372 ms | 12/12 |
| 6 GiB | Q4_K | 1.79× | 1.97× | 166 ms | 2.23× | 254 ms | 0/12 |
| 6 GiB | Q8_0 | 1.45× | 1.62× | 199 ms | 1.77× | 351 ms | 8/12 |

## RTX 4060 Ti

Core i5-12490F · 15,911 MiB RAM (WSL) · 16 GB VRAM · v0.1.1 · 12 Hot requests per run · [@BlacknoSheep · Issue #5](https://github.com/Creeper5261/faster-drama3/issues/5)

| VRAM<br>预算 | Experts<br>专家 | 1 · Whole<br>单路整句 | 1 · Steady<br>单路稳态 | 1 · PCM<br>单路首包 | 2 · Total<br>双路吞吐 | 2 · PCM<br>双路首包 | 2 · Stalls<br>双路卡顿 |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 GiB | Q4_K | 1.35× | 1.48× | 196 ms | 2.14× | 276 ms | 0/12 |
| 8 GiB | Q4_K | 1.97× | 2.18× | 145 ms | 2.42× | 235 ms | 0/12 |
| 12 GiB | Q4_K | 2.22× | 2.40× | 111 ms | 3.21× | 141 ms | 0/12 |

## RTX 5070

Core i5-14600KF · 32 GiB DDR4 · 12 GB VRAM · Windows · [@Shinki0325 · PR #1](https://github.com/Creeper5261/faster-drama3/pull/1) · [RC1 / RC4](benchmark.md#windows-measurements-on-a-desktop-rtx-5070) / [历史实测](benchmark.zh-CN.md#历史实测)

| VRAM<br>预算 | Experts<br>专家 | 1 · Whole<br>单路整句 | 1 · Steady<br>单路稳态 | 1 · PCM<br>单路首包 | 2 · Total<br>双路吞吐 | 2 · PCM<br>双路首包 | 2 · Stalls<br>双路卡顿 |
|---|---|---:|---:|---:|---:|---:|---:|
| — | — | — | — | — | — | — | — |

## RTX 4090

2 × Xeon Silver 4316 · 256 GB RAM · Linux · 12 Hot requests · [Results](https://github.com/Creeper5261/faster-drama3/commit/97d71069b36ad6150f21310614ea20a802220152) · [Method](benchmark.md#rtx-4090-with-a-22-gib-budget) / [方法](benchmark.zh-CN.md#专家量化对照)

| VRAM<br>预算 | Experts<br>专家 | 1 · Whole<br>单路整句 | 1 · Steady<br>单路稳态 | 1 · PCM<br>单路首包 | 2 · Total<br>双路吞吐 | 2 · PCM<br>双路首包 | 2 · Stalls<br>双路卡顿 |
|---|---|---:|---:|---:|---:|---:|---:|
| 22 GiB | Q4_K | 7.39× | 8.13× | 39 ms | 10.50× | 48 ms | 0/12 |
| 22 GiB | Q8_0 | 4.12× | 4.82× | 96 ms | 5.36× | 160 ms | 0/12 |

## Contribute · 参与测速

[Share a report](benchmark.md#share-a-result) or submit a PR editing **this file only**. Include a source link, hardware, OS, version, Hot request count and a row per budget and expert format. Match settings across both runs. Copy Whole and Steady from the single-stream **Hot** row, Aggregate and Stalled from the paired **Hot** row, and First PCM p50 from each.

可以直接[提交报告](benchmark.zh-CN.md#分享结果)，也可以提 PR，只需编辑**本文件**。附上来源、硬件、系统、版本和 Hot 请求数。每种显存预算和专家格式占一行，保持两组测试的其余设置一致。从单路 **Hot** 行取 Whole 和 Steady，从双路 **Hot** 行取 Aggregate 和 Stalled，首包分别取各自的 First PCM p50。
