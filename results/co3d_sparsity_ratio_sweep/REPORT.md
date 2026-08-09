# CO3Dv2 sparsity-ratio latency and memory sweep (corrected)

## Setup

- Fixed input: `CO3Dv2_sample/wineglass/589_88409_176220`, 32 frames
- Source resolution: **1056 × 1878**; model tensor: **[32, 3, 518, 518]**
- Target sparse ratios: **25%, 50%, 75%**; 24 global layers; fixed replay masks
- Dense baseline: **5 measured runs + 2 warmups**, reported once as a single baseline (not once per ratio)
- Sparse ratio points: one measured run for 25%/75%; ratio-50 reference uses the 5-run benchmark
- Peak memory: process-level `torch.cuda.max_memory_allocated()`

## Latency component breakdown

| Ratio | Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend | Prep |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | `dense` | 4169.16 | 437.63 | 464.94 | 2011.12 | 732.76 | 522.71 | 48.2% | - | - | - |
| 25% | `fp16_sparse` | 4164.69 | 329.72 | 463.58 | 2069.15 | 748.84 | 553.40 | 49.7% | 1543.5480842590332 | 1543.6030616760254 | 0.0549774169921875 |
| 25% | `int8_fp16_sparse` | 3696.17 | 340.39 | 528.07 | 1405.40 | 813.84 | 608.47 | 38.0% | 723.6621437072754 | 742.7504997253418 | 19.088356018066406 |
| 25% | `int8_fp8_sparse` | 3205.02 | 335.85 | 480.25 | 1188.96 | 643.99 | 555.96 | 37.1% | 539.5806436538696 | 567.3504018783569 | 27.769758224487305 |
| 50% | `fp16_sparse` | 3753.11 | 470.26 | 451.12 | 1616.16 | 691.13 | 524.45 | 43.1% | 1061.9494598388671 | 1062.0032684326172 | 0.05380859375 |
| 50% | `int8_fp16_sparse` | 3340.57 | 425.76 | 507.45 | 1096.65 | 748.65 | 562.07 | 32.8% | 470.02053089141845 | 488.6964984893799 | 18.675967597961424 |
| 50% | `int8_fp8_sparse` | 3114.85 | 441.76 | 461.62 | 921.33 | 751.23 | 538.91 | 29.6% | 327.00687980651855 | 354.340013885498 | 27.33313407897949 |
| 75% | `fp16_sparse` | 3508.38 | 292.49 | 516.38 | 1415.24 | 662.84 | 621.43 | 40.3% | 706.1493511199951 | 706.2026767730713 | 0.053325653076171875 |
| 75% | `int8_fp16_sparse` | 3108.61 | 481.78 | 455.05 | 762.04 | 885.09 | 524.64 | 24.5% | 205.63376140594482 | 223.90668869018555 | 18.272927284240723 |
| 75% | `int8_fp8_sparse` | 3135.57 | 549.24 | 497.24 | 854.30 | 643.37 | 591.41 | 27.2% | 195.53833675384521 | 222.43593835830688 | 26.89760160446167 |

## Peak memory

| Input configuration | Dense baseline | FP16 sparse | INT8-FP16 sparse | INT8-FP8 sparse |
|---|---:|---:|---:|---:|
| Dense baseline | 10.30 | - | - | - |
| 25% sparse ratio | - | 10.39 | 10.39 | 10.39 |
| 50% sparse ratio | - | 10.39 | 10.39 | 10.39 |
| 75% sparse ratio | - | 10.39 | 10.39 | 10.39 |

## Notes

- Dense is full attention and does not depend on sparsity ratio; it is shown only once conceptually as the averaged baseline.
- Ratio 25%/50%/75% correspond to measured mean actual sparsity approximately 25.02%/49.88%/74.71%.
- Peak memory is nearly unchanged at 32 frames because activation and head memory dominate the peak.

## Plots

- [Corrected component breakdown](component_breakdown.png)
- [Peak memory vs ratio](peak_memory.png)
- [Global-attention latency vs ratio](global_attention_latency.png)
