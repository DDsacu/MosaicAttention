# VGGT global-attention latency vs input sequence length

The previous 4-frame kitchen result is included for reference. The corrected new measurements use all supported images: kitchen = 25 frames, room = 8 frames. Each run uses 3 measured runs, 1 warmup, 24 global layers, and a fixed replay mask (`run_selector_on_replay=False`).

## E2E and global-attention share

| Dataset | Input shape | Mode | Frames | Full ms | Global attn ms | Global share | Kernel ms | Backend total ms | Prep ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| kitchen 4-frame previous | `[4, 3, 350, 518]` | `dense` | 4 | 154.316 | 26.619 | 17.2% | - | - | - |
| kitchen 4-frame previous | `[4, 3, 350, 518]` | `fp16_sparse` | 4 | 159.789 | 31.616 | 19.8% | 8.759 | 8.813 | 0.054 |
| kitchen 4-frame previous | `[4, 3, 350, 518]` | `int8_fp16_sparse` | 4 | 158.280 | 30.175 | 19.1% | 2.951 | 7.424 | 4.473 |
| kitchen 4-frame previous | `[4, 3, 350, 518]` | `int8_fp8_sparse` | 4 | 158.104 | 29.946 | 18.9% | 2.195 | 7.224 | 5.03 |
| kitchen all 25 frames | `[25, 3, 350, 518]` | `dense` | 25 | 1256.669 | 462.783 | 36.8% | - | - | - |
| kitchen all 25 frames | `[25, 3, 350, 518]` | `fp16_sparse` | 25 | 1202.842 | 409.276 | 34.0% | 220.47070916493735 | 220.52845859527588 | 0.057749430338541664 |
| kitchen all 25 frames | `[25, 3, 350, 518]` | `int8_fp16_sparse` | 25 | 1081.564 | 287.208 | 26.6% | 89.71304519971211 | 98.20615418752034 | 8.493108987808228 |
| kitchen all 25 frames | `[25, 3, 350, 518]` | `int8_fp8_sparse` | 25 | 1063.250 | 268.691 | 25.3% | 67.79097588857015 | 79.50670949618022 | 11.715733607610067 |
| room all 8 frames | `[8, 3, 392, 518]` | `dense` | 8 | 355.129 | 85.252 | 24.0% | - | - | - |
| room all 8 frames | `[8, 3, 392, 518]` | `fp16_sparse` | 8 | 370.402 | 87.145 | 23.5% | 31.877535820007324 | 31.932117184003193 | 0.05458136399586996 |
| room all 8 frames | `[8, 3, 392, 518]` | `int8_fp16_sparse` | 8 | 340.816 | 70.082 | 20.6% | 12.985119978586832 | 15.03596798578898 | 2.0508480072021484 |
| room all 8 frames | `[8, 3, 392, 518]` | `int8_fp8_sparse` | 8 | 338.895 | 68.214 | 20.1% | 9.84865066409111 | 13.036106626192728 | 3.1874559621016183 |

## Main findings

- Kitchen grows from 4 to 25 frames: dense global attention rises from 26.6 ms to 462.8 ms, and its E2E share rises from 17.2% to 36.8%.
- On 25 kitchen frames, INT8-FP16 and INT8-FP8 reduce E2E latency because the larger global-attention workload amortizes quantization overhead.
- With all 8 room frames, dense global attention is 85.3 ms / 355.1 ms = 24.0% of E2E. Its lower spatial/token workload than kitchen means sparse quantization overhead is less well amortized.
- Global-attention numbers cover the attention module calls across all 24 global blocks; the global-block MLP portions are included in `Other`.

## Visualizations

- [Global attention share plot](global_attention_share.png)
- [E2E latency plot](e2e_allframes.png)
- [Kitchen all-frame report](../vggt_allframes_kitchen_breakdown/REPORT.md)
- [Room all-frame report](../vggt_allframes_room_breakdown/REPORT.md)
- [Breakdown script](../../benchmarks/latency_breakdown.py)
