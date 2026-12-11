# 评估报告

- checkpoint: `runs/ft_pop909_t18_aug6/checkpoints/best.pt`
- 模型: transformer / 2.70M 参数 / 6 层 / d=192 / remi 词表 206
- test 集似然: NLL 1.2195 / PPL 3.3855
- 评估规模: 18 首 test 曲目，prompt=128 tokens，续写 896 tokens，采样 {'temperature': 1.0, 'top_k': 40, 'top_p': 0.95, 'repetition_penalty': 1.05, 'constrained': True}

## 1. 与参考集对比（95% bootstrap CI）

### model vs reference

| 指标 | 组 | 参考集 mean±std | 生成集 mean±std | Δ | 95% CI | 显著 | 方向 |
|---|---|---|---|---|---|---|---|
| pitch_class_entropy | tonal | 0.7858±0.0669 | 0.8661±0.0528 | +0.0803 | [+0.0398, +0.1193] | 是 | — |
| scale_consistency | tonal | 0.8637±0.0929 | 0.8376±0.0726 | -0.0260 | [-0.0883, +0.0317] | 否 | ↑好 |
| key_strength | tonal | 0.8127±0.094 | 0.8±0.0726 | -0.0128 | [-0.0673, +0.0473] | 否 | ↑好 |
| groove_consistency | rhythm | 0.8382±0.1428 | 0.8841±0.1015 | +0.0460 | [-0.0089, +0.1015] | 否 | — |
| empty_beat_rate | rhythm | 0.0926±0.1137 | 0.1512±0.1634 | +0.0586 | [+0.0029, +0.1248] | 是 | — |
| duration_entropy | rhythm | 0.2579±0.0942 | 0.1845±0.0996 | -0.0733 | [-0.1377, -0.0140] | 是 | — |
| mean_duration_steps | rhythm | 3.513±2.0614 | 3.7427±2.7076 | +0.2297 | [-0.7136, +1.3622] | 否 | — |
| ioi_entropy | rhythm | 0.1821±0.0756 | 0.1363±0.098 | -0.0458 | [-0.0942, +0.0017] | 否 | — |
| mean_ioi_steps | rhythm | 2.6606±1.181 | 2.9216±1.6533 | +0.2611 | [-0.1974, +0.7694] | 否 | — |
| chord_rate | texture | 0.5595±0.2301 | 0.508±0.2674 | -0.0515 | [-0.1579, +0.0698] | 否 | — |
| mean_polyphony | texture | 2.0125±0.5198 | 2.0525±0.7163 | +0.0401 | [-0.2445, +0.3410] | 否 | — |
| harsh_interval_rate | texture | 0.0366±0.0551 | 0.0474±0.0303 | +0.0108 | [-0.0214, +0.0397] | 否 | ↓好 |
| mean_abs_interval | melody | 9.793±5.394 | 7.8486±4.0284 | -1.9444 | [-4.0053, -0.1066] | 是 | — |
| leap_rate | melody | 0.4823±0.1726 | 0.5336±0.1846 | +0.0513 | [-0.0376, +0.1444] | 否 | — |
| interval_entropy | melody | 0.6712±0.1132 | 0.7675±0.0873 | +0.0963 | [+0.0473, +0.1494] | 是 | — |
| repetition_rate | structure | 0.3077±0.2123 | 0.0231±0.038 | -0.2846 | [-0.3860, -0.1854] | 是 | — |
| novelty | structure | 0.6923±0.2123 | 0.9769±0.038 | +0.2846 | [+0.1817, +0.3760] | 是 | — |
| bar_similarity | structure | 0.7406±0.1143 | 0.7045±0.1491 | -0.0361 | [-0.1012, +0.0244] | 否 | — |
| motif_reuse | structure | 0.8667±0.0678 | 0.7905±0.2115 | -0.0762 | [-0.1744, +0.0006] | 否 | — |
| compression_ratio | structure | 0.5296±0.1295 | 0.7297±0.083 | +0.2001 | [+0.1290, +0.2779] | 是 | ↓好 |
| notes_per_bar | density | 12.7014±5.6257 | 11.9499±7.5963 | -0.7514 | [-3.2895, +2.2614] | 否 | — |
| pitch_range | tonal | 45.0556±9.5145 | 45.7222±12.208 | +0.6667 | [-5.8333, +7.7222] | 否 | — |
| mean_pitch | tonal | 60.6461±6.1427 | 55.6968±6.6593 | -4.9493 | [-7.7445, -2.1665] | 是 | — |
| velocity_mean | expression | 102.4835±8.1981 | 103.4691±6.8363 | +0.9856 | [-0.0222, +2.5963] | 否 | — |
| velocity_std | expression | 1.6301±4.1957 | 1.413±4.7696 | -0.2170 | [-1.7233, +0.9411] | 否 | — |
| velocity_entropy | expression | 0.0275±0.0752 | 0.0211±0.0711 | -0.0063 | [-0.0305, +0.0134] | 否 | — |

## 2. 基线对比（均值）

| 指标 | 参考 | model | random | unigram | markov |
|---|---|---|---|---|---|
| pitch_class_entropy | 0.786 | 0.866 | 0.617 | 0.982 | 0.953 |
| scale_consistency | 0.864 | 0.838 | 0.715 | 0.679 | 0.695 |
| key_strength | 0.813 | 0.800 | 0.559 | 0.738 | 0.704 |
| groove_consistency | 0.838 | 0.884 | 0.817 | 0.844 | 0.814 |
| empty_beat_rate | 0.093 | 0.151 | 0.769 | 0.683 | 0.405 |
| duration_entropy | 0.258 | 0.185 | 0.449 | 0.374 | 0.376 |
| mean_duration_steps | 3.513 | 3.743 | 27.885 | 2.525 | 2.632 |
| ioi_entropy | 0.182 | 0.136 | 0.146 | 0.722 | 0.530 |
| mean_ioi_steps | 2.661 | 2.922 | 5.046 | 10.923 | 5.741 |
| chord_rate | 0.559 | 0.508 | 0.667 | 0.657 | 0.534 |
| mean_polyphony | 2.012 | 2.053 | 3.149 | 2.220 | 1.880 |
| harsh_interval_rate | 0.037 | 0.047 | 0.176 | 0.168 | 0.165 |
| mean_abs_interval | 9.793 | 7.849 | 9.908 | 11.723 | 15.957 |
| leap_rate | 0.482 | 0.534 | 0.571 | 0.747 | 0.793 |
| interval_entropy | 0.671 | 0.767 | 0.183 | 0.902 | 0.806 |
| repetition_rate | 0.308 | 0.023 | 0.000 | 0.000 | 0.000 |
| novelty | 0.692 | 0.977 | 0.944 | 1.000 | 1.000 |
| bar_similarity | 0.741 | 0.704 | 0.036 | 0.151 | 0.379 |
| motif_reuse | 0.867 | 0.791 | 0.003 | 0.526 | 0.648 |
| compression_ratio | 0.530 | 0.730 | 0.944 | 0.825 | 0.880 |
| notes_per_bar | 12.701 | 11.950 | 2.365 | 3.088 | 4.773 |
| pitch_range | 45.056 | 45.722 | 49.889 | 49.944 | 55.111 |
| mean_pitch | 60.646 | 55.697 | 78.924 | 67.132 | 61.719 |
| velocity_mean | 102.484 | 103.469 | 65.062 | 95.696 | 97.047 |
| velocity_std | 1.630 | 1.413 | 24.957 | 18.795 | 18.512 |
| velocity_entropy | 0.027 | 0.021 | 0.266 | 0.280 | 0.276 |

## 3. 分布距离（生成集 vs 参考集）

| 指标 | 值 |
|---|---|
| pc_js | 0.0433 |
| interval_js | 0.0445 |
| duration_js | 0.0946 |
| velocity_js | 0.0231 |
| pc_hist_intersection | 0.7869 |
| mean_pitch_shift | -4.57 |

## 4. 调性分布

- reference: C major×5, G minor×3, A minor×2, A major×2, C# minor×1
- model: A# major×4, F major×2, G# major×2, C minor×1, C# major×1
- random: B minor×3, F major×2, A minor×2, E major×2, G# minor×1
- unigram: A minor×5, G major×5, C major×2, F major×2, D minor×2
- markov: D major×6, A minor×4, D minor×3, C major×2, G major×1

## 5. 失效告警

- 无

## 6. 复现

```bash
python scripts/evaluate.py --checkpoint runs/ft_pop909_t18_aug6/checkpoints/best.pt --out reports/ft_pop909_t18_aug6
```

## 7. 图

（轻量化归档仅保留文本与 JSON 指标；如需本地生成钢琴卷帘与柱状图，请在仓库根目录执行上方 `scripts/evaluate.py` 复现命令。）