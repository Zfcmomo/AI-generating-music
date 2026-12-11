# 评估报告

- checkpoint: `runs/scratch_t18_aug6/checkpoints/best.pt`
- 模型: transformer / 2.70M 参数 / 6 层 / d=192 / remi 词表 206
- test 集似然: NLL 1.5109 / PPL 4.5306
- 评估规模: 18 首 test 曲目，prompt=128 tokens，续写 896 tokens，采样 {'temperature': 1.0, 'top_k': 40, 'top_p': 0.95, 'repetition_penalty': 1.05, 'constrained': True}

## 1. 与参考集对比（95% bootstrap CI）

### model vs reference

| 指标 | 组 | 参考集 mean±std | 生成集 mean±std | Δ | 95% CI | 显著 | 方向 |
|---|---|---|---|---|---|---|---|
| pitch_class_entropy | tonal | 0.7858±0.0669 | 0.9465±0.0369 | +0.1607 | [+0.1285, +0.1947] | 是 | — |
| scale_consistency | tonal | 0.8637±0.0929 | 0.7377±0.0721 | -0.1260 | [-0.1815, -0.0645] | 是 | ↑好 |
| key_strength | tonal | 0.8127±0.094 | 0.7434±0.0864 | -0.0693 | [-0.1185, -0.0226] | 是 | ↑好 |
| groove_consistency | rhythm | 0.8382±0.1428 | 0.8712±0.0711 | +0.0330 | [-0.0157, +0.0902] | 否 | — |
| empty_beat_rate | rhythm | 0.0926±0.1137 | 0.0828±0.0893 | -0.0098 | [-0.0840, +0.0585] | 否 | — |
| duration_entropy | rhythm | 0.2579±0.0942 | 0.192±0.0718 | -0.0658 | [-0.1062, -0.0206] | 是 | — |
| mean_duration_steps | rhythm | 3.513±2.0614 | 2.6825±0.8248 | -0.8305 | [-1.7904, -0.0281] | 是 | — |
| ioi_entropy | rhythm | 0.1821±0.0756 | 0.163±0.0891 | -0.0191 | [-0.0606, +0.0176] | 否 | — |
| mean_ioi_steps | rhythm | 2.6606±1.181 | 2.4447±0.7197 | -0.2158 | [-0.8283, +0.2828] | 否 | — |
| chord_rate | texture | 0.5595±0.2301 | 0.5791±0.2096 | +0.0196 | [-0.1322, +0.1703] | 否 | — |
| mean_polyphony | texture | 2.0125±0.5198 | 1.9752±0.6075 | -0.0373 | [-0.3909, +0.3153] | 否 | — |
| harsh_interval_rate | texture | 0.0366±0.0551 | 0.094±0.0355 | +0.0574 | [+0.0259, +0.0815] | 是 | ↓好 |
| mean_abs_interval | melody | 9.793±5.394 | 6.8136±1.6511 | -2.9794 | [-5.0502, -0.9526] | 是 | — |
| leap_rate | melody | 0.4823±0.1726 | 0.4709±0.0898 | -0.0114 | [-0.0889, +0.0703] | 否 | — |
| interval_entropy | melody | 0.6712±0.1132 | 0.8171±0.0409 | +0.1459 | [+0.0828, +0.2080] | 是 | — |
| repetition_rate | structure | 0.3077±0.2123 | 0.0005±0.0014 | -0.3072 | [-0.4039, -0.2108] | 是 | — |
| novelty | structure | 0.6923±0.2123 | 0.9995±0.0014 | +0.3072 | [+0.2088, +0.3970] | 是 | — |
| bar_similarity | structure | 0.7406±0.1143 | 0.7328±0.0806 | -0.0078 | [-0.0626, +0.0529] | 否 | — |
| motif_reuse | structure | 0.8667±0.0678 | 0.844±0.0408 | -0.0227 | [-0.0578, +0.0138] | 否 | — |
| compression_ratio | structure | 0.5296±0.1295 | 0.7651±0.035 | +0.2355 | [+0.1691, +0.3023] | 是 | ↓好 |
| notes_per_bar | density | 12.7014±5.6257 | 12.3821±5.0215 | -0.3193 | [-3.1409, +2.2402] | 否 | — |
| pitch_range | tonal | 45.0556±9.5145 | 44.6111±6.6522 | -0.4444 | [-6.5000, +6.3333] | 否 | — |
| mean_pitch | tonal | 60.6461±6.1427 | 58.629±7.4821 | -2.0171 | [-5.0133, +1.4535] | 否 | — |
| velocity_mean | expression | 102.4835±8.1981 | 103.4237±8.8672 | +0.9402 | [-0.0517, +2.7966] | 否 | — |
| velocity_std | expression | 1.6301±4.1957 | 0.9554±3.0637 | -0.6746 | [-1.4098, -0.1388] | 是 | — |
| velocity_entropy | expression | 0.0275±0.0752 | 0.0132±0.0424 | -0.0143 | [-0.0330, -0.0011] | 是 | — |

## 2. 基线对比（均值）

| 指标 | 参考 | model | random | unigram | markov |
|---|---|---|---|---|---|
| pitch_class_entropy | 0.786 | 0.946 | 0.617 | 0.982 | 0.953 |
| scale_consistency | 0.864 | 0.738 | 0.715 | 0.679 | 0.695 |
| key_strength | 0.813 | 0.743 | 0.559 | 0.738 | 0.704 |
| groove_consistency | 0.838 | 0.871 | 0.817 | 0.844 | 0.814 |
| empty_beat_rate | 0.093 | 0.083 | 0.769 | 0.683 | 0.405 |
| duration_entropy | 0.258 | 0.192 | 0.449 | 0.374 | 0.376 |
| mean_duration_steps | 3.513 | 2.682 | 27.885 | 2.525 | 2.632 |
| ioi_entropy | 0.182 | 0.163 | 0.146 | 0.722 | 0.530 |
| mean_ioi_steps | 2.661 | 2.445 | 5.046 | 10.923 | 5.741 |
| chord_rate | 0.559 | 0.579 | 0.667 | 0.657 | 0.534 |
| mean_polyphony | 2.012 | 1.975 | 3.149 | 2.220 | 1.880 |
| harsh_interval_rate | 0.037 | 0.094 | 0.176 | 0.168 | 0.165 |
| mean_abs_interval | 9.793 | 6.814 | 9.908 | 11.723 | 15.957 |
| leap_rate | 0.482 | 0.471 | 0.571 | 0.747 | 0.793 |
| interval_entropy | 0.671 | 0.817 | 0.183 | 0.902 | 0.806 |
| repetition_rate | 0.308 | 0.000 | 0.000 | 0.000 | 0.000 |
| novelty | 0.692 | 1.000 | 0.944 | 1.000 | 1.000 |
| bar_similarity | 0.741 | 0.733 | 0.036 | 0.151 | 0.379 |
| motif_reuse | 0.867 | 0.844 | 0.003 | 0.526 | 0.648 |
| compression_ratio | 0.530 | 0.765 | 0.944 | 0.825 | 0.880 |
| notes_per_bar | 12.701 | 12.382 | 2.365 | 3.088 | 4.773 |
| pitch_range | 45.056 | 44.611 | 49.889 | 49.944 | 55.111 |
| mean_pitch | 60.646 | 58.629 | 78.924 | 67.132 | 61.719 |
| velocity_mean | 102.484 | 103.424 | 65.062 | 95.696 | 97.047 |
| velocity_std | 1.630 | 0.955 | 24.957 | 18.795 | 18.512 |
| velocity_entropy | 0.027 | 0.013 | 0.266 | 0.280 | 0.276 |

## 3. 分布距离（生成集 vs 参考集）

| 指标 | 值 |
|---|---|
| pc_js | 0.0383 |
| interval_js | 0.0523 |
| duration_js | 0.0622 |
| velocity_js | 0.01 |
| pc_hist_intersection | 0.7922 |
| mean_pitch_shift | -1.73 |

## 4. 调性分布

- reference: C major×5, G minor×3, A minor×2, A major×2, C# minor×1
- model: G# major×2, A# major×2, B minor×2, F major×2, A major×1
- random: B minor×3, F major×2, A minor×2, E major×2, G# minor×1
- unigram: A minor×5, G major×5, C major×2, F major×2, D minor×2
- markov: D major×6, A minor×4, D minor×3, C major×2, G major×1

## 5. 失效告警

- 无

## 6. 复现

```bash
python scripts/evaluate.py --checkpoint runs/scratch_t18_aug6/checkpoints/best.pt --out reports/scratch_t18_aug6
```

## 7. 图

（轻量化归档仅保留文本与 JSON 指标；如需本地生成钢琴卷帘与柱状图，请在仓库根目录执行上方 `scripts/evaluate.py` 复现命令。）