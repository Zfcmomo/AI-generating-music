# 接缝指标（逐曲配对，分母固定）

窗口：续写最初 2 个**完整**小节 vs 前奏最后 2 个完整小节；「自然比」是真曲在同样位置的变化。

| 组 | 曲目 | 前(音/小节) | 后(音/小节) | 比 | 自然比 | 整段比 |
|---|---|---:|---:|---:|---:|---:|
| ft/free | 0fithos | 8.0 | 16.5 | 2.062 | 1.125 | 3.152 |
| ft/free | Eternal_Harvest | 21.0 | 14.5 | 0.69 | 0.595 | 1.148 |
| ft/free | FF3_Third_Phase_Final_(Piano) | 17.5 | 8.0 | 0.457 | 1.6 | 0.833 |
| ft/free | ff4-fight1 | 17.5 | 21.5 | 1.229 | 1.057 | 1.37 |
| ft/free | ff4_piano_collections-main_theme | 8.0 | 8.5 | 1.062 | 1.0 | 0.946 |
| ft/free | ff8-lfp | 1.0 | 8.0 | 8.0 | 1.0 | 13.75 |
| ft/free | great_war | 6.5 | 10.5 | 1.615 | 1.385 | 1.631 |
| ft/free | sandy | 2.5 | 16.0 | 6.4 | 1.2 | 7.2 |
| ft/free | sobf | 12.5 | 13.0 | 1.04 | 0.8 | 1.02 |
| ft/skeleton | 0fithos | 8.0 | 8.0 | 1.0 | 1.125 | 1.363 |
| ft/skeleton | Eternal_Harvest | 21.0 | 21.0 | 1.0 | 0.595 | 1.221 |
| ft/skeleton | FF3_Third_Phase_Final_(Piano) | 17.5 | 17.5 | 1.0 | 1.6 | 1.346 |
| ft/skeleton | ff4-fight1 | 17.5 | 17.5 | 1.0 | 1.057 | 1.199 |
| ft/skeleton | ff4_piano_collections-main_theme | 8.0 | 8.0 | 1.0 | 1.0 | 1.0 |
| ft/skeleton | ff8-lfp | 1.0 | 1.0 | 1.0 | 1.0 | 1.425 |
| ft/skeleton | great_war | 6.5 | 6.5 | 1.0 | 1.385 | 1.077 |
| ft/skeleton | sandy | 2.5 | 2.5 | 1.0 | 1.2 | 0.945 |
| ft/skeleton | sobf | 12.5 | 12.5 | 1.0 | 0.8 | 1.0 |
| scratch/free | 0fithos | 8.0 | 12.0 | 1.5 | 1.125 | 2.56 |
| scratch/free | Eternal_Harvest | 21.0 | 13.5 | 0.643 | 0.595 | 0.669 |
| scratch/free | FF3_Third_Phase_Final_(Piano) | 17.5 | 12.5 | 0.714 | 1.6 | 0.744 |
| scratch/free | ff4-fight1 | 17.5 | 7.0 | 0.4 | 1.057 | 0.599 |
| scratch/free | ff4_piano_collections-main_theme | 8.0 | 10.5 | 1.312 | 1.0 | 1.482 |
| scratch/free | ff8-lfp | 1.0 | 6.0 | 6.0 | 1.0 | 7.5 |
| scratch/free | great_war | 6.5 | 4.5 | 0.692 | 1.385 | 1.354 |
| scratch/free | sandy | 2.5 | 4.5 | 1.8 | 1.2 | 2.473 |
| scratch/free | sobf | 12.5 | 9.0 | 0.72 | 0.8 | 0.64 |
| scratch/skeleton | 0fithos | 8.0 | 8.0 | 1.0 | 1.125 | 1.363 |
| scratch/skeleton | Eternal_Harvest | 21.0 | 21.0 | 1.0 | 0.595 | 1.221 |
| scratch/skeleton | FF3_Third_Phase_Final_(Piano) | 17.5 | 17.5 | 1.0 | 1.6 | 1.346 |
| scratch/skeleton | ff4-fight1 | 17.5 | 17.5 | 1.0 | 1.057 | 1.199 |
| scratch/skeleton | ff4_piano_collections-main_theme | 8.0 | 8.0 | 1.0 | 1.0 | 1.0 |
| scratch/skeleton | ff8-lfp | 1.0 | 1.0 | 1.0 | 1.0 | 1.425 |
| scratch/skeleton | great_war | 6.5 | 6.5 | 1.0 | 1.385 | 1.077 |
| scratch/skeleton | sandy | 2.5 | 2.5 | 1.0 | 1.2 | 0.945 |
| scratch/skeleton | sobf | 12.5 | 12.5 | 1.0 | 0.8 | 1.0 |

## 汇总

| 组 | 接缝\|log2\| 中位 | p90 | max | 自然中位 | 整段中位 |
|---|---:|---:|---:|---:|---:|
| ft/free | 0.692 | 2.678 | 3.0 | 0.263 | 0.454 |
| ft/skeleton | 0.0 | 0.0 | 0.0 | 0.263 | 0.262 |
| scratch/free | 0.585 | 1.322 | 2.585 | 0.263 | 0.644 |
| scratch/skeleton | 0.0 | 0.0 | 0.0 | 0.263 | 0.262 |
