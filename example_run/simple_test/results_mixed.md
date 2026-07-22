# Benchmark results

## horizon = 10

### Numeric targets

| model | bike · MASE | bike · sMAPE |
|---|---|---|
| Chronos2_zeroshot | **2.505** | **39.589** |
| Hybrid_Naive_Markov | 3.704 | 67.029 |
| NaiveDrift | 3.704 | 67.029 |
| NaiveMean | 4.062 | 56.333 |
| NaiveSeasonal | 3.690 | 66.890 |
| NumCat_MV_Test | 3.997 | 58.002 |
| NumEnc_MV_Test | 3.690 | 66.890 |
| Num_MV_Test | 3.690 | 66.890 |
| TiDE | 4.407 | 68.413 |

### Categorical targets

| model | bike · F1 | bike · MCC | bike · accuracy |
|---|---|---|---|
| Cat_MV_Test | 0.702 | 0.123 | 0.844 |
| Chronos2_zeroshot | **0.707** | **0.138** | 0.854 |
| FirstOrderMarkov | 0.702 | 0.123 | 0.844 |
| Hybrid_Naive_Markov | 0.702 | 0.123 | 0.844 |
| MajorityClass | 0.643 | 0.000 | **0.877** |
| NaiveDrift | 0.702 | 0.123 | 0.844 |
| NaiveMean | 0.643 | 0.000 | **0.877** |
| NaiveSeasonal | 0.702 | 0.123 | 0.844 |
| NumCat_MV_Test | 0.685 | 0.054 | 0.779 |
| NumEnc_MV_Test | 0.702 | 0.123 | 0.844 |
| TiDE | 0.667 | 0.023 | 0.833 |
