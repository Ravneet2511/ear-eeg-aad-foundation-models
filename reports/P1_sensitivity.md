# P1 sensitivity (post hoc, descriptive)

d = MESD(T*) - MESD(M2-adapt); positive favours M2-adapt. One-sided alternative: d > 0.

Registered cap 600 s: n = 33, pairs capped under both models = 9, zero differences = 9, informative pairs = 24 (favour M2-adapt 6, favour T* 18), median d = -105.2 s

| Analysis | statistic | p (one-sided, d > 0) |
|---|---|---|
| Wilcoxon, zero_method=wilcox | W = 37.0 | 0.9994 |
| Wilcoxon, zero_method=pratt | W = 91.0 | 0.9987 |
| Wilcoxon, zero_method=zsplit | W = 113.5 | 0.9986 |
| Sign test on informative pairs | 6/24 | 0.9967 |
| Cap 300 s, Wilcoxon (wilcox) | W = 17.0; zeros 15; median d 0.0 s | 0.9986 |
| Cap 1200 s, Wilcoxon (wilcox) | W = 52.0; zeros 6; median d -340.1 s | 0.9995 |
