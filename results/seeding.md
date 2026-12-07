| Seeding | J after seeding (mean) | J after Lloyd (mean) | best | worst | std | iterations | time |
|---|---|---|---|---|---|---|---|
| k-means++ | 2.2941 | 1.9137 | 1.9110 | 1.9175 | 0.0029 | 11.2 | 11.5 s |
| uniform | 2.2086 | 1.9144 | 1.9109 | 1.9213 | 0.0035 | 14.1 | 14.0 s |

10 seeds each, one restart per seed, k = 4, windows of 10 patches, 10 vs 10 runs on the same 8 262 patches. With the same seed, k-means++ ends lower in 3 of 10 cases.
