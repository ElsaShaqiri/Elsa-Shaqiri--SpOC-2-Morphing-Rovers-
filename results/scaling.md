| Patches n | One Lloyd iteration | Time per patch |
|---|---|---|
| 1000 | 0.94 s | 0.942 ms |
| 2000 | 0.93 s | 0.466 ms |
| 4000 | 0.97 s | 0.244 ms |
| 8262 | 1.17 s | 0.142 ms |
| 32000 | 1.54 s | 0.048 ms |
| 128000 | 4.17 s | 0.033 ms |
| 512000 | 15.88 s | 0.031 ms |

Log-log slope over the 3 largest sizes: 0.84 (1.00 = linear in n); over all sizes: 0.43. k = 4 forms, d = 121, 150 update steps per form, best of 3 runs, torch 2.15.0+cpu, 6 threads.
