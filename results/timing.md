| Rover | Simulated steps (30 scenarios) | Official, 1 process | Official, 11 processes | fastsim, per chromosome (batch of 64) |
|---|---|---|---|---|
| ESA example rover | 10495 | 21.1 s (2.0 ms/step) | 3.71 s | not exact (conv weights) |
| stage 3 (solution.npy) | 8686 | 11.7 s (1.3 ms/step) | 3.63 s | 0.055 s |
| stage 4 (solution_cmaes.npy) | 8585 | 12.2 s (1.4 ms/step) | 3.43 s | 0.054 s |

Best of 3 runs. Pool start-up (not included above): 28.9 s. 12 logical CPUs, torch 2.15.0+cpu.
