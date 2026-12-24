# SLO capacity grid
Backend: mock; status: complete
Mock service results are scheduler simulation, not GPU model performance.
Gate: SLO success >= 95%, rejection <= 1%, no failures, successful scheduled P95 <= 100.0 ms.

| Workers | Exploratory target rps | Confirmed target rps | Holdout passes | Grid ceiling hit | Grid rate ratio |
|---:|---:|---:|---:|---|---:|
| 1 | 450 | N/A | 1/2 | False | N/A |
| 2 | 450 | 450 | 2/2 | False | N/A |

Highest tested passing target is not maximum sustainable capacity. A grid ceiling is right-censored. Failed confirmation leaves capacity unconfirmed.
Process CPU time includes scheduler/worker threads during the measurement window, not energy. Service occupancy is wall time, not hardware utilization.
