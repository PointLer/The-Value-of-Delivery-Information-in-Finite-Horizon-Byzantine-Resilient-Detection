# Environment

The package data and reproducibility checks were run in the following environment:

| Component | Recorded version/details |
|---|---|
| Operating system | Windows 10, build `10.0.26200` |
| Python | 3.11.5 |
| NumPy | 1.24.3 |
| SciPy | 1.11.1 |
| Matplotlib | 3.7.2 |
| RNG | `numpy.random.default_rng`; PCG64 in the recorded NumPy environment |
| Optimization API | `scipy.optimize.milp` / `scipy.optimize.linprog` |
| MILP backend | HiGHS 1.2.2 as reported by the installed SciPy backend |

Dependency pins are in `requirements.txt`. The project code uses Python's standard library, NumPy, SciPy, and Matplotlib. It does not require NetworkX or pandas. No proprietary solver binary or license key is included.
