# Role 3: Monte Carlo portfolio risk report

## What was delivered

| File | Purpose |
|---|---|
| `problems/montecarlo_problem.py` | Problem interface: `make_data`, `make_chunks`, `initial_state`, `process_chunk`, `combine`, plus `load_params`, `chunk_ranges`, and the closed forms |
| `problems/montecarlo_params.json` | Default portfolio: 4 assets (Equities, Bonds, Gold, Real estate), expected returns, volatilities, correlation matrix, weights, initial value 1,000,000, horizon 1 year |
| `tests/golden_mc.json` | Reference results for 100k, 1M and 10M simulations (seed 42, chunk sizes 10,000 and 50,000). **Handed to Roles 4 and 5.** |
| `tests/test_montecarlo_problem.py` | 61 pytest tests |
| `tests/montecarlo_analytic_check.py` | Compares the simulation with the closed-form results |
| `experiments/montecarlo_study.py` | Builds the golden file and runs the accuracy study |
| `experiments/montecarlo_accuracy.csv` / `.png` | Accuracy study results (for Role 9) |

Run from the project root:

```
python -m pytest tests/test_montecarlo_problem.py -v
python tests/montecarlo_analytic_check.py
python experiments/montecarlo_study.py          # about 25 s
```

## Model

Each simulation draws one correlated scenario for all assets over the horizon *T*:

* Independent normals `e ~ N(0, I)` become correlated normals `z = L e`, where `L = cholesky(C)`, so that `L Lᵀ = C`.
* Asset return: `R_i = exp((μ_i − ½σ_i²)T + σ_i√T · z_i) − 1`. This is geometric Brownian motion, so the expected return is exactly `exp(μ_i T) − 1`.
* Portfolio return: `R_p = Σ w_i R_i`.

`process_chunk` returns **the whole float64 array** of portfolio returns for its chunk, not an average. `combine` computes:

| Statistic | Formula | Key |
|---|---|---|
| Mean return | `mean(r)` | `mean` |
| P(loss) | `mean(r < 0)` | `p_loss` |
| VaR 95% | `−percentile(r, 5)` | `var95` = `quality` |
| Worst-1% average (CVaR) | `−mean(r[r ≤ percentile(r, 1)])` | `cvar99` |

VaR and CVaR are positive numbers: the loss as a fraction of the initial value. `var95_value`, `cvar99_value` and `mean_value` give the same figures in money. The final state also includes a 100-bin `histogram` for the GUI and `expected_return_analytic`.

## Seeds: tied to chunks, not workers

```python
children = np.random.SeedSequence(seed).spawn(n_chunks)
Chunk(i, start, end, payload=children[i])      # in make_chunks
rng = np.random.default_rng(chunk.payload)      # in process_chunk
```

* **Independence.** `spawn` gives every chunk its own statistically independent stream. If every worker used the same seed, the workers would all simulate the same scenarios, and the results would look like more simulations than were really run. A test checks that two chunks give different numbers and that their correlation is close to 0.
* **Reproducibility.** A chunk's numbers depend only on `(seed, chunk_id)`. The process or Dask worker that runs it, and the order it runs in, make no difference. Sequential, multi-core and Dask runs with the same seed and chunk size are therefore **bit-identical**. That is the strongest form of the project's "same statistics in all modes" check.
* **Fault tolerance (Role 6).** A failed chunk that is rescheduled on another worker reproduces exactly the same numbers, so the final result stays correct.
* **Caveat:** changing `chunk_size` changes the number of chunks, and with it the random streams. Results with different chunk sizes agree **within statistical error** but are not identical. This is why `contracts.py` says to use the same chunk size in all modes when comparing correctness, and why the golden file stores the chunk size with each case.

## Combining

The mean could be combined from partial sums, but VaR and CVaR are percentiles: they need **every** value. An average of the per-chunk VaRs is wrong, and a test demonstrates this. Each worker therefore returns its whole array. `combine` concatenates the arrays **in chunk-ID order**, never in finish order, and then computes the statistics.

**Memory:** 10M float64 values take about 80 MB, which is acceptable. A lighter alternative would be for workers to return fixed-bin histograms (a few KB each). That would cut both memory and transfer cost, but VaR and CVaR would then only be as precise as the bin width. We chose exactness.

## Accuracy study

Each N was repeated with 20 seeds (0–19, chunk size 50,000). The table shows the spread (standard deviation over the 20 seeds) of each estimate:

| N | spread of mean | spread of VaR 95% | average VaR 95% |
|---:|---:|---:|---:|
| 1,000 | 3.54e-3 | 6.72e-3 | 0.1202 |
| 10,000 | 9.17e-4 | 2.14e-3 | 0.1196 |
| 100,000 | 3.75e-4 | 5.72e-4 | 0.1196 |
| 1,000,000 | 1.04e-4 | 2.08e-4 | 0.1195 |
| 10,000,000 | 3.97e-5 | 5.12e-5 | 0.1195 |

On a log-log plot the slope of the spread against N is **−0.48 for the mean and −0.53 for VaR**. Both are close to the theoretical −0.5, so the error shrinks like 1/√N: 100× more simulations gives a result about 10× more precise. With 10M simulations, VaR 95% is known to about ±0.005 percentage points (about ±50 on a portfolio of 1,000,000). See `montecarlo_accuracy.png`.

## Analytic sanity check

Each asset was simulated alone, 2M simulations, seed 42:

| Asset | Simulated mean | Exact `exp(μT)−1` | z | Simulated VaR 95% | Exact VaR 95% |
|---|---:|---:|---:|---:|---:|
| Equities | 0.083343 | 0.083287 | 0.36 | 0.23549 | 0.23583 |
| Bonds | 0.030473 | 0.030455 | 0.43 | 0.06794 | 0.06806 |
| Gold | 0.051314 | 0.051271 | 0.38 | 0.18750 | 0.18778 |
| Real estate | 0.061887 | 0.061837 | 0.37 | 0.22266 | 0.22297 |

The full portfolio mean is 0.059459, against an exact value of 0.059417 (z = 0.49). Every value is well within 4 standard errors, and P(loss) also matches the closed form `Φ(−(μ−½σ²)T / σ√T)`.

## Golden results (seed 42, default portfolio)

| N | chunk | mean | VaR 95% | CVaR 99% |
|---:|---:|---:|---:|---:|
| 100,000 | 10,000 | 0.059299 | 0.119251 | 0.205028 |
| 1,000,000 | 10,000 | 0.059330 | 0.119500 | 0.205898 |
| 10,000,000 | 10,000 | 0.059421 | 0.119589 | 0.205521 |
| 100,000 | 50,000 | 0.059343 | 0.119993 | 0.204601 |
| 1,000,000 | 50,000 | 0.059454 | 0.119705 | 0.205260 |
| 10,000,000 | 50,000 | 0.059394 | 0.119569 | 0.205760 |

**For Roles 4 and 5:** run with `seed=42` and the same `chunk_size`, then compare every statistic with `pytest.approx(rel=1e-9)`. Numbers should normally match exactly, and the tolerance only covers BLAS differences between computers. The sequential engine takes about 1 s for 10M simulations.

## Test table (for the final report)

| Check | Test | Result |
|---|---|---|
| Same stats in sequential and chunked runs | `test_sequential_engine_and_chunked_loop_give_identical_stats` | Pass (bit-identical) |
| Chunks in other processes, random order, 1 / 2 / 8 workers (8 workers > chunks needed) | `test_chunks_in_other_processes_in_any_order_give_identical_results` | Pass (bit-identical) |
| Two chunks give different numbers (independent seeds) | `test_two_chunks_give_different_numbers` | Pass |
| Remainder chunk: nothing lost or counted twice | `test_last_chunk_is_the_remainder`, `test_chunks_cover_every_simulation_exactly_once` | Pass |
| One chunk; single simulation | `test_one_chunk_and_single_simulation` | Pass |
| 100k vs 10M simulations | `test_100k_vs_10m_simulations` | Pass |
| Different chunk sizes agree statistically | `test_other_chunk_sizes_agree_within_statistical_error` | Pass |
| Rescheduled chunk reproduces its numbers | `test_rerunning_a_failed_chunk_gives_the_same_numbers` | Pass |
| VaR is not an average of chunk VaRs | `test_combine_is_not_an_average_of_chunk_var` | Pass |
| Closed form, single asset | `test_single_asset_matches_closed_form` + analytic script | Pass |
| Spread ∝ 1/√N | `test_spread_shrinks_like_one_over_sqrt_n` + study | Pass |
| Golden file still matches | `test_results_match_golden_file` | Pass |
| Invalid parameters → clear `ValueError` | `test_invalid_params_raise_value_error` (13 cases) | Pass |
| Orchestrator and history integration | `test_orchestrator_writes_history_with_quality` | Pass |

Total: 61 Monte Carlo tests passed. The full suite, including Role 2, has 129 tests, and all of them pass.
