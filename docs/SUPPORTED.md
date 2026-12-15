# PMML 4.4 support matrix

What this runtime scores, what it only partially scores, and what it rejects
outright. Statuses are audited against the module headers in
`crates/pmmlruntime/src/engine/models/*.rs` (and, for the cross-cutting rows,
`engine/output.rs`, `engine/targets.rs`, and `ir/verify.rs`).

Status meanings:

- **scored** — the evaluator is implemented and the model loads and scores.
  This does *not* yet claim differential value parity with JPMML-Evaluator;
  per-fixture expected outputs are future work (see the Phase 7 plan in
  `docs/plans/ort-api-and-deployment-plan.md`).
- **partial-stub** — the main path scores, but a documented sub-feature is
  stubbed, approximated, or returns `Value::Missing`. A model that loads but
  can never produce a score is also listed here.
- **unsupported-markup** — loading fails fast with
  `PmmlError::UnsupportedMarkup` before any scoring happens.

## Model types (19)

| # | PMML element | Status | Notes / limitation | Source |
|---|---|---|---|---|
| 1 | `TreeModel` | scored | Honors `LastPrediction` / `NullPrediction` / `DefaultChild` missing-value strategies. Models using `weightedConfidence` or `aggregateNodes` are unsupported-markup (see cross-cutting rows). | `crates/pmmlruntime/src/engine/models/tree.rs:1` |
| 2 | `RegressionModel` | partial-stub | `SimpleMax`, `ClogLog`, `Loglog`, and `Cauchit` normalizations are identity stubs; `None`/`Logit`/`Softmax`/`Exp`/`Probit` are implemented. | `crates/pmmlruntime/src/engine/models/regression.rs:168` |
| 3 | `MiningModel` | partial-stub | Segment dispatch only evaluates `Tree`, `Regression`, `Scorecard`, and `Clustering` segments; every other segment type yields `Missing`. | `crates/pmmlruntime/src/engine/models/mining.rs:32` |
| 4 | `GeneralRegressionModel` | scored | PPMatrix/ParamMatrix with softmax over target categories. | `crates/pmmlruntime/src/engine/models/general_regression.rs:1` |
| 5 | `Scorecard` | partial-stub | Score sums correctly, but reason codes are collected and not yet ranked per `reasonCodeAlgorithm` or exposed via `Output`. | `crates/pmmlruntime/src/engine/models/scorecard.rs:5` |
| 6 | `ClusteringModel` | scored | Nearest-centroid over the comparison measure. `modelClass="distributionBased"` is unsupported-markup (see cross-cutting rows). | `crates/pmmlruntime/src/engine/models/clustering.rs:1` |
| 7 | `NaiveBayesModel` | scored | Gaussian + categorical branches with threshold suppression. | `crates/pmmlruntime/src/engine/models/naive_bayes.rs:1` |
| 8 | `NearestNeighborModel` | partial-stub | Classification voting scores; continuous-target regression is a binned majority-vote approximation, and clustering mode returns a nearest-instance index placeholder. | `crates/pmmlruntime/src/engine/models/nearest_neighbor.rs:33` |
| 9 | `NeuralNetwork` | partial-stub | Feed-forward regression output only; classification via discrete `Output` is not yet mapped. | `crates/pmmlruntime/src/engine/models/neural_network.rs:9` |
| 10 | `SupportVectorMachineModel` | partial-stub | RBF regression sum (`absoluteValue + Σ coeff·K`) scores; classification threshold mapping is not yet implemented. | `crates/pmmlruntime/src/engine/models/support_vector_machine.rs:8` |
| 11 | `AssociationModel` | partial-stub | Single-item transactional path only; the `InputTable`/`JoinTable` host factor for transactional inputs is not yet implemented. | `crates/pmmlruntime/src/engine/models/association.rs:11` |
| 12 | `RuleSetModel` | scored | Ordered first-match rule firing with `defaultScore` fallback. | `crates/pmmlruntime/src/engine/models/rule_set.rs:1` |
| 13 | `AnomalyDetectionModel` | scored | Delegates to the embedded model; `iforest` and `clusterMeanDist` scores are normalized, `ocsvm`/`other` pass the raw score through. | `crates/pmmlruntime/src/engine/models/anomaly_detection.rs:1` |
| 14 | `BaselineModel` | partial-stub | `zValue`, `CUSUM`, `scalarProduct`, and `chiSquareDistribution` score; `chiSquareIndependence` is a stub returning `Missing`. | `crates/pmmlruntime/src/engine/models/baseline.rs:14` |
| 15 | `GaussianProcessModel` | partial-stub | Kernel-weighted mean prediction (regression and classification vote) scores; `noiseVariance` is unused and variance prediction is not yet exposed. | `crates/pmmlruntime/src/engine/models/gaussian_process.rs:14` |
| 16 | `TextModel` | partial-stub | TF-IDF similarity scoring works, but tokenization is a lightweight variant of PMML `TextUtil` (lowercase, split on non-alphanumerics). | `crates/pmmlruntime/src/engine/models/text.rs:12` |
| 17 | `TimeSeriesModel` | partial-stub | Stub: loads, but evaluation always returns `Value::Missing`; no ARIMA / exponential-smoothing forecasting is performed. | `crates/pmmlruntime/src/engine/models/time_series.rs:1` |
| 18 | `SequenceModel` | partial-stub | First matching rule's consequent item scores, but `gap` and `Delimiter` handling is simplified to a first-set match. | `crates/pmmlruntime/src/engine/models/sequence.rs:8` |
| 19 | `BayesianNetworkModel` | scored | Exact inference by enumeration over unobserved discrete variables; continuous targets use the posterior mean. | `crates/pmmlruntime/src/engine/models/bayesian_network.rs:1` |

## Cross-cutting limitations

These apply across model types, regardless of the row above.

| Area | Status | Notes / limitation | Source |
|---|---|---|---|
| `Targets` / multi-target output | partial-stub | Only the first `TargetIr` is applied; multi-target models are not yet supported (no per-target rescale/clamp/cast for targets beyond the first). | `crates/pmmlruntime/src/engine/targets.rs:24` |
| `Output` `ResultFeature`s | partial-stub | 4 of 26 features are unsupported and resolve to `Value::Missing` in non-strict mode (`standardError`, `standardDeviation`, `confidenceIntervalLower`, `confidenceIntervalUpper`); strict mode returns `UnsupportedMarkup` instead. | `crates/pmmlruntime/src/engine/output.rs:4` |
| `TreeModel/@missingValueStrategy` | unsupported-markup | `weightedConfidence` and `aggregateNodes` fail loading with `UnsupportedMarkup`. | `crates/pmmlruntime/src/ir/verify.rs:106` |
| `ClusteringModel/@modelClass` | unsupported-markup | `distributionBased` fails loading with `UnsupportedMarkup`. | `crates/pmmlruntime/src/ir/verify.rs:118` |
| Vendor `Extension` payloads | scored | Stored during unmarshal and never evaluated; always allowed. | `crates/pmmlruntime/src/ir/verify.rs:4` |

## Fixtures

`crates/pmmlruntime/tests/all_fixtures.rs` loads and empty-input-runs every
PMML file under `bench/pmml/`. A load or run failure fails the test, except:

- fixtures whose load error contains `unsupported markup` (the
  unsupported-markup rows above) are reported as `SKIP (unsupported)`;
- fixtures named in the test's explicit `KNOWN_STUB` allowlist are reported
  as `SKIP (known stub)` with a reason tied to a partial-stub row above.

The known-stub fixture allowlist (`KNOWN_STUB` in
`crates/pmmlruntime/tests/all_fixtures.rs`) is currently **empty**: on
`feat/bindings` @90b4c9d, every fixture except `MissingValueStrategyTest.pmml`
(unsupported markup, above) loads and runs without error on empty input.
Partial-stub models such as `TimeSeriesModel` still return `Ok` on an
empty-input run (with a `Missing` prediction), so they do not surface as run
failures in this test; their stub status is recorded in the matrix above, not
in the fixture allowlist. Anything that fails to load or run and is not in
the allowlist is a test failure.
