# Promotion-grade benchmark plan: pmmlruntime vs JPMML-Evaluator, pmml4s, cPMML, goscore, Augustus

**Status:** execution-ready plan (no harness implemented by this document).
**Written:** 2026-12-15, against `feat/bindings` @ `90b4c9d` ("docs: ORT-API + deployment plan").
**Executor:** a maintainer who has only this file (plus the repo at the pinned commits in §2/§7).
**Access date for all competitor facts:** 2026-12-15. Every version, date, licence,
API signature and maintenance claim below was re-verified on that date against the
primary source cited in the same row (upstream repo, release page, Maven Central
metadata, pkg.go.dev, or a shallow clone inspected in `/tmp/opencode`). Where a
source lagged reality (e.g. a README still naming the previous release), that is
stated explicitly — Phase 0 (§12) re-checks all of them before any timing.

**Purpose.** Produce public performance claims about pmmlruntime that survive
hostile review: pinned versions everywhere, correctness gate *before* timing,
no cherry-picking of models/hosts/repetitions, full raw data published, losses
and ties printed next to wins. The output of executing this plan is a new
`bench/BENCHMARK.md` (replacing the current one, §1) plus a versioned results
archive (§7.6, §10).

> Reading guide for the executor: §2 is who you are timing. §3 is the rules you
> may not rewrite after seeing results. §4–§6 define *what* is timed.
> §7–§9 define *how it runs*. §10–§11 define *what may be claimed from it*.
> §12 is the order of work. §13 lists the genuinely open pilot questions.

---

## 1. Audit: why the existing benchmark cannot be promoted as-is

The current `bench/BENCHMARK.md`, `bench/results/5x-2000iter.json`,
`bench/results/raw.log`, `crates/pmmlruntime/examples/bench_real.rs` and
`docs/src/evaluation/performance.md` are a useful internal smoke test. They are
**not** promotion-grade. The executor must not reuse their numbers or methods:

1. **Three tiny hand fixtures only** (2.1–2.9 KB, 1–2 active fields:
   `DecisionTreeIris`, `GradientBoosterTest`, `AlternateBinaryTargetCategoryTest`
   in `bench/pmml/`). Nothing at realistic ensemble sizes.
2. **The Java harness is not in the repo.** `BENCHMARK.md` cites
   `/tmp/bench_jpmml/src/main/java/org/example/BenchJpmml.java` and raw logs in
   `/tmp`. A third party cannot reproduce the JPMML side from the repository.
3. **Transpiler "N/A" contradicts the raw data.** `BENCHMARK.md` says
   `GradientBoosterTest` is "N/A (not transpilable)", but `raw.log:84` reports a
   transpiled hot time (15,227 ns) and `5x-2000iter.json` contains
   `jpmml_transpiled` entries with `"_fallback": true`. Fallback-to-interpreted
   timings were therefore mixed into a "transpiler" column. This plan excludes
   the transpiler from the headline entirely (§2.1) rather than letting an
   executor pick interpreted-vs-transpiled per model after seeing timings.
4. **Cold-load statistics are incoherent.** The JSON stores per-run
   `cold_mean_ns` ≈ 54–64 ms for JPMML (first load pays JIT/class-loading,
   max ≈ 829 ms) while the tables print the *median* (8.7 ms) labelled
   "± std" computed across runs. Mean, median and std from different
   distributions are combined. §9 fixes one estimator, predeclared.
5. **Batch Java numbers are asserted, not published** ("measured separately;
   not in the 5-run table", `BENCHMARK.md:83`). Batch claims for JPMML in the
   current doc have no raw data in the repo.
6. **Unpinned, non-LTS, non-reproducible environment:** laptop i7-12650H with
   turbo, no CPU pinning, `openjdk 26` (not an LTS; JPMML's own CI tests
   11/17/21), `rustc 1.98.0`, no container/digest pins. The doc itself admits
   "Hardware is a laptop … (turbo, not pinned)".
7. **No correctness gate.** Inputs are synthetic per-harness; outputs are never
   compared row-by-row against an oracle in the benchmark path. (Separately,
   `docs/src/evaluation/correctness.md` documents that `all_fixtures.rs` scores
   an *empty* map and counts `SKIP (unsupported)` toward "ok" — that suite must
   not be cited as scored-value parity; §5 replaces it for benchmark purposes.)
8. **Statistical overclaim.** "p < 0.0001 (Welch's t, df=8)" from n=5 external
   runs, and a "guarantee" from non-overlapping 1-σ intervals, are not a
   defensible claim standard. §9/§11 define the replacement (median ratio +
   bootstrap CI over external repetitions; claim only what the CI supports).
9. **Known pmmlruntime correctness stubs are invisible in the bench.**
   `docs/plans/ort-api-and-deployment-plan.md` §9.2 lists them (e.g.
   `TimeSeriesModel` → `Missing`, identity-stub regression normalizations
   `SimpleMax/ClogLog/Loglog/Cauchit`, `NeuralNetwork` classification output
   unmapped, multi-target first-target-only). A promotion benchmark must run
   pmmlruntime through the same gate as everyone else (§5) and publish the
   failures.

**Disposition:** when §10 publication happens, `bench/BENCHMARK.md` is rewritten
from the new raw data and the old tables move to a clearly labelled
"Superseded (2026-08-28 methodology)" appendix or are deleted. README and
`docs/src/evaluation/performance.md` performance claims must be updated to the
new claim standard (§11) in the same change — never leave the old "4.9×–28×"
headline standing next to the new methodology.

---

## 2. Competitors — verified facts (access date 2026-12-15)

### 2.0 Summary table

| Entry | Canonical repo | Licence | Latest release at access date | Maintenance | Build / toolchain | PMML coverage (upstream claim) |
|---|---|---|---|---|---|---|
| **JPMML-Evaluator** | `jpmml/jpmml-evaluator` | AGPL-3.0 | **1.7.9** (2026-11-30) | Active (see §2.1) | Maven; Java 11+; CI Temurin 11/17/21 | 3.0, 3.1, 3.2, 4.0–4.4 |
| **pmml4s** | `autodeployai/pmml4s` | Apache-2.0 | **v1.5.8** (2025-08-22) | Low cadence, still releasing | sbt 1.11.2; Scala 2.13.14 default (cross 2.11/2.12/2.13/3.1.3); CI Temurin 17 | 2.0–4.4.1, minus listed model types |
| **cPMML** | `AmadeusITGroup/cPMML` | MIT | none; CMake version 0.1; pinned commit 2021-01-29 | Unmaintained (head commit 2021) | CMake ≥3.5.1, C++11, optional OpenMP | General structure, Tree, Regression, ensembles thereof (PMML 4.4-linked docs) |
| **goscore** | `asafschers/goscore` | MIT | none; pkg.go.dev pseudo-version `v0.0.0-20190823112107-6e6e174c153a` | Unmaintained since 2019-08-23 | Pre-modules Go (no `go.mod`); Travis Go 1.9–1.12 | Neural net, decision tree, random forest, gradient boosting (+ logistic regression in code); fixtures are PMML 4.3 |
| **Augustus** | `opendatagroup/augustus` ≡ `modelop/augustus` (identical HEAD) | Apache-2.0 (in-repo `LICENSE-2.0.txt`) | none; stable **0.5.3.0**, trunk **0.6.b3** (git tag `v0.6.b2`) | Dead since 2013-12-18; Python 2 only | Python 2 + NumPy + lxml (`setup.py`) | PMML 4.1; 0.5.x: Baseline/Clusters/NaiveBayes/Regression/RuleSet/Trees; 0.6 trunk strict: segmentation/baseline/trees/clustering |
| **pmmlruntime** (subject) | this repo | Apache-2.0 | workspace `0.1.1` on `feat/bindings` @ `90b4c9d` (unpublished at writing) | this project | Cargo; `rust-version = "1.85"` (`Cargo.toml:12`); toolchain file says unpinned `stable` | PMML 4.4 (README claim; gate in §5 will verify per model) |

Sources per row are given in §2.1–§2.6 and Appendix D. **Re-verify every cell in
Phase 0** and record the re-verification (URL + date + observed value) in
`bench/competitors/PINS.md` (§7).

### 2.1 JPMML-Evaluator (Java)

- **Repo:** https://github.com/jpmml/jpmml-evaluator — "Java Evaluator API for PMML".
- **Licence:** AGPL-3.0 (`LICENSE.txt` in repo root; GitHub licence detection AGPL-3.0).
  Benchmarking it does not require redistributing it: the harness depends on the
  published Maven artifact and no JPMML code is vendored into this repo (§7.5).
- **Latest release:** **1.7.9, 2026-11-30** — GitHub release `1.7.9` published
  2026-11-30T21:11Z and Maven Central metadata for both
  `org.jpmml:pmml-evaluator` and `org.jpmml:pmml-evaluator-metro` show
  `<release>1.7.9</release>`, `lastUpdated 20261130212317`
  (https://repo1.maven.org/maven2/org/jpmml/pmml-evaluator-metro/maven-metadata.xml).
  Predecessors: 1.7.8 (2026-10-11), 1.7.7 (2026-02-01). **Trap:** the `master`
  README in a shallow clone still said "current version 1.7.8" while HEAD was
  the 1.7.9 merge — always pin from the release tag / Maven metadata, never
  from README prose or `master` HEAD (which is `1.8-SNAPSHOT` in `pom.xml`).
- **Maintenance:** active. GitHub API `pushed_at` 2026-11-30; releases roughly
  quarterly-to-monthly in 2025–2026. Not archived.
- **Build/toolchain:** Maven (parent `jpmml-evaluator-parent` 1.0.2). README
  prerequisite: "Java 11 or newer". CI (`.github/workflows/maven.yml`) runs
  Temurin **11, 17, 21**. This benchmark pins **Temurin 21 LTS** for both JVM
  entries unless the Phase-2 pilot proves pmml4s broken on 21, in which case
  the predeclared fallback is Temurin 17 for *both* JVM entries (§3, rule F4) —
  the executor must not run JPMML on 21 and pmml4s on 17 and compare.
- **PMML/model coverage:** README: "de facto reference implementation" for PMML
  3.0–4.4; model evaluation for Association rules, Cluster, General regression,
  Naive Bayes, k-NN, Neural network, Regression, Rule set, Scorecard, SVM,
  Tree, Ensemble (MiningModel). Pre/post-processing, `Targets`, `Output`
  (>20 result features), `ModelVerification`.
- **Public scoring API (the one the adapter must use):**
  ```java
  Evaluator evaluator = new LoadingModelEvaluatorBuilder()
      .load(new File("model.pmml"))   // or load(InputStream)
      .build();
  evaluator.verify();                                   // optional self-check
  List<InputField> in = evaluator.getInputFields();     // + getTargetFields(), getOutputFields()
  FieldValue v = inputField.prepare(rawValue);          // encode step, per field
  Map<String, ?> results = evaluator.evaluate(arguments); // Map<String, FieldValue>
  results = EvaluatorUtil.decodeAll(results);           // decode step (docs' recommended sequence)
  ```
  Thread-safety (upstream README, "Thread safety"): the built `ModelEvaluator`
  is completely thread-safe and may be shared across threads concurrently;
  throughput "should scale linearly". Use `org.jpmml:pmml-evaluator-metro`
  (the README-recommended runtime for XML/JAXB) — pin that artifact, not bare
  `pmml-evaluator`.
- **Benchmark entry definition:** JPMML-Evaluator = interpreted metro evaluator
  as above. The **transpiler is excluded from all headline tables** (its load
  includes Java code generation + Janino compilation — a different deployment
  artefact — and the prior bench's fallback bug, §1.3, shows the confusion it
  causes). If a maintainer wants transpiler numbers later, they are a separate,
  separately-labelled study, never mixed per-model with the interpreted entry.
- **Known limitations for the gate:** strict validation can refuse valid-to-
  others PMML (prior bench: transpiler `OutputField@dataType` refusal);
  first-evaluate warm-up cost per evaluator instance (README documents static
  caches; warm-up in §3 must absorb it, not hide it in cold load).

### 2.2 pmml4s (Scala)

- **Repo:** https://github.com/autodeployai/pmml4s — "PMML scoring library for Scala".
  (Fork `Oscilar/pmml4s` exists; it is a fork, not canonical.)
- **Licence:** Apache-2.0 (`LICENSE`).
- **Latest release:** **v1.5.8, 2025-08-22** — GitHub release `v1.5.8`
  (2025-08-22T18:00Z) and Maven Central `org.pmml4s:pmml4s_2.13` /
  `pmml4s_3` metadata both show `<release>1.5.8</release>`,
  `lastUpdated 20250822181336`
  (https://repo1.maven.org/maven2/org/pmml4s/pmml4s_2.13/maven-metadata.xml).
  Predecessors v1.5.7 (2025-08-04), v1.5.6 (2025-02-16). GitHub `pushed_at`
  2025-10-18 (post-release merges on master) — pin the **1.5.8 artifact**, not
  master HEAD.
- **Maintenance:** slow but alive: releases in Feb/Aug 2025, HEAD merge
  2025-10-17. Treat as "maintained at low cadence" in print; do not call it
  unmaintained.
- **Build/toolchain:** sbt (`project/build.properties`: `sbt.version = 1.11.2`);
  `build.sbt` default `scalaVersion := "2.13.14"`, cross versions
  2.13.14 / 2.12.18 / 2.11.12 / 3.1.3. CI (`.github/workflows/release.yml`):
  Temurin **17**, `sbt test`, `sbt ci-release`. Benchmark artifact:
  `org.pmml4s:pmml4s_2.13:1.5.8` via an sbt harness pinned to Scala 2.13.14
  (the upstream default), or the equivalent Maven artifact — record which.
  The related `pmml4s-spark` (1.5.3) and `pypmml` wrappers are **not** entries.
- **PMML/model coverage (upstream README):** PMML 2.0 "through to the latest
  4.4.1". Supported: Anomaly Detection, Association Rules, Cluster, General
  Regression, k-NN, Naive Bayes, Neural Network, Regression, Ruleset,
  Scorecard, Trees, Vector Machine (SVM), Multiple Models (MiningModel).
  **Not yet supported:** Baseline, Bayesian Network, Gaussian Process,
  Sequences, Text, Time Series. Transformations not yet: Aggregation, Lag.
  The correctness gate (§5) will confirm empirically; do not trust or extend
  this list by assertion.
- **Public scoring API:**
  ```scala
  import org.pmml4s.model.Model
  val model = Model.fromFile("model.pmml")        // also fromBytes(Array[Byte]),
                                                  // fromInputStream, apply(Source), Model(URL-source)
  model.predict(Map("sepal_length" -> 5.1, ...))  // Map[String, Any] -> Map[String, Any]
  model.predict(Array(5.1, 3.5, ...))             // Array[T] in inputNames order -> Array[Any]
  model.predict(series: Series)                   // Series.fromMap / fromArray / fromSeq
  model.predict(json: String): String             // "records" or "split" JSON styles
  model.inputNames; model.outputNames; model.inputSchema; model.outputSchema; model.outputFields
  ```
  (Signatures verified in `src/main/scala/org/pmml4s/model/Model.scala`:
  `predict(Map)`, `predict(java.util.Map)`, `predict[T](Array[T])`,
  `predict(java.util.List)`, `predict(String)`, `predict(Iterator[Series])`,
  `predict(Series)`; loaders `Model.fromFile/fromBytes/fromInputStream`.)
  Threading: README "Attentions" — thread-safe, model objects read-only,
  **except Association model with transaction**; share one model across
  threads. The pilot (§13) must still empirically test concurrent `predict`.
- **Known limitations:** outputs are *synthesised* when PMML has no `Output`
  (names like `predicted_<target>`, `probability`, `probability_<category>`,
  `node_id`) — the §5 comparator must map by semantics (predicted value,
  per-category probability), not by assuming JPMML's output names. README also
  warns: regression with integer target may produce float predictions unless a
  round method is specified.

### 2.3 cPMML (C++)

- **Canonical repo:** https://github.com/AmadeusITGroup/cPMML — "cPMML is C++
  library for scoring machine learning models serialized with PMML".
  **Disambiguation:** `greyorange-labs/cPMML` is a *fork* (GitHub API:
  `fork=true`, parent `AmadeusITGroup/cPMML`); a shallow-clone diff shows its
  only difference from upstream HEAD is `install.sh` (the `-j 4` flag removed,
  macOS `ldconfig` note). It is **not** a benchmark entry — benchmarking a fork
  because its installer is friendlier would be exactly the kind of quiet
  substitution §11 forbids. Pin upstream.
- **Licence:** MIT (`LICENSE.md`, © 2019–2020 Amadeus IT Group / Paolo Iannino).
- **Latest release:** **none** — no GitHub releases, no tags. `CMakeLists.txt`
  sets project version 0.1.0. Pin by commit: HEAD
  `2cd19f9b86779a18f7fb63707c47574125bd374a` (2021-01-29, "fixed broken links
  in documentation"). GitHub API `pushed_at` is 2023-07-29 although the head
  *commit* is from 2021-01-29 — report both if maintenance is discussed.
- **Maintenance:** effectively unmaintained since 2021 (Travis-era CI files
  remain). Say so plainly; do not dress it up.
- **Build/toolchain:** CMake ≥ 3.5.1, C++11 compiler. Its `CMakeLists.txt`
  hardcodes Release flags `-std=c++11 -Wall -Ofast -flto` and an OpenMP option
  `THREADS` (default **4**) adding `-DMULTITHREADING -DNUM_THREADS=${THREADS}`
  when OpenMP ≥4.0 is found. Thread count is therefore a **compile-time**
  property (§3 rule F9: two builds). Install normally via `./install.sh`
  (runs `cmake` + `make install` + `ldconfig`); the benchmark build must
  replicate those flags exactly and record the compiler/CMake versions.
- **PMML/model coverage:** README: PMML general structure (preprocessing, data
  dictionary), **Tree-based models, Regression models, Ensembles of the
  previous**; docs link PMML 4.4. Verified in `src/core/modelbuilder.h`:
  top-level dispatch accepts only `MiningModel` (→ `EnsembleEvaluator`),
  `RegressionModel`, `TreeModel`; anything else throws
  `ParsingException("unsupported model type")`. Ensembles support
  majorityVote / weightedMajorityVote / average / weightedAverage / sum /
  modelChain (median/max/selectFirst are commented out in
  `multiplemodelmethod.h`). There is no NeuralNetwork/NaiveBayes/Clustering/
  Scorecard/SVM/kNN evaluator in `src/` — expect `unsupported` in the gate
  for those families, and let the gate prove it one way or the other.
- **Public scoring API (verified in `include/cPMML.h`):**
  ```cpp
  #include "cPMML.h"
  cpmml::Model model("IrisTree.xml");            // + Model(path, bool zipped)
  std::unordered_map<std::string, std::string> sample{{"sepal_length","6.6"}, ...};
  cpmml::Prediction p = model.score(sample);     // full result
  p.as_string(); p.as_double();                  // predicted value
  p.distribution();                              // unordered_map<string,double> probabilities
  p.num_outputs(); p.str_outputs();              // numeric / categorical Output fields
  std::string raw = model.predict(sample);       // minimal raw prediction (string)
  bool ok = model.validate(sample);              // DataDictionary validation
  ```
  Exceptions: `cpmml::ParsingException / InvalidValueException /
  MissingValueException / MathException`. Header warns incorrect PMML *may
  result in undefined behaviour* (user responsibility to supply compliant
  PMML) — the gate must treat crashes as `unsupported (crash)` with the signal
  recorded, never silently retry with a tweaked file.
- **Known limitations:** all inputs are **strings** (per-row parsing is part of
  its cost model — see §6); `predict()` deliberately skips probability/output
  computation and upstream documents it as faster than `score()` — the
  headline tier must use `score()` (§6.2) or the comparison is against a
  smaller output surface; no batch API; ensemble OpenMP parallelisation only
  fires `if (ensemble.size() > 25)`.

### 2.4 goscore (Go)

- **Repo:** https://github.com/asafschers/goscore — "Go Scoring API for PMML".
  (Near-name collisions exist — `Goscord/goscord` is a Discord wrapper etc.;
  the PMML goscore is asafschers' only. One 2025 blog post incorrectly shows
  import path `github.com/dmgk/goscore`; the canonical path is the repo path.)
- **Licence:** MIT (`LICENSE.txt`, © 2016 Asaf Schers).
- **Latest release:** **none** — no tags, no GitHub releases, **no `go.mod`**
  (pre-modules project). pkg.go.dev resolves it as pseudo-version
  `v0.0.0-20190823112107-6e6e174c153a`
  (https://pkg.go.dev/github.com/asafschers/goscore). Pin commit
  `6e6e174c153acb81cfdeb3c4d23b48481468a10f` (2019-08-23, merge PR #9).
- **Maintenance:** unmaintained since 2019-08-23 (GitHub `pushed_at` agrees).
  `.travis.yml` targets Go 1.9–1.12. Say so.
- **Model coverage:** README: "Currently supports Neural Network, Decision
  Tree, Random Forest and Gradient Boosted Models". Code additionally has
  logistic regression. **There is no generic PMML loader/dispatcher** — the
  caller must know the model type and unmarshal into the matching struct.
  Fixtures in-repo are PMML **4.3** (`fixtures/*.pmml` all `version="4.3"`;
  produced by JPMML-R / Rattle / JPMML-TensorFlow / JPMML-SparkML circa
  2017–2018). Expect PMML 4.4 dialect friction in the gate (§13).
- **Public scoring API (verified in source):**
  ```go
  // Random forest: xml.Unmarshal into goscore.RandomForest, or
  rf, err := goscore.LoadRandomForest("model.pmml")
  score, err := rf.Score(features map[string]interface{}, label string) (float64, error)
  score, err := rf.ScoreConcurrently(features, label)   // goroutine per tree
  // Gradient boosting:
  gbm, err := goscore.LoadGradientBoostedModel("model.pmml")
  score, err := gbm.Score(features map[string]interface{}) (float64, error)
  score, err := gbm.ScoreConcurrently(features)
  // Neural network:
  nn, err := goscore.NewNeuralNetwork(source []byte)
  s, err := nn.Score(feature map[string]interface{}, outputName string) (float64, error)
  // Logistic regression:
  lr, err := goscore.NewLogisticRegression(source []byte); lr.SetupNumbericPredictorMap()
  label, conf, err := lr.Score(args ...interface{}) (string, map[string]float64, error)
  // Single tree:
  node.TraverseTree(features map[string]interface{}) (float64, error)
  ```
  Semantics the gate must expose, not assume away:
  - `RandomForest.Score` returns the *fraction of trees voting for `label`*
    (caller supplies the label; full distribution requires `LabelScores`).
  - `GradientBoostedModel.Score` hardcodes `exp(sum)/(1+exp(sum))` (binary
    logistic) and reads its constant only for PMML versions 4.2/4.3
    (`fetchConst`) — regression GBMs and PMML 4.4 files are prime
    wrong-output candidates.
  - `LogisticRegression` handles `NumericPredictor`s only; categorical
    predictors/modelling of preprocessing are absent.
  - `Node.TraverseTree` assumes `Attrs[0]` is id and `Attrs[1]` is score —
    attribute-order fragile.
  - Preprocessing is minimal (a `NormDiscrete` hack inside the NN
    `DerivedField`); derived fields/normalization in real sklearn2pmml
    pipelines will likely mismatch — that is a correctness finding, not a
    harness bug to patch around.
- **Threading:** `ScoreConcurrently` spawns one goroutine per tree per row,
  governed by `GOMAXPROCS` (README example sets `runtime.GOMAXPROCS(runtime.NumCPU())`).
  Bulk rows are scored by looping `Score`/`ScoreConcurrently` in caller code.
- **Dependencies:** `github.com/mattn/go-shellwords` (used per-predicate in
  `SimpleSetPredicate.True` — re-parsed on every row, legitimately part of
  its cost); tests use `onsi/ginkgo` + `gomega` (harness must not need them).

### 2.5 Augustus (Python 2)

This is the entry most likely to be misidentified. Three GitHub names exist:

1. **`opendatagroup/augustus`** and **`modelop/augustus`** — the *same* project:
   shallow clones of both resolve to identical HEAD
   `404f091fd14b845699acdbd8cfc7403cd2c35d8e` (2013-12-18) with identical trees
   (Open Data Group → ModelOp lineage; `modelop` is the surviving org name).
   Use `modelop/augustus` as the citation URL, note the former name.
2. **`codersofthedark/augustus`** — a 3-commit personal copy (2013-06-24) whose
   tree is `tags/augustus-0.5.3.0/augustus-scoringengine` + examples
   (its `augustus/version.py` is byte-identical to the 0.5.3.0 tag's).
   **Not canonical; never benchmark it as "Augustus".**
3. **`Gaius-Augustus/Augustus`** — a gene-prediction program. Irrelevant name
   collision; explicitly out of scope.

- **Licence:** Apache-2.0 per the in-repo `LICENSE-2.0.txt` (both trunk and the
  0.5.3.0 tag). (SourceForge's old project page says GPLv2 — superseded by the
  in-repo licence file; cite the file, flag the discrepancy in print if the
  topic arises.)
- **Versions:** repo layout is `tags/augustus-<v>/…` plus `trunk/`.
  README: "we recommend that you use Augustus 0.5.2.0 or 0.5.3.0. The trunk,
  when it is ready, will be released as Augustus 0.6.0.0." Trunk
  `augustus/version.py` says `(0, 6, "b3")` → **0.6.b3**; the only git tag is
  `v0.6.b2`. **Benchmark entry = stable 0.5.3.0** (`tags/augustus-0.5.3.0/
  augustus-scoringengine`), per upstream's own recommendation; trunk 0.6.b3
  may appear only as a labelled sensitivity appendix, never substituted after
  seeing results.
- **Maintenance:** dead — last commit 2013-12-18, no releases on GitHub.
- **Runtime:** **Python 2 only.** The 0.5.3.0 `version.py` refuses Python 3
  ("ERROR: Augustus does not run under Python 3.x"); `setup.py` uses
  `raw_input`/`print` statements; requires NumPy + lxml. This dictates the
  whole Augustus strategy (§7, §12 Phase 5, §13): a pinned Python 2.7
  container, or an honestly documented NOT-RUN (§12.3).
- **PMML coverage:** DMG products page (https://dmg.org/pmml/products.html):
  0.4x = PMML 4.0 (Trees/Regression/NaiveBayes/Baseline), 0.5x = PMML 4.1
  (+Clusters/RuleSet), 0.6x = PMML 4.1 (Baseline/Clusters/Trees). Verified in
  trunk: `ModelLoader` defaults to `pmml-4-1.xsd`; `augustus/strict.py`
  registers only segmentation + baseline + trees + clustering model packages.
  A PMML 4.4 sklearn2pmml corpus is therefore *expected* to largely fail this
  gate — plan for the dialect question in §4.5 rather than discovering it
  mid-publication.
- **Public scoring API (verified in trunk source):**
  ```python
  from augustus.strict import *
  model = modelLoader.loadXml("model.pmml")        # ModelLoader.loadXml(data, validate=True, ...)
  result = model.calc({"petal_length": [1.5, 4.0], # columnar: field -> list of values (a "DataTable")
                       "petal_width":  [0.5, 1.2]})
  result.fields.look(...); result.output.look(...) # results as columnar DataTable
  # lower-level: model.calculate(dataTable, functionTable, performanceTable)
  ```
  (`calc` prepends DataTable construction to `calculate` — see §6 for the
  timing consequence.) Input is natively **columnar**, unlike every other
  entry's row-map shape.

### 2.6 pmmlruntime (the subject — same rules apply)

- API on this base: `Session::from_bytes(&env, bytes, SessionOptions::default())`
  / `from_file(...)` (`crates/pmmlruntime/src/session/session.rs:193,233`),
  `Session::run(&dyn Batch) -> BatchResult` (`session.rs:441`); `Batch` impls
  for `HashMap<String,Value>`, `Vec<HashMap<String,Value>>`, `[HashMap]`,
  `RecordBatch` (`session/batch.rs`). "Load" = XML unmarshal + `verify_raw` +
  `lower` + `verify_ir` + session build (`session.rs:194-198`).
- Threading on this base: **no per-session thread option exists**
  (`session/options.rs` carries only `graph_optimization_level`); the `Cpu`
  provider auto-shards with rayon for batches ≥256 rows / ≥4·threads rows,
  serial below (`session/providers/cpu.rs:72-82`). Thread control is via the
  global rayon pool (`RAYON_NUM_THREADS` env / global `ThreadPoolBuilder`) —
  the harness must set it in the environment *before* process start and log
  `rayon::current_num_threads()` in the fingerprint (§3 F9, §13).
- Known correctness stubs are enumerated in
  `docs/plans/ort-api-and-deployment-plan.md` §9.2 and §1.3.4 (empty-map
  `all_fixtures` counting SKIPs as ok). The §5 gate is the remedy; nothing in
  this plan may cite the 52-fixture suite as evidence of scored parity.

### 2.7 Converters used to build the corpus (not competitors)

- `sklearn2pmml` / JPMML-SkLearn (https://github.com/jpmml/sklearn2pmml,
  https://github.com/jpmml/jpmml-sklearn): sklearn pipelines → PMML.
- `jpmml-xgboost` (https://github.com/jpmml/jpmml-xgboost): XGBoost →
  PMML (supports XGBoost 0.4–3.1 per its README), usable standalone or as a
  sklearn2pmml plugin.
- `jpmml-lightgbm` (https://github.com/jpmml/jpmml-lightgbm): LightGBM →
  PMML (LightGBM ≥ 2.0, Java 11+).
- Caution from sklearn2pmml's NEWS: converter/training-version mismatches can
  silently produce wrong ensembles (e.g. XGBoost 3.3 DART handling). Hence
  §5.1: every generated model is sanity-checked oracle-vs-native-framework
  predictions *before* it enters the corpus, and the generation environment
  is lockfile-pinned (§4.4) with exact versions recorded in the manifest.
  Converter licences (AGPL-family for JPMML converters) apply to generation
  tooling only; generated PMML/data files carry this repo's licence.

---

## 3. Fairness protocol — numbered rules (binding once Phase 0 freezes)

These rules are frozen at Phase 0 exit (§12). Changing any of them after
timing data exists requires restarting the publication run (§12 Phase 8).

**Pinning & builds**

- **F1. Pin everything, by digest where possible.** Library versions (§2),
  JDK (Temurin 21 LTS, exact patch recorded), Scala/sbt, Go, Rust (exact
  `rustc` via lockfile + recorded `--version`; workspace `Cargo.lock`
  committed), GCC/CMake, Python + NumPy/lxml, converter lockfile, corpus
  SHA-256s, harness git commits, container image digests. Record all in
  `bench/competitors/PINS.md` + the run fingerprint (§7.4). "Latest" is banned
  as a version spec anywhere in the harness.
- **F2. Release/production builds only, upstream defaults.** Rust:
  `--release --locked`. JPMML/pmml4s: published Maven artifacts (no locally
  rebuilt SNAPSHOTs). cPMML: its own CMake Release flags (`-Ofast -flto`)
  unchanged. Go: `go build` with defaults recorded (`-race` off — a race build
  is not a production build). Augustus: installed package as-is. Any build
  scaffolding needed to make a dead project configure on a modern toolchain
  (e.g. adding a `go.mod` that only declares module path + dependency) is
  allowed **iff** it touches no scoring code, and is listed verbatim in that
  adapter's `PATCHLOG.md`. Scoring-code patches move the entry out of the
  headline (§12.3).
- **F3. Same models, same bytes, same rows.** One corpus (§4); adapters may
  not regenerate, simplify, prune or dialect-convert PMML per-library except
  through the predeclared dialect mechanism of §4.5.
- **F4. One JDK for both JVM entries.** Temurin 21 (fallback 17, §2.1) with
  identical JVM flags for JPMML and pmml4s except where an API forces a
  difference (documented). Heap fixed (`-Xms=-Xmx`, sized in PINS.md), GC =
  JVM default (G1) for that JDK — do not hand-pick a GC per library.
- **F5. Competitor settings = upstream-documented production settings.**
  JPMML metro runtime (README-recommended) · pmml4s published 2.13 artifact ·
  cPMML Release/OpenMP per its CMake · goscore defaults · Augustus
  `loadXml` defaults. Deviations must be justified in PINS.md *before* the
  pilot, never tuned after seeing timings.

**Threads**

- **F6. Headline = 1 application thread, whole process pinned to 1 core.**
  Secondary = N (= physical cores in the cpuset, recorded) with the
  per-runtime mapping in F9. Headline and secondary are never averaged.
  Background runtime threads (JVM GC/JIT, Go sysmon) are part of each
  ecosystem's cost and are disclosed, not hidden (§8).
- **F7. Thread env is set explicitly and logged** for every process:
  `RAYON_NUM_THREADS`, `GOMAXPROCS`, `OMP_NUM_THREADS`, plus BLAS thread
  caps (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`=1 for
  the single-thread tier — NumPy must not secretly parallelise Augustus).
- **F8. Batch-throughput secondary uses native batch where the library has
  one** (pmmlruntime `RecordBatch`/rayon batch, Augustus columnar `calc`),
  otherwise a caller loop over rows. Every published batch cell carries a
  `batch_api` label (§6.3) so a native-batch-vs-row-loop contrast is visible.
- **F9. Per-runtime thread mapping (complete table; no improvisation):**

  | Library | threads=1 (headline) | threads=N (secondary) |
  |---|---|---|
  | pmmlruntime | `RAYON_NUM_THREADS=1` (process start), log `current_num_threads()` | `RAYON_NUM_THREADS=N`; native `run(batch)` |
  | JPMML-Evaluator | direct loop on main thread; `-XX:ActiveProcessorCount=1` **recorded but see §8.2** — flags frozen in PINS.md | fixed pool of N threads calling `evaluate` concurrently on the shared evaluator (thread-safe per upstream) |
  | pmml4s | direct loop on main thread | fixed pool of N threads calling `predict` on the shared model (pilot-verified; Association-transactional excluded from corpus anyway) |
  | goscore | `GOMAXPROCS=1`, serial `Score` | `GOMAXPROCS=N`, `ScoreConcurrently` per row (its native parallel API) |
  | cPMML | build with `-DTHREADS=1` (OpenMP off), `OMP_NUM_THREADS=1` | rebuild with `-DTHREADS=N`, `OMP_NUM_THREADS=N` (ensemble `parallel for` if size > 25) |
  | Augustus | single process, BLAS threads = 1 | native: N/A (no thread-parallel API) — report `n/a (no native parallel API)`; do not invent a multiprocessing harness and call it Augustus |

**Warmup & measurement per ecosystem**

- **F10. Warmup is mandatory, counted, and discarded — identically in spirit
  per ecosystem:** JVM via JMH warmup iterations (absorbs JIT + JPMML static-
  cache first-evaluate cost), Go/Rust/C++ via explicit warmup loops with the
  same prepared inputs, Augustus via discarded `calc` calls. Warmup counts
  are frozen in the pilot (§12 Phase 2) and printed in every table footnote.
  Cold-load measurement always discards a predeclared number of initial
  in-process loads (default 5) so first-load class-loading/JIT is not sold as
  "parse time" — and the discarded loads' times are still in the raw log.
- **F11. Frameworks:** JPMML + pmml4s → **JMH** (programmatic `Options`, forks
  = external repetitions, `@State` holding model + prepared inputs, results
  consumed via `Blackhole`); Go → `testing.B` for throughput samples **plus**
  a manual per-row timing loop for latency percentiles (both labelled);
  Rust → **Criterion** for throughput/cold samples **plus** a manual loop
  for percentiles (Criterion alone does not give per-row p50/p95/p99);
  C++ → **google-benchmark** for throughput **plus** manual loop for
  percentiles; Augustus → manual `time.perf_counter()` loops (no framework
  exists; that is fine and disclosed). Dead-code elimination is checked by
  consuming every result (blackhole/`black_box`/accumulator) and by the
  correctness mode running through the *same* scoring call.
- **F12. Order rotation & cooldown.** The runner executes cells in rotating
  library order per external round (round-robin/Latin-square), inserts idle
  cooldown between heavy cells, and records load average before/after each
  cell. No library gets "first, cold-cache-free" position systematically.

**Statistics (summary; formulas in §9)**

- **F13. One predeclared estimator:** per cell, median across external
  repetitions of per-repetition medians; ratio-of-medians per model; corpus
  headline = median of per-family ratios (§9). Means may be printed in
  appendices but never headline.
- **F14. No outlier deletion.** The only permitted exclusions are the
  predeclared ones in §9.4 (warmup discards; crashed rep rerun once, logged).
  Anything else stays in, including spikes — they widen CIs and that is the
  point.
- **F15. Repetitions are fixed before the publication run** (§9.2): external
  repetitions R per cell (default 7; JMH forks = R for JVM cells), internal
  samples per repetition per workload (§9.2 table). "Run it again because
  that looked close" is forbidden; an unstable cell is flagged UNSTABLE (§9.4).

---

## 4. Corpus specification

### 4.1 Model families (core corpus — all must pass the §5.1 oracle sanity check or be dropped *before* timing)

| ID | Family | Trained with | Converted via | Target PMML shape | Notes |
|---|---|---|---|---|---|
| `tree-clf` | Decision tree classifier (depth ≥ 8) | sklearn `DecisionTreeClassifier` | sklearn2pmml | `TreeModel` | also the single-tree path goscore/cPMML support |
| `tree-reg` | Decision tree regressor | sklearn | sklearn2pmml | `TreeModel` | |
| `rf-clf` | Random forest classifier (≥200 trees) | sklearn `RandomForestClassifier` | sklearn2pmml | `MiningModel` (majorityVote/average) | RF probability averaging is a key correctness probe |
| `rf-reg` | Random forest regressor (≥200 trees) | sklearn | sklearn2pmml | `MiningModel` (average) | |
| `xgb-clf` | XGBoost classifier (≥300 rounds) | XGBoost sklearn API | sklearn2pmml (JPMML-XGBoost plugin) | `MiningModel` (sum) | goscore GBM path is literally written for this shape — and hardcodes sigmoid (§2.4) |
| `xgb-reg` | XGBoost regressor (≥300 rounds) | XGBoost | sklearn2pmml | `MiningModel` (sum) | expected goscore wrong-output probe |
| `lgbm-clf` | LightGBM classifier (≥300 rounds) | LightGBM sklearn API | sklearn2pmml (JPMML-LightGBM plugin), categorical features native | `MiningModel` (sum) | |
| `lgbm-reg` | LightGBM regressor | LightGBM | sklearn2pmml | `MiningModel` (sum) | |
| `logreg` | Logistic regression (scaled pipeline) | sklearn `PMMLPipeline(StandardScaler, LogisticRegression)` | sklearn2pmml | `RegressionModel` (+ DerivedField/NormContinuous if emitted) | preprocessing-in-PMML probe; goscore LR path |
| `linreg` | Linear regression | sklearn pipeline | sklearn2pmml | `RegressionModel` | cPMML regression path |
| `mlp-clf` | MLP classifier (e.g. 64–32 hidden) | sklearn `MLPClassifier` | sklearn2pmml | `NeuralNetwork` | goscore NN path; pmml4s/JPMML supported; cPMML expected unsupported |
| `gnb-clf` | Gaussian Naive Bayes | sklearn | sklearn2pmml | `NaiveBayesModel` | Augustus 0.5-only family |
| `kmeans` | K-Means clustering (k=8) | sklearn | sklearn2pmml | `ClusteringModel` (center-based) | Augustus 0.5/0.6 family; pmmlruntime `distributionBased` guard exists (§2.6) |
| `svm-clf` | SVM RBF classifier | sklearn `SVC(probability=True)` | sklearn2pmml | `SupportVectorMachineModel` | dense-math counterpoint to trees |
| `scorecard` | Scorecard (reason codes) | JPMML test corpus fixture (extended corpus only) | — (hand fixture) | `Scorecard` | only if a maintained fixture is available; otherwise mark family `no-fixture` in the matrix — do not hand-invent one casually |

Extended corpus (correctness-only unless every library passes): LogisticRegression
on the categorical-heavy shape, plus the existing `bench/pmml/` 52 fixtures
scored *properly* (§5.4) — including the known-tricky ones (`MissingValueStrategyTest`
`weightedConfidence`, `GaussianProcessTest`, `TimeSeriesTest`, `TextTest`,
`BayesianSimpleTest`, `AssociationOutputTest`). Extended-corpus results publish
as coverage, never mixed into headline ratios.

Model **sizes**: target PMML files in the 0.5–20 MB range for ensemble families
(record exact `size_bytes`, tree counts/rounds, depth, feature count in the
manifest). The 2–3 KB `bench/pmml/` fixtures are correctness probes, not
performance models.

### 4.2 Feature shapes

| Shape | Definition | Used by |
|---|---|---|
| `numeric` | 20 continuous features, `make_classification`/`make_regression`, standardised-ish scales | most core models |
| `categorical-heavy` | 8 categorical (cardinality 4–20, string levels) + 4 continuous, native categorical handling in the pipeline (no one-hot explosion hiding the categorical path) | `lgbm-clf`, `tree-clf` variant, `logreg` variant |
| `wide` | 200 continuous features | `rf-clf`-wide, `mlp-clf`-wide (keeps NN honest), `linreg`-wide |

Trainer/test inputs are generated once (train n=20,000 for fitting;
test n=100,000 rows stored, §4.3). Batch sizes are nested prefixes of the same
test rows: first 1 / first 100 / first 10,000 / all 100,000 — so batch
comparisons reuse identical material.

### 4.3 Data generation, seeds, checksums

- One generator script `bench/corpus/generate_corpus.py` (pinned env,
  §4.4) producing, per model/shape: `bench/corpus/v1/models/<id>.pmml`,
  `bench/corpus/v1/data/<shape>.csv` (+ `<shape>.schema.json`, §7.3),
  and `bench/corpus/v1/manifest.json` containing: generator git SHA,
  dependency lockfile hash, `numpy`/`sklearn`/`xgboost`/`lightgbm`/
  `sklearn2pmml`/`jpmml-*` versions, seeds (single master seed constant in
  the script, e.g. `20261215`; per-dataset sub-seeds derived deterministically),
  SHA-256 of every `.pmml`/`.csv`, row counts, column types, conversion
  options used. CSVs are stored `.csv.gz`; SHA-256 is over the *uncompressed*
  bytes.
- Determinism rule: adapters verify the manifest hashes at start-up and
  refuse to run on mismatch. If regeneration on a different BLAS/platform
  yields different bytes, the committed files win (never regenerate silently
  before a publication run).
- Missing values: core test rows contain **no** missing values (MiningSchema
  default treatments differ per library and would confound timing). A
  separate correctness probe set (`probe-missing`, 1,000 rows with ~1% empty
  fields on models whose MiningSchema defines a treatment) runs in §5 only.

### 4.4 Generation environment pinning

Create `bench/corpus/requirements.lock` (pip-compile style, with hashes) in
Phase 0: Python 3.12.x (exact patch recorded), current-stable-at-freeze
`scikit-learn`, `xgboost`, `lightgbm`, `sklearn2pmml` (JPMML converters pull
their Java side via the package), `numpy`, `pandas`. The *versions actually
chosen* are whatever is latest-stable on the freeze date, recorded in
PINS.md — this plan deliberately does not invent future version numbers.
Generation runs in a container built from that lockfile; the JDK used by
sklearn2pmml's Java converter is the pinned Temurin 21.

### 4.5 Intersection vs extended, and the dialect problem

- **Intersection corpus** = core models passing §5 for **all six** entries
  (pmmlruntime + five competitors). Headline ratios are computed *pairwise*
  (pmmlruntime vs one competitor) on the intersection of just those two, and
  the all-six intersection is published as the strictest headline.
- **Extended corpus** = everything else, published per-library-vs-oracle.
  A model being extended-only is a coverage fact (§5.3), never a reason to
  hide it.
- **Dialect variants (predeclare-or-never):** Augustus speaks PMML 4.1,
  goscore fixtures are 4.3-shaped, current converters emit 4.4. If Phase 1
  finds the all-six intersection empty or <3 families for this reason alone,
  the executor may — **before any timing** — add dialect variants: the same
  fitted model converted with converter options targeting PMML 4.1/4.3 where
  the tooling supports it, as separate corpus IDs (`<id>@4.1`), each
  oracle-verified against the 4.4 original (same outputs within tolerance)
  and labelled `dialect` in every table. Inventing dialects *after* seeing
  timings, or per-library hand-edited PMML, is forbidden (F3).
- Expected intersection (to be confirmed by the gate, not assumed): tree and
  linear-regression families. If that expectation holds, the honest headline
  is "on tree/linear models all six agree; on ensembles the comparison is
  pairwise vs JPMML/pmml4s/cPMML/goscore" — print exactly that.

---

## 5. Correctness gate — before any timing, no exceptions

### 5.1 Reference oracle pipeline

1. **Sanity (converter check):** for each generated model, compare
   JPMML-Evaluator (pinned, `verify()` called — it self-checks against
   embedded ModelVerification data when present) outputs on the 1,000-row
   correctness slice against the *native framework's* own predictions
   (sklearn/XGBoost/LightGBM `predict`/`predict_proba` on the same rows,
   mapped to PMML output semantics). Disagreement beyond §5.2 tolerances ⇒
   the *model* is dropped from the corpus and logged (converter bug, not a
   library bug). This step uses the generation environment, not a harness.
2. **Oracle outputs:** the JPMML harness in `--mode correctness` scores the
   slice and writes `bench/corpus/v1/expected/<model-id>.jsonl` (§7.3).
   These files are committed; they are the reference for every other adapter.
   (Oracle = competitor, by necessity — JPMML is the de-facto reference
   implementation, §2.1. Mitigation: step 1's independent native check, and
   the oracle version is pinned and disclosed in every table.)

### 5.2 Comparison rules (predeclared tolerances)

Compare per row, per output field, after mapping each adapter's outputs to
the canonical semantics in the schema sidecar (predicted label/value,
per-category probabilities, regression value, cluster id — §7.3):

| Output kind | Pass rule |
|---|---|
| Categorical predicted label | exact string equality |
| Probability / regression / continuous | `\|a−b\| ≤ atol + rtol·\|b\|` with `atol = rtol = 1e-6` |
| Integer-valued | numeric rule above, then exact after rounding both to nearest int *only if* the field is declared integer in the schema |
| Missing/NaN | both missing ⇒ pass; exactly one missing ⇒ fail |
| Cluster id / entity id | exact (ids are arbitrary: compare via the oracle's id→name mapping if the schema declares one, else exact) |

Report, per (library × model): rows compared, rows passed, max abs/rel diff,
first failing row index + expected/actual. **Pass = 100% of slice rows.**
Anything less is `wrong-output` (with the numbers published), even if it is
99.9%.

### 5.3 Statuses and the coverage matrix

Per (library × model) exactly one status:

- `supported` — loads, scores the slice, all rows within tolerance. **Only
  these cells may be timed.**
- `unsupported` — load/score exception. Record exception class + first 500
  chars of message in the log; crash ⇒ `unsupported (crash, SIG…)`.
- `wrong-output` — scores but fails §5.2. Record max diffs + first failure.

The matrix (libraries × corpus models, cells = status) is a **publication
artefact** (§10.3), printed next to timings. pmmlruntime is a row like
everyone else; its known stubs (§2.6) are expected to appear here if triggered.

### 5.4 Extended fixtures

Run the same gate over `bench/pmml/*.pmml` (52 fixtures) with their
JPMML-corpus inputs where available, else the §4.3 probe rows. This
replaces the empty-map `all_fixtures` smoke test *for benchmark claims*
(the unit test itself is untouched by this plan). Fixture results publish as
an appendix matrix; a fixture family that no entry supports is still printed.

### 5.5 Gate exit criteria

Phase 1 exits only when: oracle outputs committed; matrix complete for all
six entries × core corpus (a NOT-RUN entry has a §12.3 log, not a blank);
every `supported` cell's timing eligibility is therefore decidable without
re-running correctness during the publication run (adapters re-verify hashes
and run a 10-row smoke internally, but the gate result is the committed one).

---

## 6. What exactly is timed (conversion fairness)

### 6.1 Load (cold) — definition per library

Timed interval: from the library's documented load entry point being called
with the PMML bytes/file already in memory, to a ready-to-score model object.
File I/O is excluded for all (bytes pre-read); XML parse + model building/
lowering/validation the library performs internally is **included** — that
work is part of the product being compared. Per-library mapping:

| Library | Timed load call | Included by construction |
|---|---|---|
| pmmlruntime | `Session::from_bytes` | unmarshal + verify_raw + lower + verify_ir + session build |
| JPMML-Evaluator | `LoadingModelEvaluatorBuilder.load(...).build()` | JAXB parse + evaluator build ( `verify()` **excluded** — it is a self-check, not needed to score; the correctness mode calls it untimed) |
| pmml4s | `Model.fromBytes` / `fromFile` | XML parse + model build |
| cPMML | `cpmml::Model(path)` (bytes written to tmpfile by harness, untimed) | RapidXML parse + evaluator build |
| goscore | `xml.Unmarshal` into the model struct (+ `Load*` helpers where used) | XML decode only — goscore does no lowering/validation; disclose this asymmetry in the cold table footnote |
| Augustus | `modelLoader.loadXml(path)` | lxml parse (+ XSD validation if `validate=True`; use the default and record it) |

### 6.2 Scoring — output surface tier

Headline scoring materialises the **canonical primary outputs**: predicted
label/value **and**, for classification models where the oracle emits them,
the full per-category probability distribution, decoded to plain values
(JPMML `EvaluatorUtil.decodeAll`, pmmlruntime `run` output map, pmml4s
`predict` result map, cPMML `score()` + `distribution()`, goscore
`LabelScores`/`Score(label)` per label as its API demands, Augustus
`result.output` columns). A library's minimal-prediction shortcut
(cPMML `predict()`, goscore single-label `Score`) may be timed only as a
separately labelled secondary tier (`predict-only`), never against another
library's full-output tier.

### 6.3 Input shapes — pre-materialised, conversion measured separately

Adapters receive, per row, already-materialised native inputs prepared
**outside** the timed loop from the shared CSV + schema sidecar:

| Library | Native input (timed loop) | Preparation (untimed, separately timed in `prepare` mode) |
|---|---|---|
| pmmlruntime | `HashMap<String,Value>` per row; `RecordBatch` for the native-batch secondary | CSV parse + `string_to_value` interning |
| JPMML-Evaluator | `Map<String,FieldValue>` via `InputField.prepare(raw)` (the documented encode step) | CSV parse + `prepare` per field |
| pmml4s | `Map[String,Any]` (or `Series.fromArray` — pick one in the pilot, record it) | CSV parse + type conversion |
| cPMML | `unordered_map<string,string>` | CSV parse + stringification |
| goscore | `map[string]interface{}` | CSV parse + type conversion |
| Augustus | columnar `dict[field, list]` (its only shape) | CSV parse + column packing (timed in `prepare`; single-row workload uses 1-element columns — documented handicap of its API, §2.5) |

Rules: (a) the `prepare` submode times CSV→native conversion per 10k rows
and publishes it in an appendix table; if any library's prepare exceeds 10%
of its scoring time on a headline cell, the aggregate report must print a
scoring+prepare combined secondary number for that cell (§9). (b) No adapter
may cache prepared inputs *across* timed repetitions in a way the others
cannot (all prepare once per process, memory-resident — same for everyone).
(c) Input values are identical numerics/strings for all adapters; float
formatting for string-typed libraries (cPMML) uses the CSV's own decimal
text, never a re-formatted float.

### 6.4 Workload classes (never averaged together)

1. **cold** — §6.1, in-process repeated loads (F10 discards).
2. **single** — one row per scoring call, cycling through 1,000 distinct
   pre-materialised rows (not one hot row — avoids branch/cache artefacts
   of the old bench), reporting p50/p95/p99 + mean.
3. **batch** — 100 / 10,000 / 100,000 rows calling the library's native
   batch entry if it has one (F8), else a row loop; `batch_api` column
   (`native-batch` | `row-loop` | `columnar-calc`) on every row.
4. **prepare** — §6.3 conversion cost (appendix).
5. **process-cold** (secondary, optional): fresh-process wall time to
   load+score-first-row, minus a measured empty-programme baseline per
   ecosystem, both numbers published. Never the headline cold number.

---

## 7. Harness architecture

### 7.1 Repository layout (to be created by the executor)

```
bench/
  BENCHMARK_PLAN.md          ← this file
  BENCHMARK.md               ← rewritten at publication (§10)
  corpus/
    generate_corpus.py  requirements.lock  manifest.json
    models/  data/  schemas/  expected/        (v1/…)
  competitors/
    PINS.md                  ← frozen versions/flags (§3), PATCHLOG per entry
    README.md                ← how to build/run each adapter
    _shared/  schemas/*.schema.json
    runner/bench_runner.py   ← orchestration, rotation, pinning, fingerprint (§7.4)
    aggregate.py             ← stats + tables/graphs (§9, §10)
    pmmlruntime/  jpmml/  pmml4s/  goscore/  cpmml/  augustus/
        Dockerfile  build scripts  adapter source  PATCHLOG.md
        src/                 ← fetched competitor sources (GITIGNORED, §7.5)
  results/
    .gitignore               ← raw local runs ignored…
    <run-id>/                ← …except the publication run, committed (§7.6)
        env.json  raw/*.jsonl  correctness/  aggregated/  logs/  SHA256SUMS
```

### 7.2 Adapter contract (every entry implements the same CLI)

```
bench_<lib> --model <pmml> --data <csv> --schema <schema.json>
            --mode correctness|cold|single|batch|prepare
            --batch-size N --threads T --reps R --seed S
            --out <file.jsonl>
```

- `correctness`: score the schema-declared slice, write one JSONL record per
  row (§Appendix B) to `--out`, exit non-zero on load/score exception with the
  exception text on stderr (runner records status; §5.3).
- `cold|single|batch|prepare`: run the §3/F10–F11 protocol, write one raw
  result record (§Appendix B) per external repetition to `--out`.
- Every adapter prints, at start-up, its library version + the thread/env
  facts of F7 to stderr (runner captures into the log + fingerprint).
- Adapters must not read any oracle/expected files (no fitting the test).

### 7.3 Shared formats

Defined fully in Appendix B: input CSV (header = active fields in MiningSchema
order), schema sidecar JSON (fields, canonical outputs, tolerances instance),
expected-outputs JSONL, raw-results JSONL (library, version, model, workload,
batch, threads, reps, **raw samples array**, env fingerprint reference).
The runner validates every adapter output against `_shared/schemas/*.json`
before accepting a cell.

### 7.4 Runner duties

`bench_runner.py`: reads a frozen run-plan file (cells × configs from
PINS.md); verifies corpus hashes; captures the §8 fingerprint (`env.json`);
executes cells in F12 rotation under `taskset` with recorded cpusets and
thread env; enforces per-cell timeouts (a timeout is a logged failed rep,
§9.4); streams adapter stdout/stderr to `logs/`; never retries silently.
`aggregate.py`: pure function raw JSONL → tables/graphs (§9–§10); takes no
library input beyond `--results` dir, so a reviewer can re-derive every
printed number from committed raw data alone.

### 7.5 No vendored competitor code

Fetched competitor sources live in gitignored `src/` dirs (add
`bench/competitors/*/src/` to `.gitignore` as part of implementation);
builds fetch by pinned SHA/artifact through the Dockerfiles/fetch scripts,
which are committed. CI gate (a `bench_runner.py --verify` check): `git
status` must show no competitor source files staged. JVM entries consume
published Maven artifacts only.

### 7.6 Results archive

The publication run directory (§8.3) is committed in full: raw JSONL, logs,
env fingerprint, aggregated tables, `SHA256SUMS` over all of it, plus a
tarball asset attached to the GitHub Release for the benchmark tag
(`bench-vYYYYMMDD-<pmmlruntime-version>`). Local/dev runs stay gitignored.

---

## 8. Environment & execution operations

### 8.1 Publication machine: bare metal, builds in containers

- **Decision:** build artefacts inside pinned containers (image digests in
  PINS.md), but run the publication timing on a **dedicated bare-metal host**
  (not shared CI runners — hosted-runner jitter would dominate the CIs of
  §9). Same host class for all libraries in one publication run; never mix
  machines inside a run.
- Docker-vs-bare-metal for the *timed* processes: run binaries directly on
  the host (no container namespace overhead, no cgroup CPU throttling surprises).
  Augustus is the exception: Python 2.7 realism requires its container to
  *be* the runtime — run it inside its pinned container on the same host,
  with `--cpuset-cpus` pinning, and disclose the asymmetry (it is the only
  entry whose runtime cannot exist on the host; container CPU overhead for a
  CPU-bound interpreter loop is negligible, but print the caveat).
- Record: CPU model/microcode, physical/logical topology (`lscpu -e`),
  RAM, kernel, OS, governor (`cpupower frequency-info`), turbo state
  (`/sys/devices/system/cpu/intel_pstate/no_turbo` if present), load average
  before/after each cell, AC/battery state. Performance governor is required;
  if the host cannot set it, say so in the report instead of pretending.

### 8.2 CPU pinning

- Single-thread tier: `taskset -c <one physical core>` (choose a core whose
  hyperthread sibling is idle/offline if the topology allows; record the
  choice). This pins JVM GC/JIT threads onto the same core too — disclosed
  as part of the JVM entries' cost (F6). PINS.md freezes the JVM flags
  (including whether `-XX:ActiveProcessorCount=1` is set) before the pilot;
  whichever is chosen applies to both JVM entries.
- N-thread tier: `taskset -c <N distinct physical cores>` (HT siblings only
  if fewer physical cores than N; record exact cpuset per run).
- Go/Rust/C++ thread env per F7/F9 set in the runner, never by hand.

### 8.3 One-shot publication run vs nightly

- **Nightly CI (existing workflows): smoke only** — correctness slice on 2–3
  models + a 60-second timing sanity that asserts only "ran and produced
  numbers within an order of magnitude". Nightly numbers are never published
  as claims.
- **Publication run: one orchestrated, attended, bare-metal session**
  (§12 Phase 8 checklist), producing the single committed run directory.
  If it is invalidated mid-way (thermal event, neighbour noise, crash storm),
  it is discarded whole — never patched with cells re-run days later on a
  different machine state. A second machine may host a *replication*
  appendix run, labelled as such.

---

## 9. Statistics & aggregation

### 9.1 Estimators

Per cell (library × model × workload × batch × threads):
`rep_median[r]` = median of internal samples in external rep `r`;
**cell estimate = median_r(rep_median[r])**, spread = IQR + min–max across reps,
plus CV across reps. Latency workload (`single`) additionally reports
p50/p95/p99 pooled over reps' samples (percentiles from pooled samples;
median across reps is still the headline estimator).

### 9.2 Repetition counts (frozen at pilot exit, defaults shown)

| Workload | External reps R | Internal samples per rep |
|---|---|---|
| cold | 7 processes/forks | ≥50 loads after 5 discarded (JVM: JMH forks handle this; else manual) |
| single | 7 | ≥10,000 rows scored (per-row samples kept up to the first 20k) |
| batch 100 | 7 | ≥200 batch calls |
| batch 10k | 7 | ≥50 batch calls |
| batch 100k | 7 | ≥10 batch calls |
| prepare | 3 | 3 conversions of 10k rows |

JMH: forks = R (fresh JVM each), warmup/measurement iterations sized in the
pilot so each fork's measurement ≥5 s of work per benchmark where feasible;
record the exact JMH `Options`. Criterion: `sample_size`/measurement-time
recorded; Go `testing.B`: `-benchtime` recorded. The pilot may *raise* counts
for slow cells (Augustus on 100k rows); it may not lower them, and any change
is frozen in PINS.md before Phase 8.

### 9.3 Ratios and claims arithmetic

- Cell ratio for competitor C vs pmmlruntime P: `median_C / median_P` on
  identical (model, workload, batch, threads) cells, both `supported` (§5).
- Ratio CI: nonparametric bootstrap over the R rep-medians of each side
  (10,000 resamples, fixed seed 20261215, percentile 2.5/97.5). With R=7 this
  CI is coarse — that coarseness is honest and will show.
- Corpus headline for C: first median within each family over its sizes/
  dialects, then **median across families** (equal family weight; print the
  geometric mean alongside for reference, never as the headline).
- A cell/Corpus claim "pmmlruntime is faster" requires the ratio CI lower
  bound > 1.0. The public "× faster" figure is that **lower bound**, rounded
  *down* to one decimal. CI spanning 1.0 ⇒ print **tie / no distinguishable
  difference**. Losses print as losses with the same prominence (§11).

### 9.4 Outliers, failures, unstable cells

- No trimming, no winsorising, no MAD filters on reported samples (F14).
- Discarded-by-design samples (F10 warmups) are still written to raw logs.
- A crashed/timed-out rep is rerun **once**, both attempts logged; a second
  failure marks the cell `failed` (published as such, excluded from ratios,
  listed in the matrix footnote — never silently dropped).
- If rep-median CV > 10% on any headline cell, the publication run is
  invalidated and repeated whole on a quieter machine/session (§8.3); the
  invalidated run's logs are kept in the archive with a `INVALIDATED.md` note.

### 9.5 Aggregation outputs

`aggregate.py` emits: `aggregated/cells.csv` (every cell + estimate + CI),
`aggregated/coverage.csv` (§5.3 matrix), `aggregated/headline.json`
(per-competitor corpus medians + CIs + claim sentences inputs), and the
Markdown/plots of §10. All numbers in `BENCHMARK.md` must be traceable to a
`cells.csv` row (reviewer checklist, Appendix C).

---

## 10. Publication templates

> All numbers in this section are **ILLUSTRATIVE PLACEHOLDERS** showing the
> intended presentation. They are not results and must never be quoted.

### 10.1 Headline table (single-thread, intersection corpus)

| Workload | vs JPMML-Evaluator 1.7.9 | vs pmml4s 1.5.8 | vs cPMML 0.1@2cd19f9 | vs goscore @6e6e174 | vs Augustus 0.5.3.0 |
|---|---|---|---|---|---|
| single-row latency (median ratio) | ×0.0 [CI ×0.0–×0.0] | … | … | … | … |
| runs won / tied / lost (of N models) | 0 / 0 / 0 | … | … | … | … |
| cold load (median ratio) | ×0.0 […] | | | | |
| batch 10k throughput (median ratio) | ×0.0 […] | | | | |

Footnote (mandatory): machine, corpus version + hash, pins, "full data:
`bench/results/<run-id>/`", and the losses/ties sentence (§11.2).

### 10.2 Per-model table (one competitor per table; losses bolded as losses)

| Model (PMML bytes) | pmmlruntime median | competitor median | ratio [95% CI] | verdict |
|---|---|---|---|---|
| `tree-clf@p` (ILLUS.) | 0 ns | 0 ns | ×0.0 [×0.0–×0.0] | faster / tie / slower |

### 10.3 Coverage matrix (mock shape)

| Model | pmmlruntime | JPMML | pmml4s | cPMML | goscore | Augustus |
|---|---|---|---|---|---|---|
| `tree-clf` | supported | supported | supported | supported | supported? | ? |
| `mlp-clf` | ? | supported | supported | unsupported | ? | unsupported |
| … | | | | | | |

Cells show status (§5.3) and, for `supported`, are hyperlinked to the
per-model timing table; `wrong-output` cells show max-diff. **This matrix is
printed in `BENCHMARK.md` above the timing tables.**

### 10.4 Graphs (exact list, all from `cells.csv`)

1. Forest plot: per-model single-row ratios vs each competitor with CIs
   (log × axis, ×1 line, ties visually crossing it).
2. Cold-load grouped bars (log scale) per model × library (supported cells only).
3. Batch throughput vs batch size lines (1/100/10k/100k), per library, one
   panel per model family, `batch_api` in the legend.
4. Single-row latency p50/p95/p99 grouped bars per model.
5. Coverage heatmap (status colours) — same data as §10.3.

### 10.5 Headline sentence template (the only permitted form)

> "On <date>, on <machine>, corpus <version/hash>, pmmlruntime <ver> scored
> single rows a median of **≥A×** (95% CI B×–C×) faster than <library> <ver>
> across N intersection models; outcomes: W wins, T ties, L losses. Cold
> load: ≥D× (CI …). Full raw data, coverage matrix and re-run instructions:
> `bench/results/<run-id>/`."

Template variables are filled mechanically from `headline.json` (§9.5). Any
shortened form (README badge, release notes, social post) must keep the
corpus/machine/date qualifiers and point at the full table (§11).

---

## 11. Public promotion of pmmlruntime & ethics rules

### 11.1 Claim standard

A public claim may state at most: the §10.5 sentence (or its table), with
"×" = CI lower bound (§9.3), corpus/machine/version qualifiers, and a link to
raw data. "Fastest PMML runtime" style absolutes are banned unless every
in-scope competitor cell is a CI-supported win — including ties/losses
disclosed in the same breath, which in practice means: don't.

### 11.2 Forbidden practices (any one invalidates the publication)

1. Cherry-picking models, rows, hosts, repetitions, or time windows after
   seeing results; re-running only unfavourable cells.
2. Splitting by competitor configuration post hoc (e.g. quoting JPMML
   transpiled where it is slower, interpreted where it is faster; cPMML
   `predict()` vs others' full `score()`).
3. Comparing across tiers (native batch vs row loop, full-output vs
   predict-only, threads=1 vs N) in one number.
4. Trimming outliers, switching mean↔median, or dropping reps without the
   §9.4 paper trail.
5. Hiding `unsupported`/`wrong-output` cells, ties, or losses; averaging them
   away into a corpus statistic without printing the coverage matrix.
6. Tuning only pmmlruntime (flags, harness special-cases) after the pilot
   freeze; competitor builds below their production defaults (F2/F5).
7. Quoting the superseded 2026-08-28 numbers (§1) once the new results exist.
8. Presenting the oracle's own cells without disclosing that JPMML is both
   oracle and competitor (§5.1).

### 11.3 Disclosure & courtesy duties

- Publish: raw data + `SHA256SUMS`, env fingerprint, PINS.md, PATCHLOGs,
  coverage matrix, invalidated-run notes, and this plan (frozen copy tagged
  with the benchmark release).
- Before announcing, send each competitor upstream a link to their rows and
  the re-run instructions, with a reasonable correction window (suggested 14
  days). Courtesy, not veto: log any response (and upstream fixes) in the
  results dir; if an upstream corrects a harness error, rerun the affected
  publication (§8.3) — do not patch numbers.
- Corrections after publication are versioned errata in
  `bench/results/<run-id>/ERRATA.md`, never silent edits to tables. If a
  headline claim turns out wrong, retract it in README/docs in the same
  change that adds the erratum.

### 11.4 Third-party re-run instructions (must ship as `bench/competitors/README.md`)

Exact commands from a clean clone: fetch corpora (hash check), build each
adapter Docker image, run the runner for one cell, then the full plan file.
State expected wall-clock and hardware class. A result that only reproduces
on the author's laptop is not a result.

---

## 12. Execution phases, exit criteria, risks

Effort order is deliberate: correctness first (it decides what may be timed),
then the two maintained JVM entries, then the fragile entries, then one
orchestrated publication run of *everything* (never pmmlruntime weeks apart
from competitors).

### Phase 0 — Freeze pins (≈1 day)
Re-verify §2 facts (URL + observed value + date into PINS.md); choose exact
toolchain versions (JDK patch, Go, Rust, GCC/CMake, Python), JVM flags (F4/F8),
heap size, cpuset plan, corpus master seed; write `requirements.lock`.
**Exit:** PINS.md committed; no timing has happened; §3 rules declared frozen.

### Phase 1 — Corpus + correctness gate (≈3–5 days)
`generate_corpus.py` + manifest (§4); oracle sanity vs native frameworks
(§5.1); JPMML correctness adapter → expected outputs; minimal adapters for
the other five in correctness mode only; produce draft coverage matrix;
decide §4.5 dialect variants **now** if needed (before timing).
**Exit:** §5.5 satisfied; corpus + expected outputs committed; matrix draft
committed. *No performance numbers may be looked at in this phase beyond
"it runs".*

### Phase 2 — Pilot calibration (≈2–3 days)
Full adapters (cold/single/batch/prepare) for pmmlruntime + JPMML + pmml4s;
goscore + cPMML builds attempted; Augustus Python-2 container attempted
(timebox: 1 day of the phase). Calibrate iteration counts (§9.2), verify
thread mechanisms empirically (rayon thread count logged; JMH forks fresh;
`ScoreConcurrently` scaling; cPMML `THREADS` builds; pmml4s concurrent
`predict` correctness spot-check). Freeze counts into PINS.md.
**Exit:** pilot raw data archived locally; every adapter can complete one
full cell; Augustus/cPMML/goscore status is `runnable` or a §12.3 NOT-RUN log.

### Phase 3 — Harness hardening (≈2 days)
Blackhole/result-consumption audit per adapter (F11); prepare-mode timing;
runner rotation/pinning/fingerprint; schema validation of outputs;
negative test: run one cell twice back-to-back, medians must agree within
10% or the cell is investigated before proceeding.
**Exit:** `bench_runner.py --verify` green; two-run agreement recorded.

### Phase 4 — JVM pair completion (≈2 days)
JMH harnesses finalised (forks, warmup, SampleTime for percentiles);
pmml4s `predict` shape choice (Map vs Series) frozen and documented.
**Exit:** JVM cells runnable end-to-end via the runner (pilot-scale).

### Phase 5 — Go pair + Augustus (≈3 days, Augustus timeboxed)
goscore adapter (module scaffolding per F2, PATCHLOG); Augustus adapter in
its pinned Python 2 container. **Exit:** each either runnable end-to-end or
NOT-RUN with the full attempt log (§12.3).

### Phase 6 — cPMML (≈1–2 days)
Library build (threads=1 and threads=N variants) + google-benchmark adapter;
record compiler/CMake/OpenMP versions. **Exit:** end-to-end cell or NOT-RUN log.

### Phase 7 — Freeze & rehearsal (≈1 day)
Re-run correctness gate on final harness builds (hashes must match Phase 1);
dry-run the publication checklist (Appendix C) at pilot scale on the
publication machine; freeze run-plan file.
**Exit:** signed-off run plan; machine/governor/pinning verified (§8).

### Phase 8 — Publication run (attended, hours)
Execute the frozen run plan in one session (§8.3, Appendix C checklist):
rotation order, cooldowns, fingerprint before/after. **Exit:**
`bench/results/<run-id>/` complete or whole-run invalidated per §9.4.

### Phase 9 — Aggregation & independent check (≈1 day)
`aggregate.py` → tables/graphs (§10); a second person re-derives headline
numbers from raw alone and spot-checks ≥3 cells by hand (Appendix C).
**Exit:** reviewer sign-off recorded in the results dir.

### Phase 10 — Publish (≈1 day)
Rewrite `bench/BENCHMARK.md` (§10), update README + `performance.md` claims
to §11 standard, retire §1 numbers, send competitor courtesy links (§11.3),
tag `bench-v<date>-<version>` with results tarball + frozen PINS.md.
**Exit:** every public claim traces to `cells.csv`.

### 12.1 Risk register

| Risk | Likelihood | Mitigation (predeclared) |
|---|---|---|
| Augustus cannot run (Python 2.7 images/wheels gone) | High | §12.3 NOT-RUN path; never a hand port (§13 Q1) |
| goscore does not build on modern Go (pre-modules, old deps) | Medium | go.mod scaffolding (F2); GOPATH-mode fallback in its container; PATCHLOG |
| cPMML build rot (old CMake/C++11/OpenMP on modern GCC) | Medium | pinned older GCC in its build container; flags unchanged; NOT-RUN if scoring code would need edits |
| pmml4s broken on JDK 21 | Low–Med | F4 fallback: Temurin 17 for **both** JVM entries, decided in pilot |
| Version drift mid-execution (JPMML 1.7.10 drops) | Medium | pins frozen at Phase 0; finishing on the pinned version is correct — note "latest at freeze" in print |
| Intersection corpus ≈ empty (PMML dialect split §4.5) | Medium–High | pairwise intersections + predeclared dialect variants; honest headline scope |
| Oracle/converter silent corruption (sklearn2pmml NEWS warnings) | Medium | §5.1 native-framework sanity check before corpus admission |
| JVM warmup variance / GC noise swamps CIs | Medium | JMH forks, fixed heap, pinning; UNSTABLE rule §9.4 |
| Thermal/load drift on publication machine | Medium | rotation F12, governor, cooldowns, whole-run invalidation §9.4 |
| pmmlruntime itself fails gate on headline families | Unknown | publish it; headline scope shrinks to where it passes — that is the gate working |

### 12.2 What "done" looks like

Coverage matrix + per-cell CIs for every runnable entry; headline confined to
§10.5 form; raw archive + re-run instructions public; old claims retired.

### 12.3 Contingency: a competitor cannot build/run

Attempt in good faith inside its phase timebox using only F2-legal
scaffolding. If it still cannot run: publish its §5.3 status as
`unsupported (not run)` — precisely: `not-run`; attach the attempt log
(commands, errors, versions tried) under `results/<run-id>/logs/<lib>-attempt/`;
exclude it from ratio headlines; keep the matrix cell visible. Never
substitute a fork/patched build silently (a labelled appendix entry for a
patched build is allowed only if the maintainer explicitly wants it, with the
diff in PATCHLOG and the word "patched" in every table row). Sunk attempts
are reported with the same prominence as results — a competitor that cannot
run on a modern toolchain in 2026 is itself a finding, stated neutrally.

---

## 13. Open research questions for the executor (resolve in pilot, then freeze)

1. **Augustus runtime:** which pinned Python 2.7 image still exists (digest),
   and which NumPy/lxml versions install cleanly for it on linux/amd64?
   Stable 0.5.3.0 (entry) vs trunk 0.6.b3 (appendix only) — confirm 0.5.3.0
   `loadXml`/`calc` behaviour against a PMML 4.1 tree model first.
2. **goscore module mode:** does adding a local `go.mod` (module
   `github.com/asafschers/goscore`, require `mattn/go-shellwords` at a pinned
   version) build cleanly on the pinned modern Go, or is a GOPATH-mode
   container needed? Does `testing.B` + manual percentile loop link without
   pulling ginkgo/gomega?
3. **goscore dialect:** do sklearn2pmml XGBoost/RF outputs match the exact
   element paths its structs expect
   (`MiningModel>Segmentation>Segment>[MiningModel>]TreeModel`, PMML 4.2/4.3
   constant handling)? Which families does the gate pass before §4.5 dialects?
4. **cPMML on modern toolchain:** does pinned commit `2cd19f9` build with the
   container's GCC/CMake/OpenMP with only scaffolding changes? Does
   google-benchmark (pinned tag) coexist with its `-flto` flags?
5. **pmml4s on Temurin 21** (Scala 2.13.14 artifact): concurrent `predict`
   thread-safety in practice; Map vs Series input choice and its cost split
   (prepare vs score).
6. **JPMML JMH SampleTime overhead** for p50/p95/p99 at ~µs scale: is a
   manual per-row loop with JMH for throughput the better split? Freeze the
   split in PINS.md either way — do not mix estimators across JVM entries.
7. **pmmlruntime rayon control on this base:** confirm `RAYON_NUM_THREADS`
   set pre-process actually caps `current_num_threads()` (global pool may
   already be initialised by a dependency before harness code runs — set it
   in the runner env, verify by logging). If finer control is impossible
   without code changes, record that and rely on taskset + the <256-row
   serial path, stated in print.
8. **Converter matrix:** exact `sklearn2pmml`/`xgboost`/`lightgbm` latest-
   stable versions at freeze that mutually convert without the NEWS-warned
   silent-ensemble bugs; verify each family against native predictions (§5.1).
9. **Scorecard fixture:** is there a maintained JPMML-corpus scorecard PMML
   with inputs/outputs usable as the `scorecard` family, or does the family
   launch as `no-fixture` (§4.1)?
10. **100k-row cell economics:** Augustus columnar `calc` memory/time and
    cPMML string-map preparation at 100k×200-wide — pilot timings decide
    whether batch-100k reps stay at R=7 (§9.2) or the cell is labelled
    reduced-rep (predeclared in PINS.md, never silently).
11. **JVM flags:** `-XX:ActiveProcessorCount=1` under a 1-core taskset —
    measure pilot impact on G1 ergonomics and freeze one choice for both
    JVM entries (§8.2).
12. **pmmlruntime `RecordBatch` secondary:** does the columnar path accept
    the categorical-heavy shape via dictionary encoding without a conversion
    that dwarfs scoring? (Affects only the labelled native-batch secondary.)

---

## Appendix A — Per-library adapter specifications (condensed)

| | pmmlruntime | JPMML-Evaluator | pmml4s | cPMML | goscore | Augustus |
|---|---|---|---|---|---|---|
| Fetch | workspace path dep | Maven `pmml-evaluator-metro:1.7.9` | Maven/sbt `pmml4s_2.13:1.5.8` | git clone @`2cd19f9…` into `src/` | git clone @`6e6e174…` into `src/` (+ local go.mod scaffold) | git clone @`404f091…`, use `tags/augustus-0.5.3.0/` |
| Load (timed) | `Session::from_bytes` | `LoadingModelEvaluatorBuilder.load().build()` | `Model.fromBytes` | `cpmml::Model(path)` | `xml.Unmarshal` / `Load*` | `modelLoader.loadXml` |
| Score (headline) | `run(&dyn Batch)` | `evaluate(prepared)` + `decodeAll` | `predict(Map/Series)` (pilot choice) | `score()` + `distribution()` | `Score`/`LabelScores` per type | `calc(columnar)` |
| Framework | Criterion + manual | JMH | JMH | google-benchmark + manual | `testing.B` + manual | manual loops |
| Threads=1 | `RAYON_NUM_THREADS=1` | main-thread loop | main-thread loop | `-DTHREADS=1` build | `GOMAXPROCS=1` + `Score` | single process, BLAS=1 |
| Threads=N | `RAYON_NUM_THREADS=N` | N-thread pool on shared evaluator | N-thread pool on shared model | `-DTHREADS=N` build | `GOMAXPROCS=N` + `ScoreConcurrently` | n/a |

## Appendix B — Schemas (normative examples)

**Schema sidecar** (`<model>.schema.json`):
```json
{"model_id":"xgb-clf","pmml":"xgb-clf.pmml","pmml_sha256":"…",
 "fields":[{"name":"f1","role":"active","dataType":"double","opType":"continuous"},
           {"name":"Sex","role":"active","dataType":"string","opType":"categorical"}],
 "outputs":[{"name":"predicted","kind":"predicted_label"},{"name":"prob_1","kind":"probability","category":"1"}],
 "correctness_rows":1000}
```

**Expected / correctness JSONL** (one object per row):
```json
{"row":0,"outputs":{"predicted":{"kind":"predicted_label","value":"1"},
                    "prob_1":{"kind":"probability","value":0.7312}}}
```

**Raw result record** (one per external rep; `samples_ns` = internal samples
per §9.2 caps — full arrays for cold/single, per-call times for batch):
```json
{"run_id":"2026-…","cell":"xgb-clf/single/1/1","library":"jpmml","library_version":"1.7.9",
 "adapter_commit":"…","model_id":"xgb-clf","workload":"single","batch_size":1,"threads":1,
 "rep":3,"framework":"jmh-<pinned>","samples_ns":[8123,7901,…],
 "env_ref":"../../env.json","status":"ok"}
```

**env.json** (fingerprint): hostname-class, CPU model/flags, topology,
kernel/OS, governor+turbo, cpusets per tier, toolchain versions
(`java -version`, `go version`, `rustc --version`, `g++ --version`,
`cmake --version`, python versions), library versions + Maven/git pins,
container digests, corpus manifest hash, thread env vars, git SHA of this
repo, load averages bracketing the run.

## Appendix C — Checklists

**Freeze (Phase 0):** ☐ §2 re-verified with URLs/dates in PINS.md ☐ JDK/flags/
heap frozen ☐ thread env table copied into runner config ☐ `requirements.lock`
built ☐ master seed recorded.

**Publication run (Phase 8):** ☐ hashes verified ☐ governor=performance ☐
no other load (record `uptime`) ☐ cpusets set ☐ fingerprint captured ☐
rotation order generated ☐ cooldowns configured ☐ abort criteria understood
(§9.4) ☐ logs streaming to results dir.

**Reviewer (Phase 9):** ☐ re-run `aggregate.py` from raw only ☐ every printed
number traces to `cells.csv` ☐ coverage matrix matches gate logs ☐ headline
sentences match §10.5 mechanically ☐ losses/ties present ☐ old claims removed
from README/`performance.md` ☐ competitor courtesy links sent (§11.3).

## Appendix D — Sources accessed 2026-12-15 (primary)

- JPMML-Evaluator: https://github.com/jpmml/jpmml-evaluator (README: API,
  metro artifact, Java 11+, PMML 3.0–4.4, thread-safety); GitHub releases
  API (1.7.9 2026-11-30, 1.7.8, 1.7.7); Maven Central metadata for
  `pmml-evaluator`/`pmml-evaluator-metro` (release 1.7.9); `.github/workflows/maven.yml`
  (Temurin 11/17/21); `LICENSE.txt` AGPL-3.0; shallow clone @`a6c8795`
  (pom parent, `1.8-SNAPSHOT` warning).
- pmml4s: https://github.com/autodeployai/pmml4s (README model/transform
  support lists, API examples, thread-safety note); GitHub releases API
  (v1.5.8 2025-08-22); Maven Central `pmml4s_2.13`/`pmml4s_3` metadata;
  `build.sbt` (Scala 2.13.14 default, crosses), `project/build.properties`
  (sbt 1.11.2), release workflow (Temurin 17); `Model.scala` signatures;
  `LICENSE` Apache-2.0; shallow clone @`ca3d5a0`.
- cPMML: https://github.com/AmadeusITGroup/cPMML (README supported models,
  C++11/CMake prerequisites, API example); `include/cPMML.h` (Model/score/
  predict/validate, Prediction accessors, UB warning); `CMakeLists.txt`
  (version 0.1, `-Ofast -flto`, `THREADS` default 4); `src/core/modelbuilder.h`
  (Mining/Regression/Tree dispatch), `multiplemodelmethod.h` (OpenMP,
  ensemble methods); `LICENSE.md` MIT; shallow clone @`2cd19f9` (2021-01-29).
  Fork check: https://github.com/greyorange-labs/cPMML — fork of upstream,
  diff limited to `install.sh`.
- goscore: https://github.com/asafschers/goscore (README supported models,
  usage); https://pkg.go.dev/github.com/asafschers/goscore (pseudo-version,
  MIT, 2019-08-23); source inspection (`RandomForest/GradientBoostedModel/
  NeuralNetwork/LogisticRegression` Score signatures, `fetchConst` 4.2/4.3,
  `Node.TraverseTree` attrs, `go-shellwords` use); `LICENSE.txt` MIT;
  shallow clone @`6e6e174`.
- Augustus: https://github.com/modelop/augustus and
  https://github.com/opendatagroup/augustus (identical HEAD `404f091`,
  README version guidance 0.5.3.0 stable / trunk 0.6); DMG products page
  https://dmg.org/pmml/products.html (PMML 4.1, per-version model lists);
  trunk `augustus/strict.py`, `core/PmmlCalculable.py` (`calc`/`calculate`),
  `core/ModelLoader.py` (pmml-4-1.xsd default), `version.py` (0.6.b3; 0.5.3.0
  tag refuses Python 3), `LICENSE-2.0.txt` Apache-2.0; KDD-2013 Augustus 0.6
  paper (columnar calc, Python implementation). Non-canonical copy:
  https://github.com/codersofthedark/augustus (diff = 0.5.3.0 tag tree).
- Converters: https://github.com/jpmml/sklearn2pmml (+ NEWS compat warnings),
  https://github.com/jpmml/jpmml-xgboost, https://github.com/jpmml/jpmml-lightgbm,
  https://github.com/jpmml/jpmml-sklearn.
- This repo @`90b4c9d`: `bench/BENCHMARK.md`, `bench/results/*`,
  `crates/pmmlruntime/examples/bench_real.rs`, `README.md`,
  `docs/src/evaluation/performance.md` + `correctness.md`,
  `docs/plans/ort-api-and-deployment-plan.md` (§1.3, §9.2),
  `crates/pmmlruntime/src/session/{session.rs,options.rs,batch.rs,providers/cpu.rs}`,
  `Cargo.toml` (version 0.1.1, rust-version 1.85).
