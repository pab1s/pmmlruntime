# Plan: Full Deployment + ONNX Runtime–Style API

**Question:** What is left to be fully deployed, with an API like ONNX Runtime's?
**Short answer:** The Rust core and a multi-registry release pipeline exist, but
they are not merged or published yet, and the bindings are ORT-*shaped skeletons*
(Iris-only Java/JS, stub C++ `Run`, no Arrow at the C boundary, options silently
ignored). Remaining work falls into five buckets: **land & publish what is built**,
**freeze a real API contract in the Rust core**, **finish C/C++**, **finish
Python/Java/JS to parity**, and **harden correctness + ship a real CLI/container**.
Estimated shape: one quick 0.1.1 pipeline-proof release, then API-parity work
released as 0.2.0.

> Status verified 2026-12-15 against `development` (checked out),
> `origin/feat/bindings` (PR #19), and the GitHub API. Line-level evidence is
> cited per item so each task can be checked off mechanically.

---

## 1. Verified starting point

There are two different codebases in play. Confusing them is the main risk.

### 1.1 `development` (current HEAD) — Rust core only

| Area | State |
|---|---|
| Engine | PMML 4.4 scoring via `PmmlEnv` + `Session::from_bytes/from_file` + `Session::run(&dyn Batch)` (`crates/pmmlruntime/src/session/session.rs:193,441`) |
| C FFI | **Placeholder.** `PmmlCreateSession` returns an empty opaque struct; it never reads the file, and there is no scoring entry point (`crates/pmmlruntime/src/ffi/mod.rs:244-260`) |
| Python | `hello()` stub only, feature-gated (`crates/pmmlruntime/src/python/mod.rs:46-80`) |
| CD | Tag → crates.io + empty GitHub Release only (`.github/workflows/cd.yml`) |
| CLI / Docker | None. `score_file` is an *example*, not a binary; the old CLI was removed (`deb1404`) |
| Version | `0.1.0`, already tagged `v0.1.0`; MSRV 1.78 |

### 1.2 `origin/feat/bindings` (PR #19, OPEN, MERGEABLE, all checks green) — 31 commits ahead

Adds, on top of the same core: versioned C `PmmlApi` table (`PmmlGetApi(1)`,
`include/pmml_runtime.h`), C++ RAII header, Python `InferenceSession`
(`python/_native`), Java JNI + Maven project, Node NAPI + Web WASM, a
`Dockerfile` (distroless, wraps the `score_file` example), a full `cd.yml`
(crates.io / PyPI / npm ×2 / Maven Central / GHCR / GitHub Release, dry-run on
manual dispatch, per `docs/src/deployment/release.md` on that branch), version
`0.1.1`, MSRV **1.85**, and a rewritten mdBook. PR #19's own verification:
CI green (fmt/clippy/test/miri/fuzz/docs/bindings) and a green CD dry run.

**Nothing from §1.2 is on `development`/`main` or published.** PyPI/npm/Maven
publishing is additionally gated on repo vars (`PUBLISH_PYPI`, `PUBLISH_NPM`,
`PUBLISH_MAVEN`) that are not set yet.

### 1.3 Known defects found during this audit (fix before tagging)

1. **Header version lies:** `PMML_VERSION_STRING "0.1.0"` in
   `include/pmml_runtime.h` vs `VERSION_NUMBER` = `0.1.1`.
   `scripts/check-versions.py` checks 9 manifests but not the header macro —
   the gate passes while the shipped header is wrong. (Runtime
   `GetVersionString` is correct: it uses `CARGO_PKG_VERSION`.)
2. **MSRV promise broken:** workspace `rust-version = "1.85"` on the branch,
   README badge/text still say `1.78+`, and CI has no MSRV job (stable only).
3. **Empty TypeScript types:** `javascript/node/index.d.ts` is 0 bytes while
   `package.json` declares `"types": "index.d.ts"`.
4. **`all_fixtures` test counts run failures as success**
   (`crates/pmmlruntime/tests/all_fixtures.rs`: `RUN FAIL … ok += 1`), so the
   "52/52 fixtures" claim only proves load-and-don't-panic on empty input,
   not scored-value parity with JPMML.

---

## 2. Target contract: what "API like ONNX Runtime" means here

ORT parity cannot mean tensors/shapes/GPU EPs — PMML input is a named scalar
field per row (`Value::{Continuous, Discrete(SymbolId), Missing}`). Parity
means the *same programming model* ORT users know:

| ORT concept | PMML analogue | Rust today | Gap |
|---|---|---|---|
| `Ort::Env` / `CreateEnv` | `PmmlEnv` | name only; C `log_level` dropped (`ffi/mod.rs` `api_CreateEnv`: `let _ = level`) | logger/threadpool config (§3.2) |
| `SessionOptions` (graph level, threads, config entries, providers) | `SessionOptions` | Rust: `graph_optimization_level` only, and it is **never read** in `from_ir`; C struct stores threads/configs/providers but `to_rust()` drops all but graph level | §3.2 — this is the single biggest silent-no-op |
| `InferenceSession(path, providers)` / `CreateSession[FromArray]` | `Session::from_file/from_bytes` | ✅ all bindings | — |
| `GetInputs/GetOutputs/GetModelMetadata` (`NodeInfo`) | *missing in Rust* | bindings reach into `session.ir.field_names` (pub fields); C/Python therefore list **all fields incl. derived**, not active inputs; Java throws `UnsupportedOperationException`; JS: nothing | §3.1 |
| `Session::Run(output_names, inputs, RunOptions)` | `Session::run(&dyn Batch)` | returns **all** outputs; no filter, no per-run options in Rust (Python filters post-hoc, ignores `run_options`) | §3.3 |
| `IoBinding` | — | C-only, single-row copy-out (`rows[0]`); Python raises `NotImplementedError` | §3.4 |
| `OrtValue` / `Tensor` | `Value` / `PmmlValue` | C `Discrete` carries raw `SymbolId` u32; header comment promises `GetSymbolString` **which does not exist in the table** — C callers cannot resolve a category to a string | §3.5 |
| Arrow C Data Interface zero-copy | `RecordBatch` (Rust ✅) | C `RunArrow`/`BindInputArrow` return `PMML_ERR_UNSUPPORTED_MARKUP`; Python rejects `pyarrow.Table` | §4.2 |
| Providers (`AppendExecutionProvider_CPU`, `get_available_providers`) | CPU provider | any provider name silently stored & ignored (C `api_AppendExecutionProvider`, Python `providers=…`) | §3.2: validate or error |
| Versioned C table `OrtGetApiBase()->GetApi(v)` | `PmmlGetApi(1)` | ✅ table + `PmmlStatus` pattern; no `GetApiBase`, no v2 slot discipline yet | §4.1, §4.3 |
| C++ RAII (`Ort::Session::Run`) | `pmml::Session` | **`Run()` is a TODO stub returning `{}`** (`include/pmml_runtime.hpp:85`) | §4.4 |
| Logging callback / telemetry | — | levels stored, never acted on anywhere | §3.2 (minimal) |
| Custom ops, training, quantization, GPU EPs, `OrtValue` tensors | — | **Out of scope, declare it.** Scalar tabular domain; revisiting this list is a 1.x decision | §2.1 |

### 2.1 Explicit non-goals (write into `docs/src/api.md` when merging PR #19)

Tensor `OrtValue`, CUDA/DNNL/WASM EPs beyond a name, custom-op registration,
training APIs, quantization tools, `onnxruntime_perf_test` clone (the
`bench_real` example covers benchmarking). ORT *shape*, PMML *semantics*.

---

## 3. Phase 1 — Freeze the contract in the Rust core (do this first)

Every binding gap above traces back to a missing core API. Bindings must stop
tamper-reaching into `Ir` internals (`session.ir.field_names`,
`ir.symbol_names`) after this phase.

### 3.1 Public metadata API
- `Session::inputs() -> &[NodeInfo]`, `outputs() -> &[NodeInfo]`,
  `model_metadata() -> ModelMetadata { model_type, pmml_version, producer }`
  where `NodeInfo { name, data_type, op_type }` mirrors ORT's `NodeInfo` and
  PMML `DataDictionary`/`MiningSchema` active-field selection (ordered,
  active only — fixes the C/Python "all field_names" bug at the source).
- `Session::symbol_name(SymbolId) -> Option<&str>` (dense vec already cached
  in `Session` as `symbol_names_vec`).
- Exit: unit tests on a MiningModel + a derived-field model proving inputs ⊊
  field_names; C/Python/Java/JS metadata re-pointed at it (Phase 4–6).

### 3.2 Real `SessionOptions`
- Add `intra_op_num_threads`, `inter_op_num_threads` (→ per-session rayon
  `ThreadPool` owned by `CpuProvider`, replacing the global-pool +
  hard-coded 256-row threshold behaviour), `providers: Vec<ProviderInfo>`,
  `config_entries: HashMap<String,String>` with validation of known keys.
- `AppendExecutionProvider("CPU")` accepted; **unknown provider → `Err`**
  (ORT fails loudly; silent CPU fallback hides typos). Same rule in Python
  `providers=[...]` and JS `executionProviders`.
- Graph level: either wire `EnableExtended` to the existing `simd` feature
  path (`engine/simd.rs`, currently off in every binding build) or document
  as reserved no-op in rustdoc — but stop storing options nobody reads.
  Log level: wire to a `tracing` subscriber hook (feature-gated), events on
  load/run errors only, never per-row.
- Note: adding fields to `SessionOptions` (all `pub`) is breaking for
  downstream struct literals — acceptable pre-1.0; ship in 0.2.0, and add
  `cargo-semver-checks` to CI from then on.

### 3.3 `RunOptions` + output filtering in Rust
- `RunOptions { tag: Option<String>, log_level }` (the C handle already
  exists in FFI; promote it to core).
- `Session::run_with(&self, batch, output_names: Option<&[&str]>, opts: &RunOptions)`;
  `run(batch)` becomes the all-outputs wrapper. Python's post-hoc filter and
  Java/JS single-output hacks then collapse into the core call.

### 3.4 Rust `IoBinding`
- `Session::io_binding() -> IoBinding` with `bind_input(name, Value)`,
  `bind_inputs(rows)`, `bind_output(name)`, `run_with_iobinding(&opts)`,
  `get_outputs() -> Vec<HashMap<String, Value>>` (multi-row).
- Promote the logic now duplicated in C `IoBindingHandle`; C and Python
  become thin adapters over it.

### 3.5 Value ergonomics
- `Value::as_str(&Session)`, typed constructors, and (C side) the missing
  `SessionGetSymbolString` slot — appended to the table per §4.1 rules.

**Phase 1 exit:** rustdoc `-D warnings` clean, new APIs unit-tested,
`cargo-semver-checks` job added, no binding reads `session.ir.*` directly.

---

## 4. Phase 2 — C / C++ completion (the ABI everything else should share)

Rules first: **never edit `PmmlApi` v1 in the middle.** New functions are
appended; `PmmlGetApi(2)` returns the extended table, `PmmlGetApi(1)` keeps
working — exactly ORT's discipline. Regenerate `pmml_runtime.h` with
cbindgen in CI and fail on diff (also add `PMML_VERSION_STRING` to
`scripts/check-versions.py`, §1.3.1).

### 4.1 Table growth + `PmmlGetApiBase`
- Append slots: `RunBatchEx` (below), `SessionGetSymbolString`,
  `CreateSessionWithOptions`-family only if needed.
- Add `PmmlApiBase { GetApi(version), GetVersionString }` + `PmmlGetApiBase()`
  mirroring `OrtGetApiBase()`; keep `PmmlGetApi` as a shim.

### 4.2 Multi-output batch + Arrow
- `RunBatchEx(sess, opts, in_names, flat, rows, cols, out_names, n_out,
  out_flat /* rows×n_out */, &mut out_count)` — replaces today's
  predictedValue-only `RunBatch` contract without breaking it.
- Implement `RunArrow`/`BindInputArrow` for real via arrow-rs C Data
  Interface (`arrow` crate `ffi` feature): import `ArrowArray/Schema` →
  `RecordBatch`, run columnar, export each output field as an array
  (discrete exported dictionary-encoded or as Utf8 — pick one, document,
  test against a pyarrow-produced struct). This single item unblocks
  Python `pyarrow.Table` (§5.1) and Java arrow-vector (§6).
- Fix `CopyBindingOutputsToCpu` multi-row (currently `rows[0]` only) and
  `BindInput` for batch rows via Phase-1.4 `IoBinding`.

### 4.3 Options honesty
- `SessionOptionsHandle::to_rust()` must carry threads/providers/configs
  into the new core options (§3.2) instead of dropping them; unknown
  provider name → `PMML_ERR_INVALID_ARGUMENT`.

### 4.4 C++ header becomes real
- Implement `pmml::Session::Run` (today: stub returning `{}`), add move-only
  RAII `SessionOptions`, `RunOptions`, `IoBinding`, `Value` (with
  `as_string(session)`), `ThrowOnError == check()`.
- CI: compile & run a C example **and** a C++ example against the
  release-built lib (not just `cargo test` calling FFI from Rust).

**Phase 2 exit:** C + C++ smoke programs green in CI from built artifacts;
`ffi_binding` tests cover every table slot incl. new ones; header-diff gate green.

---

## 5. Phase 3 — Python parity (`python/_native`, closest binding today)

Already ORT-shaped: `InferenceSession(path, sess_options, providers,
provider_options)`, `run(output_names, input_feed, run_options)`,
`get_inputs/get_outputs/get_modelmeta`, abi3 wheels ✅.

1. **pyarrow:** accept `pyarrow.Table`/`RecordBatch` in `run()` (via
   `__arrow_c_array__` → C `RunArrow`), return `Table` when given a `Table`;
   keep `list[dict]` for dict/list inputs. (§4.2 dependency)
2. **`io_binding()` / `run_with_iobinding()`:** implement over §3.4
   (today both raise `NotImplementedError`).
3. **Stop silently ignoring:** `providers`/`provider_options`/`run_options`
   currently accepted-and-dropped — validate (unknown provider → `ValueError`
   listing `get_available_providers() == ["CPU"]`), wire `RunOptions` (§3.3).
4. **Surface:** `SessionOptions` setters (`set_intra_op_num_threads`,
   `add_config_entry`, providers), `RunOptions` pyclass,
   `pmmlruntime.get_available_providers()`, `__repr__` for session.
   Remove `hello()` from `__all__` (keep internal smoke if wanted).
5. **Errors:** map `PmmlErrorCode` to distinct Python exceptions or at least
   consistent `RuntimeError` messages carrying the code (today: everything
   is a bare `RuntimeError(str)`).
6. **Tests beyond Iris:** categorical fixture through `str` inputs, batch
   `list[dict]`, pyarrow round-trip, io_binding, `output_names` filter,
   unknown-provider rejection, metadata equals `Session::inputs()`.

**Exit:** pytest suite above green in CI (`bindings` job) on the abi3 wheel.

---

## 6. Phase 4 — Java parity (`java/`)

Today: `PmmlSession.run(Map)` hard-codes `Petal.Length`/`Petal.Width` doubles
and returns only `predictedValue` as `String`
(`java/src/main/java/com/pmmlruntime/PmmlSession.java:38-50`,
`java/native/src/lib.rs` `nRun(handle, double, double)`). It breaks on every
other model. `fromBytes`/`getInputNames`/`getOutputNames` throw
`UnsupportedOperationException`; `PmmlEnv.create()` returns placeholder `1L`.

1. **Generic JNI run:** `nRun(handle, String[] names, Object[] values) →
   Map<String,Object>` converting `Number/String/Boolean/null` via
   `Session::string_to_value` for discrete fields; outputs typed
   (`Double`/`String`/null) for **all** declared outputs (§3.3 filter via
   an overload `run(inputs, outputNames)`).
2. **`fromBytes(byte[])`** (core `from_bytes`), **metadata:**
   `getInputNames/getOutputNames/getNodeInfo()` from §3.1 (the `NodeInfo`
   record class already exists, unused).
3. **`PmmlSessionOptions` + `PmmlRunOptions` + `IoBinding`** Java classes
   over §3.2/§3.3/§3.4; **`PmmlEnv`** holds a real handle (no `1L`).
4. **`PmmlException`** carries a `PmmlErrorCode` enum, not `-1`.
5. Tests: score a non-Iris fixture (e.g. `GradientBoosterTest`, plus a
   categorical model), `fromBytes`, metadata, options rejection.

**Exit:** `mvn test` green with ≥2 different models; no field-name literals
in Java/JNI sources (grep gate).

---

## 7. Phase 5 — JavaScript parity (Node `javascript/node`, Web `javascript/web`)

Today: `HashMap<String,f64>` in, `HashMap<String,String>` out (numbers
stringified, integral floats truncated to int-strings), string/categorical
inputs impossible (Node type error, Web silently skipped), no metadata,
no bytes constructor on Node, **`index.d.ts` is empty**.

1. **Typed values:** accept `string|number|boolean|null` (string →
   `string_to_value`), return `number|string|null` without stringification.
   Batch overload: `run(row | row[])`, plus ORT-JS-style
   `run(feeds, outputNames?)`.
2. **ORT-JS surface:** `InferenceSession.create(pathOrBytes, options?) →
   Promise<InferenceSession>` (constructor kept), `inputNames`/`outputNames`
   getters and `getInputs()/getOutputs()` from §3.1, Node constructor from
   `Buffer/Uint8Array` as well as path, `executionProviders: ["cpu"|"wasm"]`
   validated (§3.2 rule).
3. **Real `index.d.ts`:** hand-write (or napi-rs generate + commit) the
   `InferenceSession`/`SessionOptions` declarations; add a `tsc` smoke in CI.
4. **Web execution test:** CD/CI currently only *builds* wasm; add a Node
   smoke run of the `web` pkg (`wasm-pack test --node` or a small loader
   script) asserting a categorical fixture result, typed.

**Exit:** `node test.js` + web smoke assert typed outputs on Iris **and** a
categorical fixture; `npm pack --dry-run` ships a non-empty `index.d.ts`.

---

## 8. Phase 6 — CLI, container, and (decide) serving

Deployment today = libraries + a Docker image wrapping an *example*.

1. **Real binary:** promote `examples/score_file.rs` to
   `[[bin]] name = "pmmlruntime"` (keep the example as a thin shim or drop
   it). Subcommands: `score <model> [input.csv] [-o out.csv] [--json]`,
   `info <model>` (§3.1 metadata), `validate <model>` (exit code =
   `PmmlErrorCode`). Hand-rolled args are fine; no clap dependency needed.
2. **Dockerfile:** build the binary (not `target/release/examples/…`),
   multi-arch buildx (amd64/arm64), distroless + non-root stays. Add a
   `docker run … score …` smoke step to CD `verify` (today: build-push only).
3. **Binary tarballs:** publish `pmmlruntime-<triple>.tar.gz` (+SHA256SUMS)
   in the GitHub Release matrix — the release job today ships only a
   host-linux `.so/.a`. (cargo-dist is the off-the-shelf option; a 5-row
   matrix like the existing npm/Maven ones also works.)
4. **Serving — decision gate:** ORT itself is library-first
   (`onnxruntime-server` is contrib/deprecated), so a server is *not*
   required for "deployed like ORT". If wanted, scope it as its own
   milestone: `pmmlruntime serve --model … --port …` with
   `POST /score {"inputs":[{...}]}` → `{"outputs":[{...}]}`,
   `GET /healthz`, `GET /metadata`, OpenAPI page, compose/K8s example.
   Decide explicitly; do not let it block 0.2.0.

**Exit:** `cargo install pmmlruntime` (or release tarball) →
`pmmlruntime score model.pmml in.csv` works; GHCR smoke green in CD.

---

## 9. Phase 7 — Correctness & release hardening (parallel track)

Selling "19/19 models" needs evidence stronger than load-and-empty-score:

1. **Differential fixtures vs JPMML-Evaluator:** expected outputs per
   fixture (JPMML test corpus inputs/outputs), assert with
   `Value::approx_eq`. Tighten `all_fixtures` (§1.3.4) to fail on run errors
   for supported models.
2. **Publish a support matrix** and fix-or-document the known stubs:
   `TimeSeriesModel` returns `Missing` (`engine/models/time_series.rs`),
   SVM classification threshold unmapped, `NeuralNetwork` classification
   output unmapped, regression normalizations `SimpleMax/ClogLog/Loglog/
   Cauchit` are identity stubs (`engine/models/regression.rs:194`),
   `BaselineModel` `chiSquareIndependence` stub, scorecard reason codes not
   exposed, association transactional tables unhandled, GaussianProcess
   variance not predicted, multi-target applies first target only
   (`engine/targets.rs`), 4 `ResultFeature`s → `Missing`,
   `weightedConfidence`/`aggregateNodes` → unsupported-markup.
   Each row: implemented / unsupported-markup / documented approximation.
3. **Release gates:** MSRV job (`cargo +1.85 check`, §1.3.2), `cargo audit`
   (or deny), SBOM attached to the GitHub Release, make the fuzz smoke
   *fail* on crash artifacts (today `|| echo …` swallows it), weekly
   install-from-registry smoke workflow (post-release, §10.2).

---

## 10. Phase 0 + Phase 8 — Land it, then release it (bookends)

### 10.1 Phase 0: land & publish the pipeline proof (do first, days not weeks)
1. Fix §1.3.1–1.3.2 (header macro + version gate + README/MSRV) on
   `feat/bindings`.
2. Merge PR #19 → `development` → `main`; re-run CD dry run on `main`.
3. Registry setup per `docs/src/deployment/release.md`: PyPI trusted
   publishing (workflow `cd.yml`, environment `pypi`), npm automation token,
   Maven Central namespace `com.pmmlruntime` + GPG signing keys, confirm
   `CARGO_REGISTRY_TOKEN`. Flip `PUBLISH_*` vars **one registry at a time**.
4. Tag `v0.1.1`, publish, then **clean-room smoke every artifact**:
   fresh `cargo` crate, `pip install` in a venv, `npm i` (node + web),
   `mvn dependency:get` + run from `/tmp`, `docker pull` GHCR, compile the
   C example from the GitHub Release tarball (§4.4 brings the C++ one).
5. Add `CHANGELOG.md` (Keep-a-Changelog) starting with 0.1.0/0.1.1.

**Exit:** all five registries serve 0.1.1 and the smoke script passes
against the *published* artifacts, not local builds.

### 10.2 Phase 8: 0.2.0 API-parity release
1. After Phases 1–6: bump to `0.2.0` everywhere (`check-versions.py` +
   header), `PmmlApi` v2 appended slots only (§4.1).
2. Docs: rewrite the "until v2" warnings out of `docs/src/api.md` /
   `deployment/bindings.md`; per-binding quickstarts must show a
   categorical + a batch example (one worked example each, matching tests);
   migration page: JPMML-Evaluator → pmmlruntime, and ORT-Python →
   pmmlruntime-Python shape differences (no tensors, `list[dict]` semantics).
3. Tag `v0.2.0`; post-release registry-install smoke (§9.3) is the final gate.

---

## 11. Sequencing & dependencies

```mermaid
flowchart LR
    P0["Phase 0: land PR #19<br/>+ publish 0.1.1"] --> P1["Phase 1: core contract<br/>metadata · options · RunOptions · IoBinding"]
    P1 --> P2["Phase 2: C/C++<br/>RunBatchEx · Arrow · RAII"]
    P2 --> P3["Phase 3: Python"]
    P1 --> P4["Phase 4: Java"]
    P1 --> P5["Phase 5: JS Node/Web"]
    P1 --> P6["Phase 6: CLI + Docker"]
    P3 --> P8["Phase 8: 0.2.0"]
    P4 --> P8
    P5 --> P8
    P6 --> P8
    P7["Phase 7: correctness<br/>(parallel, gates 0.2.0 claims)"] --> P8
```

Phases 3–6 are independent once Phase 1 lands (one PR per binding/language,
each off `development`), and Phase 7 runs alongside. Phase 2's Arrow item
gates only Python-pyarrow (§5.1) and Java-arrow (§6 note), not the rest.

## 12. Definition of done

- [ ] PR #19 merged; `v0.1.1` live on crates.io, PyPI, npm (node+web),
      Maven Central, GHCR, GitHub Release — each smoke-installed clean-room.
- [ ] Rust core exposes metadata/`RunOptions`/`IoBinding`/real options;
      no binding touches `Ir` internals; no option is silently ignored
      anywhere (grep-able).
- [ ] `PmmlApi` v2 (append-only) with multi-output batch, Arrow, symbol
      strings, `GetApiBase`; C **and** C++ examples compile/run in CI.
- [ ] Python: pyarrow + io_binding + validated providers. Java: generic
      typed run, `fromBytes`, metadata, options — no Iris literals.
      JS: typed values, `create()` + metadata, real `index.d.ts`, web smoke.
- [ ] `pmmlruntime` binary + multi-arch GHCR image score CSV in CD smoke.
- [ ] Support matrix published; differential fixtures assert scored values.
- [ ] `v0.2.0` tagged with all manifests (incl. header macro) agreeing;
      weekly install-from-registry workflow green.

Serving (§8.4) is the only item that is a product decision rather than
engineering remaining-work; everything above it is required to honestly
claim "deployed, with an ONNX Runtime–style API".
