# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Work in progress on this branch; not yet tagged or published.

### Added

- Bindings pipeline from PR #19 (unmerged): C, Python, Java, and JavaScript
  bindings scaffolding plus the multi-registry CD (crates.io, PyPI, npm,
  Maven Central, GHCR, GitHub Release).
- Core API work in progress toward an ONNX Runtime–style surface (session
  metadata, real session/run options, output filtering, and an `IoBinding`),
  being built against the frozen Phase 1 contract.
- `docs/SUPPORTED.md`: PMML 4.4 support matrix (scored / partial-stub /
  unsupported-markup per model type, with source citations).
- CI: MSRV job pinning Rust 1.85 (`cargo check -p pmmlruntime --locked`).

### Fixed

- `include/pmml_runtime.h`: `PMML_VERSION_STRING` corrected from `0.1.0` to
  match `VERSION_NUMBER`, and `scripts/check-versions.py` now checks the C
  header version (and that the `PMML_API_VERSION` macro exists) alongside the
  existing manifest checks.
- README: rustc badge and "Requires Rust" text updated from 1.78+ to 1.85+,
  matching the workspace `rust-version`.
- CI fuzz job: crash artifacts under `fuzz/artifacts/` now fail the job
  instead of being swallowed by the fuzz step's `|| echo` (the 60s
  `max_total_time` guard is unchanged).
- `all_fixtures` test: run failures now fail the test, except fixtures in an
  explicit `KNOWN_STUB` allowlist (see `docs/SUPPORTED.md`); previously run
  failures were counted as success.

## [0.1.1] - Unreleased

Next release, not yet tagged or published. `VERSION_NUMBER` and all manifests
are already bumped to `0.1.1` on this branch. The multi-registry publishing
pipeline (PR #19) is pending merge and per-registry setup before this version
is cut; see `docs/src/deployment/release.md`.

## [0.1.0]

First release, tagged `v0.1.0` and published on crates.io.

### Added

- Rust PMML 4.4 scoring runtime: `PmmlEnv`, `Session::from_bytes` /
  `Session::from_file`, and `Session::run` over row-major and columnar
  batches, with hardened XML parsing and the 19 PMML 4.4 model evaluators
  under `crates/pmmlruntime/src/engine/models/` (see `docs/SUPPORTED.md` for
  per-model status and known stubs).

[Unreleased]: https://github.com/pab1s/pmmlruntime/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/pab1s/pmmlruntime/releases/tag/v0.1.0
