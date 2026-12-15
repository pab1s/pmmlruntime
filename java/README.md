# java — Java binding

JNI shim over the `pmmlruntime` crate. The Java classes call a small native layer that holds
`PmmlEnv` and `PmmlSession` handles; scoring runs in the same Rust engine the crate exposes.

* Build the native library: `cargo build --manifest-path java/native/Cargo.toml`
* Run the tests: `mvn -f java/pom.xml test` (NativeLoader finds the cargo output, no extra flags)
* Package: `mvn package` (adds the JNI library from `src/main/resources/native/<os>-<arch>/`
  when the release workflow has placed it there)
* API:
  * `PmmlEnv.create()` — real native env handle; `PmmlEnv` is `Closeable` and releases it
    on `close()`. Sessions clone the Rust env, so closing an env does not invalidate them.
  * `PmmlSession.fromFile(env, path[, options])` and `fromBytes(env, bytes[, options])`
  * `session.run(Map<String,Object>)` — generic typed scoring for any model:
    `Number` → `Continuous`, `String` → `string_to_value` (categorical-aware),
    `Boolean` → `Continuous` 1/0, `null` → `Missing`; outputs are `Double`/`String`/`null`.
    Overloads add an output-name filter (`run(inputs, outputNames)`) and run options
    (`run(inputs, new PmmlRunOptions()...)`, alias class `RunOptions`; stored only for now).
  * `session.runWithIoBinding(binding)` with `IoBinding.bindInput(name, value)` /
    `bindOutput(name)` / `binding.getOutputs()` (Java-side state holder over the generic run)
  * `session.getInputNames()` / `getOutputNames()` / `getNodeInfos()` (name/dataType/opType)
  * `PmmlSessionOptions`: `graphLevel` (applied natively), `intraOpNumThreads`,
    `interOpNumThreads`, `providers` (only `"CPU"`; anything else is
    `PmmlException.ErrorCode.INVALID_ARGUMENT`), `configEntries` (threads/providers/config
    are stored natively pending the Phase-1 core options fields)
  * `PmmlException`: numeric `code` plus `errorCode` (`PmmlException.ErrorCode`,
    mirroring the C `PmmlErrorCode` values 0..8)
* Arrow input is not wired yet; `arrow-vector` is declared optional in `pom.xml` for the
  follow-up that binds through the Arrow C Data Interface.

See `docs/src/deployment/java.md` for the loading order, the input mapping, and the error
mapping.
