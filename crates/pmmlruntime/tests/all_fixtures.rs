use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Fixtures allowed to fail load/run without failing this test, keyed by file
/// name. Each reason must reference the matching partial-stub row in
/// `docs/SUPPORTED.md`.
///
/// Baseline on `feat/bindings` @90b4c9d: no fixture failed to load or run on
/// empty input, except `MissingValueStrategyTest.pmml`, which is load-rejected
/// as unsupported markup (`weightedConfidence`) and handled by the
/// unsupported-markup SKIP below — so this allowlist is currently empty.
/// Partial-stub models (e.g. `TimeSeriesModel`, which always predicts
/// `Missing`) still return `Ok` on an empty-input run, so they do not appear
/// here; see `docs/SUPPORTED.md` for their per-model status.
const KNOWN_STUB: &[(&str, &str)] = &[];

fn known_stub_reason(path: &Path) -> Option<&'static str> {
    let file_name = path.file_name()?.to_str()?;
    KNOWN_STUB
        .iter()
        .find(|(name, _)| *name == file_name)
        .map(|(_, reason)| *reason)
}

#[test]
fn all_fixtures_load() {
    let bench_dir = Path::new("bench/pmml");
    let bench_dir_alt = Path::new("../../bench/pmml");
    let dir = if bench_dir.exists() {
        bench_dir.to_path_buf()
    } else {
        bench_dir_alt.to_path_buf()
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|s| s == "pmml") {
            paths.push(path);
        }
    }
    paths.sort();

    let mut scored: usize = 0;
    let mut skipped_unsupported: usize = 0;
    let mut skipped_known_stub: usize = 0;
    let mut failed: Vec<String> = Vec::new();
    for path in &paths {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) => {
                failed.push(format!("{}: read failed: {e}", path.display()));
                continue;
            }
        };
        let env = PmmlEnv::new();
        match Session::from_bytes(&env, &bytes, SessionOptions::default()) {
            Ok(sess) => {
                // Try to run with empty input (should not panic or error)
                let out = sess.run(&HashMap::default() as &dyn pmmlruntime::session::batch::Batch);
                match out {
                    Ok(_) => {
                        println!("OK {}", path.display());
                        scored += 1;
                    }
                    Err(e) => {
                        if let Some(reason) = known_stub_reason(path) {
                            println!(
                                "SKIP (known stub) {}: run failed: {e}; {reason}",
                                path.display()
                            );
                            skipped_known_stub += 1;
                        } else {
                            println!("RUN FAIL {}: {e}", path.display());
                            failed.push(format!("{}: run failed: {e}", path.display()));
                        }
                    }
                }
            }
            Err(e) => {
                let msg = e.to_string();
                // PMML-unsupported markup (weightedConfidence/aggregateNodes/distributionBased etc.)
                // is expected to fail fast — treat as SKIP not FAIL (parity with UnsupportedMarkupInspector)
                if msg.contains("unsupported markup") {
                    println!("SKIP (unsupported) {}: {e}", path.display());
                    skipped_unsupported += 1;
                } else if let Some(reason) = known_stub_reason(path) {
                    println!(
                        "SKIP (known stub) {}: load failed: {e}; {reason}",
                        path.display()
                    );
                    skipped_known_stub += 1;
                } else {
                    println!("LOAD FAIL {}: {e}", path.display());
                    failed.push(format!("{}: load failed: {e}", path.display()));
                }
            }
        }
    }
    let total = paths.len();
    println!(
        "Total {total}, scored {scored}, skipped unsupported {skipped_unsupported}, \
         skipped known-stub {skipped_known_stub}, failed {}",
        failed.len()
    );
    for f in &failed {
        println!("FAILED: {f}");
    }
    assert!(
        failed.is_empty(),
        "all_fixtures: {} of {total} fixtures failed to load or run \
         (scored {scored}, skipped unsupported {skipped_unsupported}, \
         skipped known-stub {skipped_known_stub}); failures:\n{}",
        failed.len(),
        failed.join("\n")
    );
    assert!(
        total >= 44,
        "all_fixtures: expected at least 44 fixtures under {}, found {total} \
         (scored {scored}, skipped unsupported {skipped_unsupported}, \
         skipped known-stub {skipped_known_stub})",
        dir.display()
    );
}
