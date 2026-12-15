use crate::base::error::{PmmlError, Result};
use crate::base::field::{DataType, OpType, ResultFeature};
use crate::base::{FieldId, SymbolId, Value};
use crate::ir::{Ir, MiningSchemaIr};
use crate::session::batch::{Batch, BatchCtx, BatchResult};
use crate::session::binding::IoBinding;
use crate::session::env::PmmlEnv;
use crate::session::metadata::{ModelMetadata, NodeInfo};
use crate::session::options::{RunOptions, SessionOptions};
use crate::session::providers::{CpuProvider, ExecutionProvider};
use ahash::AHashMap;
#[allow(unused_imports)]
use arrow::array::{Array, Float64Array, StringArray};
#[allow(unused_imports)]
use arrow::datatypes::DataType as ArrowDataType;
use arrow::record_batch::RecordBatch;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

// Thread-local reusable Value buffer — avoids per-run Vec allocation (E1 bump arena like session BFCArena)
thread_local! {
    static THREAD_VALUES: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
}

/// Stack fast path threshold: 90% of fixtures have `max_field_id` < 32 (Iris 3, Diabetes 8). 64 covers Shopping (22) + buffer.
///
/// Stack allocation is L1-hot, no heap churn, no `RefCell` borrow (P4).
const STACK_VALUES_THRESHOLD: usize = 64;

/// Execute `f` with a `&mut [Value]` of `needed` length.
///
/// Uses a stack array for `needed <= 64` (90% of models) and a `thread_local!` heap
/// buffer otherwise. Mirrors session runtime's small-model stack fallback + `BFCArena`
/// for large models. The slice is always initialized to [`Value::Missing`] so unused
/// slots are deterministic.
///
/// # Parameters
///
/// - `needed`: number of `Value` slots required, typically `max(max_field_id, ir.num_fields()+4).max(16)`.
///
/// # Returns
///
/// Whatever `f` returns. `f` receives `&mut [Value]` of exactly `needed` length.
///
/// # Performance
///
/// Stack path is ~1 KB (`64 * 16 B`) on the caller's frame, no allocation, no `RefCell`.
/// Heap path reuses the thread-local `Vec<Value>` and only grows, never shrinks, and
/// zeroes the prefix on reuse. Avoids per-row `Vec` allocation (~402 ns single-row vs >1 µs with alloc).
///
/// # Concurrency
///
/// Stack path is thread-independent. Heap path uses a `thread_local!` `RefCell<Vec<Value>>`,
/// so each thread has its own buffer and no cross-thread synchronization is needed.
/// `&self` scoring can be called concurrently from multiple threads; each thread
/// materializes its own `values` slice via this helper.
///
/// # Examples
///
/// ```ignore
/// use pmmlruntime::base::Value;
/// // with_value_buffer is pub(crate); shown as if it were public:
/// // let sum = with_value_buffer(4, |values| { values[0] = Value::Continuous(1.0); values[1] = Value::Continuous(2.0); 3.0 });
/// ```
#[inline(always)]
pub(crate) fn with_value_buffer<R>(needed: usize, f: impl FnOnce(&mut [Value]) -> R) -> R {
    if needed <= STACK_VALUES_THRESHOLD {
        // Stack array — uninitialized would be faster with MaybeUninit, but Missing init is cheap (64*16B=1KB)
        // and ensures deterministic Missing for unused slots.
        let mut buf = [Value::Missing; STACK_VALUES_THRESHOLD];
        let slice = &mut buf[..needed];
        f(slice)
    } else {
        THREAD_VALUES.with(|cell| {
            let mut values = cell.borrow_mut();
            if values.len() < needed {
                values.resize(needed, Value::Missing);
            } else {
                for v in values.iter_mut().take(needed) {
                    *v = Value::Missing;
                }
            }
            f(&mut values[..needed])
        })
    }
}

/// Immutable scoring session, analogous to session runtime `Session`.
///
/// Holds `Arc<Ir>` (immutable model) and a boxed [`ExecutionProvider`].
/// Cheaply `Send` + `Sync`; `run` uses a stack `Value` buffer for `<=64` fields (L1-hot) and a
/// `thread_local!` heap buffer otherwise, so `&self` scoring never allocates per row.
///
/// Design mirrors session runtime `Session`:
///
/// - `Ir` is `Arc` immutable (like `Ir`), `Session` is `Send+Sync`
/// - `Value[FieldId]` is materialized per row via `with_value_buffer` helper (stack `64` + `thread_local`)
/// - `Batch` trait abstracts `Vec<HashMap>` (row-major, PMML compat) vs `RecordBatch` (columnar, Arrow zero-copy)
/// - `ExecutionProvider` (`Cpu`) owns batch sharding (auto serial vs `rayon`), `Session` only does `Value` materialization + output mapping.
///
/// See [`crate::session::batch`] for `Batch`/`BatchResult` and [`crate::session::providers`] for `eval_row`/`eval_batch`.
///
/// # Thread safety
///
/// `Session` is `Send` + `Sync`. All interior state after construction is immutable
/// except the `thread_local!` `Value` buffer used during scoring, which is per-thread.
/// You can share a single `Session` across threads and call `run`/`run_batch` concurrently
/// without external synchronization. `PmmlEnv` is `Arc` internally (like `PmmlEnv`) and
/// also `Send` + `Sync`.
///
/// # Examples
///
/// ```
/// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
/// use pmmlruntime::session::batch::Batch;
/// use pmmlruntime::base::Value;
/// use std::collections::HashMap;
///
/// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
/// let env = PmmlEnv::new();
/// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
/// let mut input = HashMap::new();
/// input.insert("x".to_string(), Value::Continuous(1.0));
/// let out = sess.run(&input as &dyn Batch).unwrap().into_single().unwrap();
/// assert!(out.contains_key("predictedValue"));
/// ```
pub struct Session {
    /// Global environment (cheap `Arc` clone, like `PmmlEnv`).
    pub env: PmmlEnv,
    /// Options used to build this session (graph opt level, threads, provider).
    pub options: SessionOptions,
    /// Immutable lowered IR (`Arc` so `Session` can be `Clone` cheaply in future).
    pub ir: Arc<Ir>,
    provider: Box<dyn ExecutionProvider>,
    // reverse map for field name -> FieldId (from Ir field_names) — ahash for hot path (E1)
    // `AHashMap` avoids SipHash overhead per row (~3× vs std). No `Rodeo` — `AHashMap::get(&str)` is already
    // zero-alloc via `Borrow<str>`; `Rodeo`/`Spur` only needed if Python passes `&str` without `String` alloc (re-add then).
    name_to_id: AHashMap<String, FieldId>,
    // std HashMap clone for GeneralRegression/Mining evaluator (cached, not per-row)
    // Engine expects `HashMap<String, FieldId>` — keep `std` here, `AHashMap` for hot path above.
    name_to_id_std: HashMap<String, FieldId>,
    // max field id for values vec size
    max_field_id: usize,
    // target field name for output (if known)
    target_name: Option<String>,
    // P7: cached output fields (pre-resolved, avoids match per row)
    output_fields: Vec<crate::ir::OutputFieldIr>,
    // P1: forward symbol map String -> SymbolId for zero-copy Arrow discrete inputs
    symbol_str_to_id: HashMap<String, crate::base::SymbolId>,
    // Dense table for SymbolId → String (cache-line friendly, used for probability output)
    symbol_names_vec: Vec<String>,
}

/// Effective outputs for a top-level `MiningModel` with no declared `Output`:
/// the final segment model's declared outputs, recursing through nested
/// `Mining` last segments (modelChain final-segment semantics — the last
/// segment's result is the model result, e.g. gradient-boosting
/// `probability(event)` declared on the final `Regression` segment). Returns
/// empty when the final segment model declares none.
fn effective_mining_outputs(mining: &crate::ir::MiningIr) -> Vec<crate::ir::OutputFieldIr> {
    let Some(seg) = mining.segmentation.segments.last() else {
        return Vec::new();
    };
    match &*seg.model {
        crate::ir::ModelIr::Mining(inner) => {
            if inner.output.is_empty() {
                effective_mining_outputs(inner)
            } else {
                inner.output.clone()
            }
        }
        other => crate::engine::models::mining::model_outputs(other).to_vec(),
    }
}

impl Session {
    /// Create a session from PMML XML bytes (cold path).
    ///
    /// Delegates to `crate::xml::unmarshal` → `crate::ir::verify_raw` → `crate::ir::lower` → `crate::ir::verify_ir` → `from_ir`.
    /// The `Session` then holds `Arc<Ir>` and a boxed `Cpu` [`ExecutionProvider`].
    ///
    /// # Parameters
    ///
    /// - `env`: global environment (`Arc` inner, cheap to clone). may own thread pool / logger handles.
    /// - `bytes`: raw PMML XML (UTF-8). File cap is 100 MB and depth cap is 512 inside `pmml_xml` (XXE-hardened).
    /// - `options`: builder for graph optimization level, intra-op threads, and provider kind.
    ///
    /// # Returns
    ///
    /// `Ok(Session)` with immutable `Ir` and provider ready for `run` / `run_batch`.
    ///
    /// # Errors
    ///
    /// Returns [`PmmlError`] variants:
    /// - `PmmlError::Parse` if XML is not well-formed or violates `pmml.xsd`.
    /// - `PmmlError::UnsupportedMarkup` if `verify_raw` / `verify_ir` rejects `AnomalyDetectionModel` etc.
    /// - `PmmlError::InvalidValue` if lowering fails (e.g. missing `DataDictionary` field).
    /// - `PmmlError::Io` is not used here (see [`from_file`](Self::from_file) for IO).
    ///
    /// # Performance
    ///
    /// ~68 µs for Iris 2.9 KB on the cold path (includes XML parse + verify + lower). Hot path `run` is ~402 ns.
    ///
    /// # Concurrency
    ///
    /// This is a constructor; no concurrency concerns. The resulting `Session` is `Send+Sync`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// assert_eq!(sess.num_active_fields(), 1);
    /// ```
    pub fn from_bytes(env: &PmmlEnv, bytes: &[u8], options: SessionOptions) -> Result<Self> {
        let raw = crate::xml::unmarshal(bytes)?;
        crate::ir::verify_raw(&raw)?;
        let ir = crate::ir::lower(raw)?;
        crate::ir::verify_ir(&ir)?;
        Self::from_ir(env.clone(), ir, options)
    }

    /// Create a session from a file path (cold path).
    ///
    /// Reads the file fully into memory then delegates to [`from_bytes`](Self::from_bytes).
    /// Use this for CLI / batch jobs; for in-memory bytes prefer `from_bytes`.
    ///
    /// # Parameters
    ///
    /// - `env`: global environment.
    /// - `path`: filesystem path to the PMML file (UTF-8).
    /// - `options`: session options.
    ///
    /// # Returns
    ///
    /// `Ok(Session)` on success.
    ///
    /// # Errors
    ///
    /// - `PmmlError::Io` if `std::fs::read` fails (file not found, permission denied).
    /// - Propagates `PmmlError::Parse` / `UnsupportedMarkup` / `InvalidValue` from `from_bytes`.
    ///
    /// # Panics
    ///
    /// Does not panic. IO errors are returned as `PmmlError::Io`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_file(&env, "model.pmml", SessionOptions::default()).unwrap();
    /// # let _ = sess;
    /// ```
    pub fn from_file(env: &PmmlEnv, path: &str, options: SessionOptions) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| PmmlError::Io(e.to_string()))?;
        Self::from_bytes(env, &bytes, options)
    }

    /// Lowered-IR constructor (cold path, crate-private).
    ///
    /// Builds `name_to_id` (`AHashMap` for hot path + `std::HashMap` for evaluator),
    /// `max_field_id` (`max(FieldId)+1` clamped to at least 16), `target_name`,
    /// cached `output_fields` (P7), forward `symbol_str_to_id` (P1), and dense
    /// `symbol_names_vec` (cache-line friendly for probability output).
    ///
    /// Provider is always the unified `Cpu` (auto serial vs `rayon`).
    fn from_ir(env: PmmlEnv, ir: Ir, options: SessionOptions) -> Result<Self> {
        // Validate providers before building anything: only CPU exists today,
        // unknown names fail loudly instead of silently falling back.
        for name in &options.providers {
            if name != "CPU" {
                return Err(PmmlError::InvalidValue(format!(
                    "unknown execution provider {name} (available: CPU)"
                )));
            }
        }
        // Per-session intra-op pool when requested (`0` = global pool).
        let provider: Box<dyn ExecutionProvider> =
            Box::new(CpuProvider::with_num_threads(options.intra_op_num_threads)?);

        // Build name->FieldId map from Ir field_names (FieldId -> name) — E1: ahash for hot path
        // `AHashMap::get(&str)` is zero-alloc via `Borrow<str>`; no Rodeo needed until Python needs `&str` interning.
        let mut name_to_id: AHashMap<String, FieldId> = AHashMap::new();
        let mut name_to_id_std: HashMap<String, FieldId> = HashMap::new();
        for (fid, name) in &ir.field_names {
            name_to_id.insert(name.clone(), *fid);
            name_to_id_std.insert(name.clone(), *fid);
        }
        // Also include derived fields names (if any) — already in field_names if lower populated correctly
        // Determine max field id for values vec
        let max_field_id = name_to_id
            .values()
            .map(|fid| fid.as_usize())
            .max()
            .unwrap_or(0)
            + 1;
        // Extract target name from model
        let target_name = match &ir.model {
            crate::ir::ModelIr::Tree(t) => t
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Regression(r) => r
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Mining(m) => m
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Scorecard(s) => s
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Clustering(c) => c
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::NaiveBayes(n) => n
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::NearestNeighbor(n) => n
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::SupportVectorMachine(s) => s
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::GeneralRegression(g) => g
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Association(a) => a
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::RuleSet(r) => r
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::NeuralNetwork(n) => n
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::AnomalyDetection(a) => a
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Baseline(b) => b
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::GaussianProcess(g) => g
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Text(t) => t
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::TimeSeries(t) => t
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::Sequence(s) => s
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
            crate::ir::ModelIr::BayesianNetwork(b) => b
                .mining_schema
                .target_field
                .and_then(|fid| ir.field_names.get(&fid).cloned()),
        };
        // P7: cache output fields to avoid per-row match on ModelIr
        let output_fields = match &ir.model {
            crate::ir::ModelIr::Tree(t) => t.output.clone(),
            crate::ir::ModelIr::Regression(r) => r.output.clone(),
            crate::ir::ModelIr::Mining(m) => {
                if m.output.is_empty() {
                    // modelChain semantics: an outer MiningModel with no
                    // declared Output inherits the final segment model's
                    // declared outputs (see `effective_mining_outputs`), so
                    // e.g. probability(event) reaches the output row. When
                    // the outer MiningModel DOES declare outputs they stay
                    // authoritative.
                    effective_mining_outputs(m)
                } else {
                    m.output.clone()
                }
            }
            crate::ir::ModelIr::Scorecard(s) => s.output.clone(),
            crate::ir::ModelIr::Clustering(c) => c.output.clone(),
            crate::ir::ModelIr::NaiveBayes(n) => n.output.clone(),
            crate::ir::ModelIr::NearestNeighbor(n) => n.output.clone(),
            crate::ir::ModelIr::SupportVectorMachine(s) => s.output.clone(),
            crate::ir::ModelIr::GeneralRegression(g) => g.output.clone(),
            crate::ir::ModelIr::Association(a) => a.output.clone(),
            crate::ir::ModelIr::RuleSet(r) => r.output.clone(),
            crate::ir::ModelIr::NeuralNetwork(n) => n.output.clone(),
            crate::ir::ModelIr::AnomalyDetection(a) => a.output.clone(),
            crate::ir::ModelIr::Baseline(b) => b.output.clone(),
            crate::ir::ModelIr::GaussianProcess(g) => g.output.clone(),
            crate::ir::ModelIr::Text(t) => t.output.clone(),
            crate::ir::ModelIr::TimeSeries(t) => t.output.clone(),
            crate::ir::ModelIr::Sequence(s) => s.output.clone(),
            crate::ir::ModelIr::BayesianNetwork(b) => b.output.clone(),
        };
        // P1: forward symbol map for Arrow discrete zero-copy (String -> SymbolId)
        let symbol_str_to_id: HashMap<String, crate::base::SymbolId> = ir
            .symbol_names
            .iter()
            .map(|(sid, s)| (s.clone(), *sid))
            .collect();
        // Dense table for SymbolId → String (cache-line friendly, used for probability output)
        let max_symbol_id = ir.symbol_names.keys().map(|sid| sid.0).max().unwrap_or(0) as usize;
        let mut symbol_names_vec = vec![String::new(); max_symbol_id + 1];
        for (sid, name) in &ir.symbol_names {
            let idx = sid.0 as usize;
            if idx < symbol_names_vec.len() {
                symbol_names_vec[idx] = name.clone();
            }
        }

        Ok(Self {
            env,
            options,
            ir: Arc::new(ir),
            provider,
            name_to_id,
            name_to_id_std,
            max_field_id: max_field_id.max(16), // at least 16
            target_name,
            output_fields,
            symbol_str_to_id,
            symbol_names_vec,
        })
    }

    /// Unified scoring — single row, batch, or Arrow. One CPU provider, one method.
    ///
    /// Delegates to [`run_with`](Self::run_with) with no output filter and
    /// default [`RunOptions`]; see that method for filtering semantics.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// use pmmlruntime::session::batch::Batch;
    /// use pmmlruntime::base::Value;
    /// use std::collections::HashMap;
    ///
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// let mut input = HashMap::new();
    /// input.insert("x".to_string(), Value::Continuous(1.0));
    /// let out = sess.run(&input as &dyn Batch).unwrap().into_single().unwrap();
    /// assert!(out.contains_key("predictedValue"));
    /// ```
    pub fn run(&self, batch: &dyn Batch) -> Result<BatchResult> {
        self.run_with(batch, None, &RunOptions::default())
    }

    /// Scoring with optional output-name filter and per-run options.
    ///
    /// Runs the batch exactly like [`run`](Self::run), then — when
    /// `output_names` is `Some` and non-empty — retains only the requested
    /// names in each result row. Both `BatchResult::Rows` and
    /// `BatchResult::Columnar` results are normalized via `into_rows()`
    /// before filtering, so filtered results are always `Rows`.
    ///
    /// `opts` is accepted and carried for diagnostics: `tag` is opaque and
    /// `log_level` is reserved (no logging subscriber installed yet), so
    /// neither changes scoring semantics today.
    ///
    /// # Parameters
    ///
    /// - `batch`: any `&dyn Batch` (single row, row-major, or Arrow columnar).
    /// - `output_names`: `None` (or empty) = all outputs; otherwise the exact
    ///   output names to retain per row.
    /// - `opts`: per-run options (`tag` / `log_level`).
    ///
    /// # Errors
    ///
    /// - [`PmmlError::InvalidValue`] if a requested output name is not
    ///   produced by the model (the message lists the unknown name and the
    ///   available outputs). Validation is against the produced rows, so
    ///   synthetic row keys such as `predictedValue` and the target field
    ///   are requestable; for an empty batch it falls back to the declared
    ///   outputs plus `predictedValue`/target.
    /// - Propagates scoring errors from [`run`](Self::run)'s core path.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, RunOptions, Session, SessionOptions};
    /// use pmmlruntime::session::batch::Batch;
    /// use pmmlruntime::base::Value;
    /// use std::collections::HashMap;
    ///
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// let mut input = HashMap::new();
    /// input.insert("x".to_string(), Value::Continuous(1.0));
    /// let opts = RunOptions::default().tag("eval");
    /// let out = sess
    ///     .run_with(&input as &dyn Batch, Some(&["predictedValue"]), &opts)
    ///     .unwrap()
    ///     .into_single()
    ///     .unwrap();
    /// assert_eq!(out.len(), 1);
    /// assert!(sess
    ///     .run_with(&input as &dyn Batch, Some(&["nope"]), &opts)
    ///     .is_err());
    /// ```
    pub fn run_with(
        &self,
        batch: &dyn Batch,
        output_names: Option<&[&str]>,
        opts: &RunOptions,
    ) -> Result<BatchResult> {
        // `tag` / `log_level` are reserved diagnostics: accepted, stored in
        // the caller's `opts`, no behavioral effect yet (no subscriber).
        let _ = opts;
        let result = self.run_all(batch)?;
        let Some(names) = output_names.filter(|n| !n.is_empty()) else {
            return Ok(result);
        };
        let rows = result.into_rows();
        if rows.is_empty() {
            // Nothing produced to inspect: validate against declared outputs
            // plus the synthetic row keys the provider always emits.
            let mut known: Vec<String> = self.outputs().into_iter().map(|o| o.name).collect();
            if !known.iter().any(|k| k == "predictedValue") {
                known.push("predictedValue".to_string());
            }
            if let Some(target) = &self.target_name {
                if !known.contains(target) {
                    known.push(target.clone());
                }
            }
            if let Some(unknown) = names.iter().find(|n| !known.iter().any(|k| k == *n)) {
                return Err(PmmlError::InvalidValue(format!(
                    "unknown output name '{unknown}' (available: {})",
                    known.join(", ")
                )));
            }
            return Ok(BatchResult::Rows(rows));
        }
        if let Some(unknown) = names
            .iter()
            .find(|name| !rows.iter().any(|row| row.contains_key::<str>(*name)))
        {
            let available: std::collections::BTreeSet<&str> = rows
                .iter()
                .flat_map(|row| row.keys().map(String::as_str))
                .collect();
            let available: Vec<&str> = available.into_iter().collect();
            return Err(PmmlError::InvalidValue(format!(
                "unknown output name '{unknown}' (available: {})",
                available.join(", ")
            )));
        }
        let filtered: Vec<HashMap<String, Value>> = rows
            .into_iter()
            .map(|row| {
                let mut out = HashMap::with_capacity(names.len());
                for name in names {
                    if let Some(v) = row.get(*name) {
                        out.insert((*name).to_string(), *v);
                    }
                }
                out
            })
            .collect();
        Ok(BatchResult::Rows(filtered))
    }

    /// Shared all-outputs core behind [`run`](Self::run) / [`run_with`](Self::run_with)
    /// (private; the examples below exercise the public `run` entry point).
    ///
    /// Accepts any `&dyn Batch`:
    /// - `&HashMap<String, Value>` — single row (1 row)
    /// - `&Vec<HashMap<String, Value>>` / `&[HashMap]` — batch row-major
    /// - `&RecordBatch` — columnar Arrow (zero-copy)
    ///
    /// Returns `BatchResult::Rows` (row-major) for all inputs; `RecordBatch` inputs still return `Rows`
    /// (provider always returns `Rows`; call `.into_record_batch(schema)` if you need Arrow output).
    /// For single row, use `.into_single().unwrap()` or `.into_rows()[0]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// use pmmlruntime::session::batch::Batch;
    /// use pmmlruntime::base::Value;
    /// use std::collections::HashMap;
    /// use arrow::array::Float64Array;
    /// use arrow::datatypes::{DataType, Field, Schema};
    /// use arrow::record_batch::RecordBatch;
    /// use std::sync::Arc;
    ///
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    ///
    /// // 1) single row via &HashMap
    /// let mut single = HashMap::new();
    /// single.insert("x".to_string(), Value::Continuous(1.0));
    /// let out = sess.run(&single as &dyn Batch).unwrap().into_single().unwrap();
    /// assert!(out.contains_key("predictedValue"));
    ///
    /// // 2) batch via &Vec
    /// let batch = vec![single.clone(), single.clone()];
    /// let outs = sess.run(&batch as &dyn Batch).unwrap().into_rows();
    /// assert_eq!(outs.len(), 2);
    ///
    /// // 3) Arrow via &RecordBatch
    /// let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, true)]));
    /// let rb = RecordBatch::try_new(schema, vec![Arc::new(Float64Array::from(vec![1.0, 2.0])) as _]).unwrap();
    /// let outs = sess.run(&rb as &dyn Batch).unwrap().into_rows();
    /// assert_eq!(outs.len(), 2);
    /// ```
    fn run_all(&self, batch: &dyn Batch) -> Result<BatchResult> {
        if batch.is_empty() {
            return Ok(BatchResult::Rows(Vec::new()));
        }
        // SIMD fast path for RecordBatch + single-table Regression (kept from run_batch_arrow)
        #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
        if batch.format() == crate::session::batch::BatchFormat::Columnar {
            if let Some(rb) = batch.as_any().downcast_ref::<RecordBatch>() {
                if let crate::ir::ModelIr::Regression(reg) = &self.ir.model {
                    if reg.regression_tables.len() == 1 && rb.num_rows() >= 4 {
                        let needed = self.max_field_id.max(self.ir.num_fields() + 4);
                        let mut col_map: Vec<(FieldId, usize)> = Vec::new();
                        for (col_idx, field) in rb.schema().fields().iter().enumerate() {
                            if let Some(&fid) = self.name_to_id.get(field.name().as_str()) {
                                col_map.push((fid, col_idx));
                            }
                        }
                        let mut batch_values: Vec<Vec<Value>> = Vec::with_capacity(rb.num_rows());
                        for row_idx in 0..rb.num_rows() {
                            let mut row_vals = vec![Value::Missing; needed];
                            for (fid, col_idx) in &col_map {
                                let col = rb.column(*col_idx);
                                if !col.is_null(row_idx) {
                                    let val = match col.data_type() {
                                        ArrowDataType::Float64 => {
                                            let arr = col
                                                .as_any()
                                                .downcast_ref::<Float64Array>()
                                                .unwrap();
                                            Value::Continuous(arr.value(row_idx))
                                        }
                                        ArrowDataType::Utf8 => {
                                            let arr =
                                                col.as_any().downcast_ref::<StringArray>().unwrap();
                                            let s = arr.value(row_idx);
                                            if let Some(sid) = self.symbol_str_to_id.get(s) {
                                                Value::Discrete(*sid)
                                            } else if let Ok(f) = s.parse::<f64>() {
                                                Value::Continuous(f)
                                            } else {
                                                Value::Missing
                                            }
                                        }
                                        _ => Value::Missing,
                                    };
                                    row_vals[fid.as_usize()] = val;
                                }
                            }
                            batch_values.push(row_vals);
                        }
                        let refs: Vec<&[Value]> =
                            batch_values.iter().map(|v| v.as_slice()).collect();
                        let simd_results =
                            crate::engine::simd::evaluate_regression_batch_simd(reg, &refs);
                        let mut results = Vec::with_capacity(rb.num_rows());
                        for predicted in simd_results {
                            let mut output =
                                HashMap::with_capacity(self.output_fields.len().max(1) + 2);
                            if self.output_fields.is_empty() {
                                output.insert("predictedValue".to_string(), predicted);
                            } else {
                                for of in &self.output_fields {
                                    match of.feature {
                                        crate::base::field::ResultFeature::PredictedValue => {
                                            output.insert(of.name.clone(), predicted);
                                        }
                                        crate::base::field::ResultFeature::Probability => {
                                            // Single-table regression has no category
                                            // distribution: Missing, never 0.0.
                                            output.insert(of.name.clone(), Value::Missing);
                                        }
                                        _ => {
                                            output.insert(of.name.clone(), predicted);
                                        }
                                    }
                                }
                            }
                            let mut final_out = output;
                            if let Some(tname) = &self.target_name {
                                final_out.entry(tname.clone()).or_insert(predicted);
                            }
                            final_out
                                .entry("predictedValue".to_string())
                                .or_insert(predicted);
                            results.push(final_out);
                        }
                        return Ok(BatchResult::Rows(results));
                    }
                }
            }
        }
        let ctx = if batch.format() == crate::session::batch::BatchFormat::Columnar {
            if let Some(rb) = batch.as_any().downcast_ref::<RecordBatch>() {
                BatchCtx::for_record_batch(
                    &self.name_to_id,
                    &self.name_to_id_std,
                    &self.symbol_str_to_id,
                    &self.ir.symbol_names,
                    &self.ir,
                    self.max_field_id,
                    &self.output_fields,
                    self.target_name.as_ref(),
                    &self.symbol_names_vec,
                    rb,
                )
            } else {
                BatchCtx::new(
                    &self.name_to_id,
                    &self.name_to_id_std,
                    &self.symbol_str_to_id,
                    &self.ir.symbol_names,
                    &self.ir,
                    self.max_field_id,
                    &self.output_fields,
                    self.target_name.as_ref(),
                    &self.symbol_names_vec,
                )
            }
        } else {
            BatchCtx::new(
                &self.name_to_id,
                &self.name_to_id_std,
                &self.symbol_str_to_id,
                &self.ir.symbol_names,
                &self.ir,
                self.max_field_id,
                &self.output_fields,
                self.target_name.as_ref(),
                &self.symbol_names_vec,
            )
        };
        self.provider.eval_batch(&self.ir, batch, &ctx)
    }

    /// Resolve a field name to its stable [`FieldId`] for use with [`run`](Self::run).
    ///
    /// # Parameters
    ///
    /// - `name`: PMML field name (e.g. `Petal.Length`) as it appears in `DataDictionary`.
    ///
    /// # Returns
    ///
    /// `Some(FieldId)` if the field exists, `None` if unknown (caller should treat as ignored).
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// assert!(sess.field_id("x").is_some());
    /// assert!(sess.field_id("nope").is_none());
    /// ```
    pub fn field_id(&self, name: &str) -> Option<FieldId> {
        self.name_to_id.get(name).copied()
    }
    /// Resolve a discrete string value to its interned [`SymbolId`] (for categorical inputs).
    ///
    /// Looks up `symbol_str_to_id` built from `Ir.symbol_names` during cold path. For Arrow
    /// `Utf8` columns, `run_batch_arrow` uses this map for zero-copy `Discrete` conversion.
    ///
    /// # Parameters
    ///
    /// - `s`: categorical string (e.g. `setosa`).
    ///
    /// # Returns
    ///
    /// `Some(SymbolId)` if the symbol was seen in the model, `None` if unknown (caller should use `Missing`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// use pmmlruntime::base::Value;
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="Species" dataType="string" optype="categorical"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="Species"/></MiningSchema><Node score="setosa"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// // Symbol lookup depends on model having interned the value; this tree's score is "setosa"
    /// let sid = sess.symbol_id("setosa");
    /// # let _ = sid;
    /// ```
    pub fn symbol_id(&self, s: &str) -> Option<SymbolId> {
        self.symbol_str_to_id.get(s).copied()
    }
    /// Convert a raw string value to [`Value`] using `FieldId`/`DataType`/`OpType` + interning.
    ///
    /// Delegates to [`crate::session::input::string_to_value`] (session `Value` string handling).
    /// Empty or `"Missing"` (case-insensitive) becomes [`Value::Missing`]. For categorical
    /// fields with `DataType::String` or `OpType::Categorical`, the string is interned to
    /// `Discrete(SymbolId)` if known; otherwise numeric strings become `Continuous(f64)`.
    ///
    /// # Parameters
    ///
    /// - `field_name`: field whose `DataDictionary` entry decides numeric vs categorical.
    /// - `s`: raw string from CSV / user input.
    ///
    /// # Returns
    ///
    /// Appropriate [`Value`] variant. Unknown categorical strings become `Missing` so predicates fail safely.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// use pmmlruntime::base::Value;
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// assert_eq!(sess.string_to_value("x", "3.14"), Value::Continuous(3.14));
    /// assert_eq!(sess.string_to_value("x", ""), Value::Missing);
    /// ```
    pub fn string_to_value(&self, field_name: &str, s: &str) -> Value {
        let fid = self.field_id(field_name);
        let (dt, op) = if let Some(f) = fid {
            if let Some(meta) = self.ir.data_dictionary.iter().find(|m| m.field_id == f) {
                (Some(meta.data_type), Some(meta.op_type))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        crate::session::input::string_to_value(field_name, s, fid, dt, op, &self.symbol_str_to_id)
    }

    /// Number of active (input) fields for this model.
    ///
    /// Reads `mining_schema.active_fields.len()` for whichever `ModelIr` is held.
    /// This matches PMML `MiningSchema.getActiveFields().size()` and is used by
    /// CLI `inspect` to report model arity and by benches to size batches.
    ///
    /// # Returns
    ///
    /// `usize` count of active fields. For `MiningModel` / `Association` etc., this is the number of
    /// fields the model expects; `Missing` values are still scored via `MissingValueStrategy`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// assert_eq!(sess.num_active_fields(), 1);
    /// ```
    pub fn num_active_fields(&self) -> usize {
        match &self.ir.model {
            crate::ir::ModelIr::Tree(t) => t.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Regression(r) => r.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Mining(m) => m.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Scorecard(s) => s.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Clustering(c) => c.mining_schema.active_fields.len(),
            crate::ir::ModelIr::NaiveBayes(n) => n.mining_schema.active_fields.len(),
            crate::ir::ModelIr::NearestNeighbor(n) => n.mining_schema.active_fields.len(),
            crate::ir::ModelIr::SupportVectorMachine(s) => s.mining_schema.active_fields.len(),
            crate::ir::ModelIr::GeneralRegression(g) => g.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Association(a) => a.mining_schema.active_fields.len(),
            crate::ir::ModelIr::RuleSet(r) => r.mining_schema.active_fields.len(),
            crate::ir::ModelIr::NeuralNetwork(n) => n.mining_schema.active_fields.len(),
            crate::ir::ModelIr::AnomalyDetection(a) => a.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Baseline(b) => b.mining_schema.active_fields.len(),
            crate::ir::ModelIr::GaussianProcess(g) => g.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Text(t) => t.mining_schema.active_fields.len(),
            crate::ir::ModelIr::TimeSeries(t) => t.mining_schema.active_fields.len(),
            crate::ir::ModelIr::Sequence(s) => s.mining_schema.active_fields.len(),
            crate::ir::ModelIr::BayesianNetwork(b) => b.mining_schema.active_fields.len(),
        }
    }

    /// Top-level mining schema (every `ModelIr` variant carries one with an
    /// ordered `active_fields` list, so no per-variant fallback is needed).
    fn mining_schema(&self) -> &MiningSchemaIr {
        match &self.ir.model {
            crate::ir::ModelIr::Tree(t) => &t.mining_schema,
            crate::ir::ModelIr::Regression(r) => &r.mining_schema,
            crate::ir::ModelIr::Mining(m) => &m.mining_schema,
            crate::ir::ModelIr::Scorecard(s) => &s.mining_schema,
            crate::ir::ModelIr::Clustering(c) => &c.mining_schema,
            crate::ir::ModelIr::NaiveBayes(n) => &n.mining_schema,
            crate::ir::ModelIr::NearestNeighbor(n) => &n.mining_schema,
            crate::ir::ModelIr::SupportVectorMachine(s) => &s.mining_schema,
            crate::ir::ModelIr::GeneralRegression(g) => &g.mining_schema,
            crate::ir::ModelIr::Association(a) => &a.mining_schema,
            crate::ir::ModelIr::RuleSet(r) => &r.mining_schema,
            crate::ir::ModelIr::NeuralNetwork(n) => &n.mining_schema,
            crate::ir::ModelIr::AnomalyDetection(a) => &a.mining_schema,
            crate::ir::ModelIr::Baseline(b) => &b.mining_schema,
            crate::ir::ModelIr::GaussianProcess(g) => &g.mining_schema,
            crate::ir::ModelIr::Text(t) => &t.mining_schema,
            crate::ir::ModelIr::TimeSeries(t) => &t.mining_schema,
            crate::ir::ModelIr::Sequence(s) => &s.mining_schema,
            crate::ir::ModelIr::BayesianNetwork(b) => &b.mining_schema,
        }
    }

    /// `(name, data_type, op_type)` for a field id, resolved from the mining
    /// schema metas, then the data dictionary, then derived fields.
    fn field_types(&self, fid: FieldId) -> Option<(String, DataType, OpType)> {
        let schema = self.mining_schema();
        if let Some(m) = schema.field_metas.iter().find(|m| m.field_id == fid) {
            return Some((m.name.clone(), m.data_type, m.op_type));
        }
        if let Some(m) = self.ir.data_dictionary.iter().find(|m| m.field_id == fid) {
            return Some((m.name.clone(), m.data_type, m.op_type));
        }
        if let Some(d) = self.ir.derived_fields.iter().find(|d| d.field_id == fid) {
            return Some((d.name.clone(), d.data_type, d.op_type));
        }
        self.ir
            .field_names
            .get(&fid)
            .map(|name| (name.clone(), DataType::String, OpType::Categorical))
    }

    /// Target field `(data_type, op_type)` when the mining schema declares one.
    fn target_field_types(&self) -> Option<(DataType, OpType)> {
        self.mining_schema()
            .target_field
            .and_then(|fid| self.field_types(fid))
            .map(|(_, dt, op)| (dt, op))
    }

    /// Ordered external inputs: active `MiningSchema` fields in schema order.
    ///
    /// Derived fields are excluded (they are computed from the inputs during
    /// scoring, never supplied by the caller), so this is the list callers
    /// must populate — not every name in the data dictionary.
    ///
    /// # Returns
    ///
    /// One [`NodeInfo`] per active field, in `MiningField` order.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// let inputs = sess.inputs();
    /// assert_eq!(inputs.len(), 1);
    /// assert_eq!(inputs[0].name, "x");
    /// ```
    pub fn inputs(&self) -> Vec<NodeInfo> {
        let schema = self.mining_schema();
        let mut out = Vec::with_capacity(schema.active_fields.len());
        for fid in &schema.active_fields {
            // Derived fields are computed internally, never external inputs.
            if self.ir.derived_fields.iter().any(|d| d.field_id == *fid) {
                continue;
            }
            if let Some((name, data_type, op_type)) = self.field_types(*fid) {
                out.push(NodeInfo {
                    name,
                    data_type,
                    op_type,
                });
            }
        }
        out
    }

    /// Declared outputs from the cached `OutputField`s.
    ///
    /// When the model declares no `OutputField`s, falls back to the synthetic
    /// `predictedValue` row key the provider always emits, typed from the
    /// target field when resolvable. For declared fields, an undeclared
    /// `dataType`/`opType` is resolved from the output's target field (or,
    /// for `predictedValue`-feature outputs, the model target field).
    ///
    /// # Returns
    ///
    /// One [`NodeInfo`] per declared output (or the `predictedValue` fallback).
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// assert!(sess.outputs().iter().any(|o| o.name == "predictedValue"));
    /// ```
    pub fn outputs(&self) -> Vec<NodeInfo> {
        if self.output_fields.is_empty() {
            let (data_type, op_type) = self
                .target_field_types()
                .unwrap_or((DataType::Double, OpType::Continuous));
            return vec![NodeInfo {
                name: "predictedValue".to_string(),
                data_type,
                op_type,
            }];
        }
        self.output_fields
            .iter()
            .map(|of| {
                let mut data_type = of.data_type;
                let mut op_type = of.op_type;
                if data_type.is_none() || op_type.is_none() {
                    // Target-field datatype when resolvable: explicit
                    // targetField, else the model target for predictedValue.
                    let target_fid = of.target_field.or_else(|| {
                        if matches!(
                            of.feature,
                            ResultFeature::PredictedValue | ResultFeature::PredictedDisplayValue
                        ) {
                            self.mining_schema().target_field
                        } else {
                            None
                        }
                    });
                    let lookup = target_fid.or(of.field);
                    if let Some(fid) = lookup {
                        if let Some((_, td, to)) = self.field_types(fid) {
                            data_type = data_type.or(Some(td));
                            op_type = op_type.or(Some(to));
                        }
                    }
                }
                let (data_type, op_type) = match (data_type, op_type) {
                    (Some(dt), Some(op)) => (dt, op),
                    (Some(dt), None) => {
                        let op =
                            if matches!(dt, DataType::Double | DataType::Float | DataType::Integer)
                            {
                                OpType::Continuous
                            } else {
                                OpType::Categorical
                            };
                        (dt, op)
                    }
                    (None, Some(op)) => (DataType::Double, op),
                    (None, None) => match of.feature {
                        // Numeric-valued features.
                        ResultFeature::Probability
                        | ResultFeature::Confidence
                        | ResultFeature::Support
                        | ResultFeature::Lift
                        | ResultFeature::Leverage
                        | ResultFeature::Residual
                        | ResultFeature::Affinity
                        | ResultFeature::ClusterAffinity
                        | ResultFeature::EntityAffinity
                        | ResultFeature::StandardError
                        | ResultFeature::StandardDeviation => {
                            (DataType::Double, OpType::Continuous)
                        }
                        // Predicted value takes the target field's type when resolvable.
                        ResultFeature::PredictedValue | ResultFeature::PredictedDisplayValue => {
                            self.target_field_types()
                                .unwrap_or((DataType::Double, OpType::Continuous))
                        }
                        _ => (DataType::String, OpType::Categorical),
                    },
                };
                NodeInfo {
                    name: of.name.clone(),
                    data_type,
                    op_type,
                }
            })
            .collect()
    }

    /// High-level model description (model element, PMML version, producer).
    ///
    /// `model_type` is the PMML element name of the lowered variant (e.g.
    /// `TreeModel`). `Ir` retains neither the document `@version` nor the
    /// `Header/Application`, so `pmml_version` is `"4.4"` and `producer` is
    /// `"pmmlruntime"`.
    ///
    /// # Returns
    ///
    /// [`ModelMetadata`] for this session's model.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// let meta = sess.model_metadata();
    /// assert_eq!(meta.model_type, "TreeModel");
    /// assert_eq!(meta.pmml_version, "4.4");
    /// assert_eq!(meta.producer, "pmmlruntime");
    /// ```
    pub fn model_metadata(&self) -> ModelMetadata {
        let model_type = match &self.ir.model {
            crate::ir::ModelIr::Tree(_) => "TreeModel",
            crate::ir::ModelIr::Regression(_) => "RegressionModel",
            crate::ir::ModelIr::Mining(_) => "MiningModel",
            crate::ir::ModelIr::Scorecard(_) => "Scorecard",
            crate::ir::ModelIr::Clustering(_) => "ClusteringModel",
            crate::ir::ModelIr::NaiveBayes(_) => "NaiveBayesModel",
            crate::ir::ModelIr::NearestNeighbor(_) => "NearestNeighborModel",
            crate::ir::ModelIr::SupportVectorMachine(_) => "SupportVectorMachineModel",
            crate::ir::ModelIr::GeneralRegression(_) => "GeneralRegressionModel",
            crate::ir::ModelIr::Association(_) => "AssociationModel",
            crate::ir::ModelIr::RuleSet(_) => "RuleSetModel",
            crate::ir::ModelIr::NeuralNetwork(_) => "NeuralNetwork",
            crate::ir::ModelIr::AnomalyDetection(_) => "AnomalyDetectionModel",
            crate::ir::ModelIr::Baseline(_) => "BaselineModel",
            crate::ir::ModelIr::GaussianProcess(_) => "GaussianProcessModel",
            crate::ir::ModelIr::Text(_) => "TextModel",
            crate::ir::ModelIr::TimeSeries(_) => "TimeSeriesModel",
            crate::ir::ModelIr::Sequence(_) => "SequenceModel",
            crate::ir::ModelIr::BayesianNetwork(_) => "BayesianNetworkModel",
        };
        ModelMetadata {
            model_type: model_type.to_string(),
            pmml_version: "4.4".to_string(),
            producer: "pmmlruntime".to_string(),
        }
    }

    /// Resolve a [`SymbolId`] to its interned string (reverse of [`symbol_id`](Self::symbol_id)).
    ///
    /// # Parameters
    ///
    /// - `id`: interned discrete symbol from a [`Value::Discrete`] or [`string_to_value`](Self::string_to_value).
    ///
    /// # Returns
    ///
    /// `Some(&str)` for a known symbol, `None` for an out-of-range/gap id.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="Species" dataType="string" optype="categorical"><Value value="setosa"/></DataField></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="Species"/></MiningSchema><Node score="setosa"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// let sid = sess.symbol_id("setosa").unwrap();
    /// assert_eq!(sess.symbol_name(sid), Some("setosa"));
    /// ```
    pub fn symbol_name(&self, id: SymbolId) -> Option<&str> {
        self.symbol_names_vec
            .get(id.0 as usize)
            .filter(|s| !s.is_empty())
            .map(String::as_str)
    }

    /// Create an owned [`IoBinding`] for repeated scoring with this session.
    ///
    /// The binding does not borrow the session; pass it back to
    /// [`IoBinding::run`] together with the session.
    ///
    /// # Returns
    ///
    /// Empty [`IoBinding`] (bind inputs/outputs, then `run`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
    /// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
    /// let env = PmmlEnv::new();
    /// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
    /// let binding = sess.io_binding();
    /// assert!(binding.get_outputs().is_empty());
    /// ```
    pub fn io_binding(&self) -> IoBinding {
        IoBinding::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::Value;
    use crate::base::{DataType, OpType};
    use std::collections::HashMap;

    #[test]
    fn session_iris_tree() {
        let xml = include_bytes!("../../../../bench/pmml/DecisionTreeIris.pmml");
        let env = PmmlEnv::new();
        let opts = SessionOptions::default();
        let sess = Session::from_bytes(&env, xml, opts).unwrap();
        let mut input = HashMap::new();
        input.insert("Petal.Length".to_string(), Value::Continuous(1.4)); // setosa
        input.insert("Petal.Width".to_string(), Value::Continuous(0.2));
        let out = sess
            .run(&input as &dyn crate::session::batch::Batch)
            .unwrap()
            .into_single()
            .unwrap();
        // Predicted should be setosa
        let pred = out.get("predictedValue").unwrap();
        match pred {
            Value::Discrete(sid) => {
                // SymbolId for setosa should be interned; we check not missing
                assert_ne!(sid.0, u32::MAX);
            }
            _ => panic!("expected discrete"),
        }
    }

    #[test]
    fn session_iris_virginica() {
        let xml = include_bytes!("../../../../bench/pmml/DecisionTreeIris.pmml");
        let env = PmmlEnv::new();
        let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
        let mut input = HashMap::new();
        input.insert("Petal.Length".to_string(), Value::Continuous(6.0));
        input.insert("Petal.Width".to_string(), Value::Continuous(2.0));
        let out = sess
            .run(&input as &dyn crate::session::batch::Batch)
            .unwrap()
            .into_single()
            .unwrap();
        assert!(out.contains_key("predictedValue"));
    }

    fn iris_session() -> Session {
        let xml = include_bytes!("../../../../bench/pmml/DecisionTreeIris.pmml");
        let env = PmmlEnv::new();
        Session::from_bytes(&env, xml, SessionOptions::default()).unwrap()
    }

    fn iris_row() -> HashMap<String, Value> {
        let mut input = HashMap::new();
        input.insert("Petal.Length".to_string(), Value::Continuous(1.4));
        input.insert("Petal.Width".to_string(), Value::Continuous(0.2));
        input
    }

    #[test]
    fn session_metadata_iris_inputs_exactly_active_fields() {
        let sess = iris_session();
        let inputs = sess.inputs();
        let names: Vec<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
        // Species is the target, not an input; order follows the MiningSchema.
        assert_eq!(names, vec!["Petal.Length", "Petal.Width"]);
        for info in sess.inputs() {
            assert_eq!(info.data_type, DataType::Double);
            assert_eq!(info.op_type, OpType::Continuous);
        }

        let meta = sess.model_metadata();
        assert_eq!(meta.model_type, "TreeModel");
        assert_eq!(meta.pmml_version, "4.4");
        assert_eq!(meta.producer, "pmmlruntime");

        // Declared outputs are the three probability fields (double/continuous).
        let declared_outputs = sess.outputs();
        let out_names: Vec<&str> = declared_outputs.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(
            out_names,
            vec![
                "probability(setosa)",
                "probability(versicolor)",
                "probability(virginica)"
            ]
        );
        assert!(sess
            .outputs()
            .iter()
            .all(|o| o.data_type == DataType::Double && o.op_type == OpType::Continuous));
    }

    #[test]
    fn session_inputs_exclude_derived_fields() {
        let xml = include_bytes!("../../../../bench/pmml/TransformationDictionaryTest.pmml");
        let env = PmmlEnv::new();
        let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
        let inputs = sess.inputs();
        let names: Vec<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["Modifier", "StartTime", "State", "Value", "Exponent"]
        );
        for derived in ["Shift", "Group", "Power", "SimpleTable", "ComplexTable"] {
            assert!(
                !names.contains(&derived),
                "derived field {derived} must not be an input"
            );
        }
    }

    #[test]
    fn session_outputs_predicted_value_uses_target_datatype() {
        // No OutputField dataType declared: predictedValue takes the
        // categorical string target field's datatype.
        let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="Species" dataType="string" optype="categorical"/><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="Species" usageType="target"/><MiningField name="x"/></MiningSchema><Output><OutputField name="predictedValue" feature="predictedValue"/></Output><Node score="setosa"><True/></Node></TreeModel></PMML>"#;
        let env = PmmlEnv::new();
        let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
        let outs = sess.outputs();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].name, "predictedValue");
        assert_eq!(outs[0].data_type, DataType::String);
        assert_eq!(outs[0].op_type, OpType::Categorical);
    }

    #[test]
    fn session_run_with_filters_single_output() {
        let sess = iris_session();
        let input = iris_row();
        let out = sess
            .run_with(
                &input as &dyn crate::session::batch::Batch,
                Some(&["predictedValue"]),
                &RunOptions::default(),
            )
            .unwrap()
            .into_single()
            .unwrap();
        assert_eq!(out.len(), 1);
        assert!(matches!(
            out.get("predictedValue"),
            Some(Value::Discrete(_))
        ));

        // None = all outputs (row carries more than the filtered one).
        let all = sess
            .run(&input as &dyn crate::session::batch::Batch)
            .unwrap()
            .into_single()
            .unwrap();
        assert!(all.len() > 1);
    }

    #[test]
    fn session_run_with_unknown_output_errors() {
        let sess = iris_session();
        let input = iris_row();
        let err = sess
            .run_with(
                &input as &dyn crate::session::batch::Batch,
                Some(&["nope"]),
                &RunOptions::default(),
            )
            .unwrap_err();
        assert!(matches!(err, PmmlError::InvalidValue(_)), "{err:?}");
        assert!(err.to_string().contains("nope"), "{err}");

        // Empty batch: validation falls back to declared outputs.
        let empty: Vec<HashMap<String, Value>> = Vec::new();
        let err = sess
            .run_with(
                &empty as &dyn crate::session::batch::Batch,
                Some(&["nope"]),
                &RunOptions::default(),
            )
            .unwrap_err();
        assert!(err.to_string().contains("nope"), "{err}");
    }

    #[test]
    fn session_run_with_columnar_batch_filters() {
        use arrow::array::Float64Array;
        use arrow::datatypes::{DataType as ArrowDataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let sess = iris_session();
        let schema = Arc::new(Schema::new(vec![
            Field::new("Petal.Length", ArrowDataType::Float64, true),
            Field::new("Petal.Width", ArrowDataType::Float64, true),
        ]));
        let rb = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(vec![1.4, 6.0])) as _,
                Arc::new(Float64Array::from(vec![0.2, 2.0])) as _,
            ],
        )
        .unwrap();
        let rows = sess
            .run_with(
                &rb as &dyn crate::session::batch::Batch,
                Some(&["predictedValue"]),
                &RunOptions::default(),
            )
            .unwrap()
            .into_rows();
        assert_eq!(rows.len(), 2);
        assert!(rows
            .iter()
            .all(|r| r.len() == 1 && r.contains_key("predictedValue")));
    }

    #[test]
    fn session_unknown_provider_rejected() {
        let xml = include_bytes!("../../../../bench/pmml/DecisionTreeIris.pmml");
        let env = PmmlEnv::new();
        let opts = SessionOptions::default().provider("CUDA");
        // `Session` is not `Debug`, so match instead of `unwrap_err`.
        let err = match Session::from_bytes(&env, xml, opts) {
            Ok(_) => panic!("unknown provider must be rejected"),
            Err(e) => e,
        };
        assert!(matches!(err, PmmlError::InvalidValue(_)), "{err:?}");
        assert!(err.to_string().contains("CUDA"), "{err}");
        assert!(err.to_string().contains("available: CPU"), "{err}");
    }

    #[test]
    fn session_threads_builder_stored_and_scores() {
        let xml = include_bytes!("../../../../bench/pmml/DecisionTreeIris.pmml");
        let env = PmmlEnv::new();
        let opts = SessionOptions::default()
            .intra_op_num_threads(1)
            .inter_op_num_threads(4)
            .config_entry("k", "v");
        let sess = Session::from_bytes(&env, xml, opts).unwrap();
        assert_eq!(sess.options.intra_op_num_threads, 1);
        assert_eq!(sess.options.inter_op_num_threads, 4);
        assert_eq!(
            sess.options.config_entries.get("k").map(String::as_str),
            Some("v")
        );
        // Single-thread pool path still scores correctly.
        let out = sess
            .run(&iris_row() as &dyn crate::session::batch::Batch)
            .unwrap()
            .into_single()
            .unwrap();
        assert!(matches!(
            out.get("predictedValue"),
            Some(Value::Discrete(_))
        ));
    }

    #[test]
    fn session_symbol_name_roundtrip_via_string_to_value() {
        let sess = iris_session();
        let v = sess.string_to_value("Species", "setosa");
        let Value::Discrete(sid) = v else {
            panic!("expected Discrete for categorical Species, got {v:?}");
        };
        assert_eq!(sess.symbol_name(sid), Some("setosa"));
        assert_eq!(sess.symbol_name(SymbolId(u32::MAX)), None);
    }
}
