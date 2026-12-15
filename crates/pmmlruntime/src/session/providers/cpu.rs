//! `CpuProvider` — single CPU execution provider (auto serial / rayon).

use super::ExecutionProvider;
use crate::base::{Result, Value};
use crate::ir::{Ir, ModelIr};
use crate::session::batch::{Batch, BatchCtx, BatchResult};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Unified CPU execution provider — auto-chooses serial vs `rayon` sharding.
///
/// For `n < 256` or `n < num_threads*4` it runs serially (same as old `CpuSerial`);
/// otherwise it shards via `rayon::par_chunks(chunk_size)` where `chunk_size = 256.max(n / num_threads)`.
///
/// Each thread gets its own `&mut [Value]` slice via `with_value_buffer` and `Arc<Ir>` is `Send+Sync`.
///
/// # Performance
///
/// ~402 ns per row single, ~61 ns/row at 100k Arrow rows. Small batches avoid `rayon` overhead.
///
/// # Examples
///
/// ```
/// use pmmlruntime::session::providers::{CpuProvider, ExecutionProvider};
/// let p = CpuProvider::new();
/// assert_eq!(p.name(), "CPU");
/// ```
pub struct CpuProvider {
    cached_map: OnceLock<HashMap<String, crate::base::FieldId>>,
    /// Optional per-session intra-op thread pool (`SessionOptions::intra_op_num_threads`).
    ///
    /// `Some(pool)` — `eval_batch` runs via `pool.install(..)`; `None` — the
    /// global `rayon` pool is used (existing behaviour).
    thread_pool: Option<rayon::ThreadPool>,
}

impl CpuProvider {
    /// Create a new CPU provider (no allocation until first `eval_row` for `MiningModel`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::providers::{CpuProvider, ExecutionProvider};
    /// let p = CpuProvider::new();
    /// assert_eq!(p.name(), "CPU");
    /// ```
    pub fn new() -> Self {
        Self {
            cached_map: OnceLock::new(),
            thread_pool: None,
        }
    }

    /// Create a CPU provider backed by a per-session thread pool of `n` threads.
    ///
    /// `n == 0` is equivalent to [`new`](Self::new) (global pool); `n == 1` builds a
    /// single-thread pool. Wired from `SessionOptions::intra_op_num_threads` in
    /// `Session::from_ir`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::base::PmmlError::InvalidValue`] if the thread pool cannot be built.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::providers::CpuProvider;
    /// let p = CpuProvider::with_num_threads(1).unwrap();
    /// assert_eq!(p.thread_pool_num_threads(), Some(1));
    /// let p = CpuProvider::with_num_threads(0).unwrap();
    /// assert_eq!(p.thread_pool_num_threads(), None);
    /// ```
    pub fn with_num_threads(n: usize) -> Result<Self> {
        if n == 0 {
            return Ok(Self::new());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map_err(|e| {
                crate::base::error::PmmlError::InvalidValue(format!(
                    "failed to build intra-op thread pool with {n} threads: {e}"
                ))
            })?;
        Ok(Self {
            cached_map: OnceLock::new(),
            thread_pool: Some(pool),
        })
    }

    /// Create a CPU provider backed by an existing thread pool.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::providers::CpuProvider;
    /// let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    /// let p = CpuProvider::with_thread_pool(pool);
    /// assert_eq!(p.thread_pool_num_threads(), Some(2));
    /// ```
    pub fn with_thread_pool(thread_pool: rayon::ThreadPool) -> Self {
        Self {
            cached_map: OnceLock::new(),
            thread_pool: Some(thread_pool),
        }
    }

    /// Number of threads in the per-session pool, or `None` for the global pool.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::providers::{CpuProvider, ExecutionProvider};
    /// let p = CpuProvider::new();
    /// assert_eq!(p.thread_pool_num_threads(), None);
    /// assert_eq!(p.name(), "CPU");
    /// ```
    pub fn thread_pool_num_threads(&self) -> Option<usize> {
        self.thread_pool
            .as_ref()
            .map(rayon::ThreadPool::current_num_threads)
    }
    /// Get or initialize the cached `name -> FieldId` map from `Ir.field_names`.
    fn get_or_init_map<'a>(&'a self, ir: &Ir) -> &'a HashMap<String, crate::base::FieldId> {
        self.cached_map.get_or_init(|| {
            let mut m = HashMap::new();
            for (fid, name) in &ir.field_names {
                m.insert(name.clone(), *fid);
            }
            m
        })
    }

    /// Evaluate a single row, returning `(predicted, class probabilities)`.
    ///
    /// Probabilities are keyed by category `SymbolId` and come from the
    /// with-probs evaluators for `Tree` (leaf `ScoreDistribution`s),
    /// `Regression` (multi-table category scores), `Mining` (final-segment /
    /// combined distribution per `multipleModelMethod`), and
    /// `GeneralRegression` (softmax). All other model families produce an
    /// empty map — downstream `probability` outputs then resolve to `Missing`.
    fn eval_row_with_probs(
        &self,
        ir: &Ir,
        values: &mut [Value],
    ) -> Result<(Value, HashMap<crate::base::SymbolId, f64>)> {
        if !ir.symbol_names.is_empty() {
            crate::engine::transform::vm::vm_set_symbol_map(ir.symbol_names.clone());
        }
        if !ir.derived_fields.is_empty() {
            crate::engine::eval_derived_fields(&ir.derived_fields, values)
                .map_err(crate::base::error::PmmlError::InvalidValue)?;
        }
        let result = match &ir.model {
            ModelIr::Tree(tree) => {
                crate::engine::models::tree::evaluate_tree_with_probs(tree, values)
            }
            ModelIr::Regression(reg) => {
                crate::engine::models::regression::evaluate_regression_with_probs(reg, values)
            }
            ModelIr::Mining(mining) => {
                let name_to_id = self.get_or_init_map(ir);
                crate::engine::models::evaluate_mining_with_probs(
                    mining,
                    values,
                    &ir.field_names,
                    &ir.symbol_names,
                    name_to_id,
                )
            }
            ModelIr::Scorecard(sc) => (
                crate::engine::models::evaluate_scorecard(sc, values),
                HashMap::new(),
            ),
            ModelIr::Clustering(cl) => (
                crate::engine::models::evaluate_clustering(cl, values),
                HashMap::new(),
            ),
            ModelIr::NaiveBayes(nb) => (
                crate::engine::models::evaluate_naive_bayes(nb, values),
                HashMap::new(),
            ),
            ModelIr::NearestNeighbor(nn) => (
                crate::engine::models::evaluate_nearest_neighbor(
                    nn,
                    values,
                    Some(&ir.field_names),
                    Some(&ir.symbol_names),
                ),
                HashMap::new(),
            ),
            ModelIr::SupportVectorMachine(svm) => (
                crate::engine::models::evaluate_support_vector_machine(svm, values),
                HashMap::new(),
            ),
            ModelIr::GeneralRegression(gr) => {
                let name_to_id = self.get_or_init_map(ir);
                let (pred, probs_str) =
                    crate::engine::models::evaluate_general_regression_with_probs(
                        gr,
                        values,
                        &ir.field_names,
                        &ir.symbol_names,
                        name_to_id,
                    );
                let mut probs = HashMap::with_capacity(probs_str.len());
                for (name, p) in probs_str {
                    if let Some((sid, _)) = ir
                        .symbol_names
                        .iter()
                        .find(|(_, s)| s.as_str() == name.as_str())
                    {
                        probs.insert(*sid, p);
                    }
                }
                (pred, probs)
            }
            ModelIr::NeuralNetwork(nn) => (
                crate::engine::models::evaluate_neural_network(nn, values),
                HashMap::new(),
            ),
            ModelIr::Association(a) => (
                crate::engine::models::evaluate_association(a, values),
                HashMap::new(),
            ),
            ModelIr::RuleSet(r) => (
                crate::engine::models::evaluate_rule_set(r, values),
                HashMap::new(),
            ),
            ModelIr::AnomalyDetection(ad) => (
                crate::engine::models::evaluate_anomaly_detection(ad, values),
                HashMap::new(),
            ),
            ModelIr::Baseline(b) => (
                crate::engine::models::evaluate_baseline(b, values),
                HashMap::new(),
            ),
            ModelIr::GaussianProcess(gp) => (
                crate::engine::models::evaluate_gaussian_process(gp, values),
                HashMap::new(),
            ),
            ModelIr::Text(t) => (
                crate::engine::models::evaluate_text(t, values, Some(&ir.symbol_names)),
                HashMap::new(),
            ),
            ModelIr::TimeSeries(ts) => (
                crate::engine::models::evaluate_time_series(ts, values),
                HashMap::new(),
            ),
            ModelIr::Sequence(s) => (
                crate::engine::models::evaluate_sequence(s, values),
                HashMap::new(),
            ),
            ModelIr::BayesianNetwork(bn) => (
                crate::engine::models::evaluate_bayesian_network(bn, values),
                HashMap::new(),
            ),
        };
        Ok(result)
    }
}

impl Default for CpuProvider {
    fn default() -> Self {
        Self::new()
    }
}

/// Body of `ExecutionProvider::eval_batch`: serial for small batches,
/// `rayon`-sharded otherwise.
///
/// Called by `eval_batch` directly (global pool) or via
/// `ThreadPool::install` (per-session pool). Free function so the single
/// `ExecutionProvider` impl block stays contiguous.
fn eval_batch_impl(
    provider: &CpuProvider,
    ir: &Ir,
    batch: &dyn Batch,
    ctx: &BatchCtx,
) -> Result<BatchResult> {
    use crate::base::field::ResultFeature;
    use crate::session::batch::BatchResult;
    if batch.is_empty() {
        return Ok(BatchResult::Rows(Vec::new()));
    }
    let needed = ctx.max_field_id.max(ir.num_fields() + 4);
    let n = batch.len();
    let num_threads = rayon::current_num_threads().max(1);
    if n < 256 || n < num_threads * 4 {
        let mut results = Vec::with_capacity(n);
        for row_idx in 0..n {
            let out = crate::session::with_value_buffer(
                needed,
                |values| -> Result<HashMap<String, Value>> {
                    batch.materialize_row(row_idx, values, ctx)?;
                    if let ModelIr::GeneralRegression(gr) = &ir.model {
                        let (predicted, probs) =
                            crate::engine::models::evaluate_general_regression_with_probs(
                                gr,
                                &values[..needed],
                                &ir.field_names,
                                &ir.symbol_names,
                                ctx.name_to_id_std,
                            );
                        let mut output = HashMap::with_capacity(ctx.output_fields.len().max(1) + 2);
                        for of in ctx.output_fields {
                            match of.feature {
                                ResultFeature::Probability => {
                                    if let Some(cat_sid) = of.value {
                                        if let Some(cat_str) = ctx
                                            .symbol_names_vec
                                            .get(cat_sid.0 as usize)
                                            .filter(|s| !s.is_empty())
                                        {
                                            if let Some(p) = probs.get(cat_str) {
                                                output
                                                    .insert(of.name.clone(), Value::Continuous(*p));
                                                continue;
                                            }
                                        }
                                    }
                                    output.insert(of.name.clone(), Value::Missing);
                                }
                                _ => {
                                    output.insert(of.name.clone(), predicted);
                                }
                            }
                        }
                        if output.is_empty() {
                            output.insert("predictedValue".to_string(), predicted);
                        }
                        let mut final_out = output;
                        if let Some(tname) = ctx.target_name {
                            final_out.entry(tname.clone()).or_insert(predicted);
                        }
                        final_out
                            .entry("predictedValue".to_string())
                            .or_insert(predicted);
                        for (k, v) in &probs {
                            final_out.entry(k.clone()).or_insert(Value::Continuous(*v));
                            let prob_name = format!("Probability_{}", k);
                            final_out.entry(prob_name).or_insert(Value::Continuous(*v));
                        }
                        Ok(final_out)
                    } else {
                        // Probabilities come from the with-probs evaluators
                        // (Tree leaf distributions, Regression category
                        // scores, Mining final-segment/combined distribution).
                        // Models without a distribution yield Missing
                        // probability outputs — never a 0.0 placeholder.
                        // Inline construction (rather than
                        // `build_output_with_context`) preserves the existing
                        // row keys exactly: predictedValue/target aliases as
                        // below, every non-probability feature = predicted.
                        let (predicted, probs) = provider.eval_row_with_probs(ir, values)?;
                        let mut output = HashMap::with_capacity(ctx.output_fields.len().max(1) + 2);
                        if ctx.output_fields.is_empty() {
                            output.insert("predictedValue".to_string(), predicted);
                        } else {
                            for of in ctx.output_fields {
                                match of.feature {
                                    ResultFeature::Probability => {
                                        let p = of.value.and_then(|sid| probs.get(&sid));
                                        output.insert(
                                            of.name.clone(),
                                            p.map_or(Value::Missing, |p| Value::Continuous(*p)),
                                        );
                                    }
                                    _ => {
                                        output.insert(of.name.clone(), predicted);
                                    }
                                }
                            }
                        }
                        let mut final_out = output;
                        if let Some(tname) = ctx.target_name {
                            final_out.entry(tname.clone()).or_insert(predicted);
                        }
                        final_out
                            .entry("predictedValue".to_string())
                            .or_insert(predicted);
                        Ok(final_out)
                    }
                },
            )?;
            results.push(out);
        }
        return Ok(BatchResult::Rows(results));
    }
    use rayon::prelude::*;
    let chunk_size = 256.max(n / num_threads);
    let indices: Vec<usize> = (0..n).collect();
    let chunk_results: Result<Vec<Vec<HashMap<String, Value>>>> = indices
        .par_chunks(chunk_size)
        .map(|chunk| -> Result<Vec<HashMap<String, Value>>> {
            let mut local = Vec::with_capacity(chunk.len());
            for &row_idx in chunk {
                let out = crate::session::with_value_buffer(
                    needed,
                    |values| -> Result<HashMap<String, Value>> {
                        batch.materialize_row(row_idx, values, ctx)?;
                        if let ModelIr::GeneralRegression(gr) = &ir.model {
                            let (predicted, probs) =
                                crate::engine::models::evaluate_general_regression_with_probs(
                                    gr,
                                    &values[..needed],
                                    &ir.field_names,
                                    &ir.symbol_names,
                                    ctx.name_to_id_std,
                                );
                            let mut output =
                                HashMap::with_capacity(ctx.output_fields.len().max(1) + 2);
                            for of in ctx.output_fields {
                                match of.feature {
                                    ResultFeature::Probability => {
                                        if let Some(cat_sid) = of.value {
                                            if let Some(cat_str) = ctx
                                                .symbol_names_vec
                                                .get(cat_sid.0 as usize)
                                                .filter(|s| !s.is_empty())
                                            {
                                                if let Some(p) = probs.get(cat_str) {
                                                    output.insert(
                                                        of.name.clone(),
                                                        Value::Continuous(*p),
                                                    );
                                                    continue;
                                                }
                                            }
                                        }
                                        output.insert(of.name.clone(), Value::Missing);
                                    }
                                    _ => {
                                        output.insert(of.name.clone(), predicted);
                                    }
                                }
                            }
                            if output.is_empty() {
                                output.insert("predictedValue".to_string(), predicted);
                            }
                            let mut final_out = output;
                            if let Some(tname) = ctx.target_name {
                                final_out.entry(tname.clone()).or_insert(predicted);
                            }
                            final_out
                                .entry("predictedValue".to_string())
                                .or_insert(predicted);
                            for (k, v) in &probs {
                                final_out.entry(k.clone()).or_insert(Value::Continuous(*v));
                                let prob_name = format!("Probability_{}", k);
                                final_out.entry(prob_name).or_insert(Value::Continuous(*v));
                            }
                            Ok(final_out)
                        } else {
                            // See the serial branch: with-probs evaluation,
                            // Missing (never 0.0) for absent probabilities,
                            // existing predictedValue/target aliases preserved.
                            let (predicted, probs) = provider.eval_row_with_probs(ir, values)?;
                            let mut output =
                                HashMap::with_capacity(ctx.output_fields.len().max(1) + 2);
                            if ctx.output_fields.is_empty() {
                                output.insert("predictedValue".to_string(), predicted);
                            } else {
                                for of in ctx.output_fields {
                                    match of.feature {
                                        ResultFeature::Probability => {
                                            let p = of.value.and_then(|sid| probs.get(&sid));
                                            output.insert(
                                                of.name.clone(),
                                                p.map_or(Value::Missing, |p| Value::Continuous(*p)),
                                            );
                                        }
                                        _ => {
                                            output.insert(of.name.clone(), predicted);
                                        }
                                    }
                                }
                            }
                            let mut final_out = output;
                            if let Some(tname) = ctx.target_name {
                                final_out.entry(tname.clone()).or_insert(predicted);
                            }
                            final_out
                                .entry("predictedValue".to_string())
                                .or_insert(predicted);
                            Ok(final_out)
                        }
                    },
                )?;
                local.push(out);
            }
            Ok(local)
        })
        .collect();
    let results = chunk_results?.into_iter().flatten().collect();
    Ok(BatchResult::Rows(results))
}

impl ExecutionProvider for CpuProvider {
    fn name(&self) -> &str {
        "CPU"
    }

    /// Evaluate a batch with auto serial / parallel sharding.
    ///
    /// For `n < 256` or `n < num_threads*4` it runs serially; otherwise `par_chunks(chunk_size)`.
    /// Runs inside the per-session pool when one is configured
    /// (`SessionOptions::intra_op_num_threads > 0`), else on the global pool.
    fn eval_batch(&self, ir: &Ir, batch: &dyn Batch, ctx: &BatchCtx) -> Result<BatchResult> {
        if let Some(pool) = &self.thread_pool {
            return pool.install(|| eval_batch_impl(self, ir, batch, ctx));
        }
        eval_batch_impl(self, ir, batch, ctx)
    }

    /// Evaluate a single row.
    fn eval_row(&self, ir: &Ir, values: &mut [Value]) -> Result<Value> {
        Ok(self.eval_row_with_probs(ir, values)?.0)
    }
}

impl CpuProvider {
    /// Evaluate a batch in parallel, chunked at 1024 rows (or `num_cpus` sharded).
    ///
    /// Provided for direct use; `Session::run_batch` is the public API.
    #[allow(dead_code)]
    pub fn evaluate_batch_parallel(
        &self,
        ir: &Ir,
        batch_values: &mut [Vec<Value>],
    ) -> Result<Vec<Value>> {
        use rayon::prelude::*;
        batch_values
            .par_iter_mut()
            .map(|values| self.evaluate(ir, values))
            .collect()
    }
}
