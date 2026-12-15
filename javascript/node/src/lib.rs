//! pmmlruntime-node — `NAPI` `InferenceSession` over `pmmlruntime::Session`.
//!
//! Typed JS values both ways: `string | number | boolean | null` in
//! (`number` → `Continuous`, `string` → `Session::string_to_value`,
//! `boolean` → `Continuous(1/0)`, `null`/absent → `Missing`) and back out
//! (`Continuous` → `number` as-is, `Discrete` → its symbol string,
//! `Missing` → `null`). `run` accepts one row object or an array of row
//! objects (batch) plus an optional `outputNames` filter.
//!
//! Ownership: `PmmlEnv` is kept inside the struct (`_env`) so the `Session`'s
//! `Arc<Ir>` stays alive for the addon's lifetime (same pattern as
//! `python/_native` and `java/native`).
//!
//! INTEGRATION-TODO(phase1 core contract): metadata helpers below read
//! `session.ir.*` and the output filter is applied post-run. Once the frozen
//! core contract lands, repoint to `Session::inputs()` /
//! `Session::outputs()` / `Session::symbol_name(SymbolId)` and
//! `Session::run_with(batch, output_names, &RunOptions)`; the JS surface
//! (`getInputs`/`getOutputs`/`inputNames`/`outputNames`/`run`) must not
//! change shape when that happens.

use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::collections::{HashMap, HashSet};

use pmmlruntime::base::{SymbolId, Value};
use pmmlruntime::session::batch::Batch;
use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};

#[napi]
#[must_use]
pub fn hello() -> String {
    "pmml-runtime".to_string()
}

/// Execution providers accepted in `SessionOptions.executionProviders`.
const KNOWN_PROVIDERS: [&str; 2] = ["cpu", "wasm"];

fn err(reason: impl Into<String>) -> napi::Error {
    napi::Error::from_reason(reason.into())
}

/// Validate a `SessionOptions` JS value and extract `executionProviders`.
///
/// Only `executionProviders` is recognized today; unknown providers are an
/// error (never silently ignored), matching the core contract rule (§3.2).
/// INTEGRATION-TODO(phase1): forward validated providers into the new core
/// `SessionOptions.providers` field once it exists.
fn parse_providers(options: Option<&serde_json::Value>) -> napi::Result<Vec<String>> {
    let Some(options) = options.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let obj = options
        .as_object()
        .ok_or_else(|| err("SessionOptions must be an object"))?;
    let Some(providers) = obj.get("executionProviders").filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let arr = providers
        .as_array()
        .ok_or_else(|| err("SessionOptions.executionProviders must be an array of strings"))?;
    let mut out = Vec::with_capacity(arr.len());
    for p in arr {
        let p = p
            .as_str()
            .ok_or_else(|| err("SessionOptions.executionProviders entries must be strings"))?;
        let normalized = p.to_ascii_lowercase();
        if !KNOWN_PROVIDERS.contains(&normalized.as_str()) {
            return Err(err(format!(
                "unsupported execution provider '{p}' (available: cpu, wasm)"
            )));
        }
        out.push(normalized);
    }
    Ok(out)
}

type PathOrBytes = Either3<String, Buffer, Uint8Array>;

fn build_session(env: &PmmlEnv, path_or_bytes: PathOrBytes) -> napi::Result<Session> {
    match path_or_bytes {
        // `Buffer` is a `Uint8Array` subclass; plain `Uint8Array` lands in C.
        Either3::A(path) => Session::from_file(env, &path, SessionOptions::default())
            .map_err(|e| err(e.to_string())),
        Either3::B(bytes) => Session::from_bytes(env, &bytes, SessionOptions::default())
            .map_err(|e| err(e.to_string())),
        Either3::C(bytes) => Session::from_bytes(env, bytes.as_ref(), SessionOptions::default())
            .map_err(|e| err(e.to_string())),
    }
}

/// Active input fields, in `MiningSchema` order. INTEGRATION-TODO(phase1):
/// replace with `Session::inputs()`.
fn input_infos(sess: &Session) -> Vec<(String, String, String)> {
    let active: Vec<pmmlruntime::base::FieldId> = match &sess.ir.model {
        pmmlruntime::ir::ModelIr::Tree(t) => t.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Regression(r) => r.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Mining(m) => m.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Scorecard(s) => s.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Clustering(c) => c.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::NaiveBayes(n) => n.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::NearestNeighbor(n) => n.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::SupportVectorMachine(s) => s.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::GeneralRegression(g) => g.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Association(a) => a.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::RuleSet(r) => r.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::NeuralNetwork(n) => n.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::AnomalyDetection(a) => a.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Baseline(b) => b.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::GaussianProcess(g) => g.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Text(t) => t.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::TimeSeries(t) => t.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::Sequence(s) => s.mining_schema.active_fields.clone(),
        pmmlruntime::ir::ModelIr::BayesianNetwork(b) => b.mining_schema.active_fields.clone(),
    };
    active
        .iter()
        .map(|fid| {
            let name = sess.ir.field_names.get(fid).cloned().unwrap_or_default();
            let meta = sess.ir.data_dictionary.iter().find(|m| &m.field_id == fid);
            let ty = meta.map_or_else(
                || "unknown".to_string(),
                |m| m.data_type.as_str().to_string(),
            );
            let op = meta.map_or_else(|| "unknown".to_string(), |m| m.op_type.as_str().to_string());
            (name, ty, op)
        })
        .collect()
}

/// Declared outputs plus a synthesized `predictedValue` when the model
/// declares no such field (the session always returns one; see
/// INTEGRATION-TODO on `Session::outputs()` above).
fn output_infos(sess: &Session) -> Vec<(String, String, String)> {
    let outs: Vec<pmmlruntime::ir::OutputFieldIr> = match &sess.ir.model {
        pmmlruntime::ir::ModelIr::Tree(t) => t.output.clone(),
        pmmlruntime::ir::ModelIr::Regression(r) => r.output.clone(),
        pmmlruntime::ir::ModelIr::Mining(m) => m.output.clone(),
        pmmlruntime::ir::ModelIr::Scorecard(s) => s.output.clone(),
        pmmlruntime::ir::ModelIr::Clustering(c) => c.output.clone(),
        pmmlruntime::ir::ModelIr::NaiveBayes(n) => n.output.clone(),
        pmmlruntime::ir::ModelIr::NearestNeighbor(n) => n.output.clone(),
        pmmlruntime::ir::ModelIr::SupportVectorMachine(s) => s.output.clone(),
        pmmlruntime::ir::ModelIr::GeneralRegression(g) => g.output.clone(),
        pmmlruntime::ir::ModelIr::Association(a) => a.output.clone(),
        pmmlruntime::ir::ModelIr::RuleSet(r) => r.output.clone(),
        pmmlruntime::ir::ModelIr::NeuralNetwork(n) => n.output.clone(),
        pmmlruntime::ir::ModelIr::AnomalyDetection(a) => a.output.clone(),
        pmmlruntime::ir::ModelIr::Baseline(b) => b.output.clone(),
        pmmlruntime::ir::ModelIr::GaussianProcess(g) => g.output.clone(),
        pmmlruntime::ir::ModelIr::Text(t) => t.output.clone(),
        pmmlruntime::ir::ModelIr::TimeSeries(t) => t.output.clone(),
        pmmlruntime::ir::ModelIr::Sequence(s) => s.output.clone(),
        pmmlruntime::ir::ModelIr::BayesianNetwork(b) => b.output.clone(),
    };
    let mut out: Vec<(String, String, String)> = outs
        .iter()
        .map(|o| {
            let ty = o
                .data_type
                .map_or_else(|| "unknown".to_string(), |d| d.as_str().to_string());
            let op = o
                .op_type
                .map_or_else(|| "unknown".to_string(), |t| t.as_str().to_string());
            (o.name.clone(), ty, op)
        })
        .collect();
    if !out.iter().any(|(name, _, _)| name == "predictedValue") {
        out.push((
            "predictedValue".to_string(),
            "unknown".to_string(),
            "unknown".to_string(),
        ));
    }
    out
}

fn infos_to_js(infos: Vec<(String, String, String)>) -> Vec<HashMap<String, String>> {
    infos
        .into_iter()
        .map(|(name, ty, op_type)| {
            HashMap::from([
                ("name".to_string(), name),
                ("type".to_string(), ty),
                ("opType".to_string(), op_type),
            ])
        })
        .collect()
}

fn js_to_value(sess: &Session, field: &str, v: &serde_json::Value) -> napi::Result<Value> {
    match v {
        serde_json::Value::Null => Ok(Value::Missing),
        serde_json::Value::Bool(b) => Ok(Value::Continuous(if *b { 1.0 } else { 0.0 })),
        serde_json::Value::Number(n) => n
            .as_f64()
            .map(Value::Continuous)
            .ok_or_else(|| err(format!("run: input '{field}' is not a finite number"))),
        serde_json::Value::String(s) => Ok(sess.string_to_value(field, s)),
        _ => Err(err(format!(
            "run: input '{field}' must be string | number | boolean | null"
        ))),
    }
}

fn value_to_js(sess: &Session, v: Value) -> serde_json::Value {
    match v {
        Value::Continuous(f) => serde_json::Number::from_f64(f)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        // INTEGRATION-TODO(phase1): `sess.symbol_name(id)` once it exists.
        Value::Discrete(SymbolId(id)) => serde_json::Value::String(
            sess.ir
                .symbol_names
                .get(&SymbolId(id))
                .cloned()
                .unwrap_or_else(|| format!("Symbol({id})")),
        ),
        Value::Missing => serde_json::Value::Null,
    }
}

fn row_to_js(
    sess: &Session,
    row: HashMap<String, Value>,
    wanted: Option<&HashSet<String>>,
) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    for (k, v) in row {
        if wanted.is_some_and(|w| !w.contains(&k)) {
            continue;
        }
        obj.insert(k, value_to_js(sess, v));
    }
    serde_json::Value::Object(obj)
}

#[napi]
pub struct InferenceSession {
    sess: Session,
    _env: PmmlEnv,
    // Validated `executionProviders`; enforced (=error on unknown) at
    // construction, forwarded to the core once Phase 1 options land.
    _providers: Vec<String>,
}

#[napi]
impl InferenceSession {
    /// Create a session from a PMML file path or in-memory bytes.
    ///
    /// # Errors
    ///
    /// Returns an error when `options.executionProviders` contains an
    /// unsupported provider, or when the model cannot be loaded.
    #[napi(constructor)]
    #[allow(clippy::needless_pass_by_value)] // napi derive owns the JS arguments
    pub fn new(
        #[napi(ts_arg_type = "string | Uint8Array")] path_or_bytes: PathOrBytes,
        #[napi(ts_arg_type = "SessionOptions")] options: Option<serde_json::Value>,
    ) -> napi::Result<Self> {
        let providers = parse_providers(options.as_ref())?;
        let env = PmmlEnv::new();
        let sess = build_session(&env, path_or_bytes)?;
        Ok(Self {
            sess,
            _env: env,
            _providers: providers,
        })
    }

    /// ORT-style factory: `await InferenceSession.create(pathOrBytes, options?)`.
    ///
    /// Synchronous under the hood (napi's `async` feature pulls in tokio,
    /// which is not vendored for this build); `await`ing the returned
    /// session in JS works as-is, and `index.d.ts` types it as a Promise
    /// to match the ORT-JS shape.
    /// INTEGRATION-TODO: enable napi `async` (tokio) feature and make this
    /// `async fn` returning a real Promise once the dep is available.
    ///
    /// # Errors
    ///
    /// Same errors as the constructor.
    #[napi(factory)]
    pub fn create(
        #[napi(ts_arg_type = "string | Uint8Array")] path_or_bytes: PathOrBytes,
        #[napi(ts_arg_type = "SessionOptions")] options: Option<serde_json::Value>,
    ) -> napi::Result<Self> {
        Self::new(path_or_bytes, options)
    }

    /// Score one row object, or a batch when `input` is an array of row
    /// objects. `outputNames`, when given, filters the returned keys
    /// (post-run until `Session::run_with` lands; see module TODO).
    ///
    /// # Errors
    ///
    /// Returns an error when `input` is not an object / array of objects,
    /// when a field value is not `string | number | boolean | null`, or
    /// when scoring itself fails.
    #[napi]
    #[allow(clippy::needless_pass_by_value)] // napi derive owns the JS arguments
    pub fn run(
        &self,
        input: serde_json::Value,
        #[napi(ts_arg_type = "string[]")] output_names: Option<Vec<String>>,
    ) -> napi::Result<serde_json::Value> {
        let wanted: Option<HashSet<String>> = output_names.map(|v| v.into_iter().collect());
        let is_batch = input.is_array();
        let rows_in: Vec<&serde_json::Map<String, serde_json::Value>> = match &input {
            serde_json::Value::Array(arr) => arr
                .iter()
                .map(|row| {
                    row.as_object()
                        .ok_or_else(|| err("run: batch entries must be objects"))
                })
                .collect::<napi::Result<Vec<_>>>()?,
            serde_json::Value::Object(obj) => vec![obj],
            _ => {
                return Err(err("run: input must be an object or an array of objects"));
            }
        };
        let mut batch: Vec<HashMap<String, Value>> = Vec::with_capacity(rows_in.len());
        for row in rows_in {
            let mut map = HashMap::with_capacity(row.len());
            for (field, v) in row {
                map.insert(field.clone(), js_to_value(&self.sess, field, v)?);
            }
            batch.push(map);
        }
        let rows = self
            .sess
            .run(&batch as &dyn Batch)
            .map_err(|e| err(e.to_string()))?
            .into_rows();
        let out: Vec<serde_json::Value> = rows
            .into_iter()
            .map(|row| row_to_js(&self.sess, row, wanted.as_ref()))
            .collect();
        if is_batch {
            Ok(serde_json::Value::Array(out))
        } else {
            out.into_iter()
                .next()
                .ok_or_else(|| err("run: empty result"))
        }
    }

    #[napi]
    #[must_use]
    pub fn get_inputs(&self) -> Vec<HashMap<String, String>> {
        infos_to_js(input_infos(&self.sess))
    }

    #[napi]
    #[must_use]
    pub fn get_outputs(&self) -> Vec<HashMap<String, String>> {
        infos_to_js(output_infos(&self.sess))
    }

    #[napi(getter)]
    #[must_use]
    pub fn input_names(&self) -> Vec<String> {
        input_infos(&self.sess)
            .into_iter()
            .map(|(name, _, _)| name)
            .collect()
    }

    #[napi(getter)]
    #[must_use]
    pub fn output_names(&self) -> Vec<String> {
        output_infos(&self.sess)
            .into_iter()
            .map(|(name, _, _)| name)
            .collect()
    }
}
