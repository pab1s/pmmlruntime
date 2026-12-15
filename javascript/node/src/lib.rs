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
//! Phase-1 core contract: metadata via `Session::inputs()` /
//! `Session::outputs()`, discrete resolution via `Session::symbol_name`,
//! output filtering via `Session::run_with`, and JS execution providers
//! forwarded into core `SessionOptions.providers` (the native build's
//! only provider is the core CPU provider, for both `cpu` and `wasm`).

use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::collections::{HashMap, HashSet};

use pmmlruntime::base::{SymbolId, Value};
use pmmlruntime::session::batch::Batch;
use pmmlruntime::session::{PmmlEnv, RunOptions, Session, SessionOptions};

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
/// Validated providers forward into core `SessionOptions.providers` at
/// session construction (`build_session`).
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

fn build_session(
    env: &PmmlEnv,
    path_or_bytes: PathOrBytes,
    providers: &[String],
) -> napi::Result<Session> {
    // JS `cpu`/`wasm` both execute on the core CPU provider in this build.
    let mut opts = SessionOptions::default();
    if !providers.is_empty() {
        opts.providers = vec!["CPU".to_string()];
    }
    match path_or_bytes {
        // `Buffer` is a `Uint8Array` subclass; plain `Uint8Array` lands in C.
        Either3::A(path) => Session::from_file(env, &path, opts).map_err(|e| err(e.to_string())),
        Either3::B(bytes) => Session::from_bytes(env, &bytes, opts).map_err(|e| err(e.to_string())),
        Either3::C(bytes) => {
            Session::from_bytes(env, bytes.as_ref(), opts).map_err(|e| err(e.to_string()))
        }
    }
}

/// Active input fields via the Phase-1 core contract (`Session::inputs`):
/// ordered active fields, derived fields excluded.
fn input_infos(sess: &Session) -> Vec<(String, String, String)> {
    sess.inputs()
        .iter()
        .map(|info| {
            (
                info.name.clone(),
                info.data_type.as_str().to_string(),
                info.op_type.as_str().to_string(),
            )
        })
        .collect()
}

/// Declared outputs via `Session::outputs()`, plus a synthesized
/// `predictedValue` when the model declares no such field (the session
/// always returns one).
fn output_infos(sess: &Session) -> Vec<(String, String, String)> {
    let mut out: Vec<(String, String, String)> = sess
        .outputs()
        .iter()
        .map(|info| {
            (
                info.name.clone(),
                info.data_type.as_str().to_string(),
                info.op_type.as_str().to_string(),
            )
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
        Value::Discrete(SymbolId(id)) => serde_json::Value::String(
            sess.symbol_name(SymbolId(id))
                .map_or_else(|| format!("Symbol({id})"), ToOwned::to_owned),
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
    // Validated `executionProviders`; enforced (=error on unknown) and
    // forwarded into core `SessionOptions.providers` at construction.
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
        let sess = build_session(&env, path_or_bytes, &providers)?;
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
    /// objects. `outputNames`, when given, filters the returned keys in
    /// the core (`Session::run_with`).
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
        let output_refs: Option<Vec<&str>> = wanted
            .as_ref()
            .map(|set| set.iter().map(String::as_str).collect());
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
            .run_with(
                &batch as &dyn Batch,
                output_refs.as_deref(),
                &RunOptions::default(),
            )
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
