//! pmmlruntime-web — `WASM` `InferenceSession` over `pmmlruntime::Session`.
//!
//! `wasm-pack build --target web|bundler`
//!
//! Typed JS values both ways: `string | number | boolean | null` in
//! (`number` → `Continuous`, `string` → `Session::string_to_value`,
//! `boolean` → `Continuous(1/0)`, `null`/`undefined` → `Missing`) and back
//! out (`Continuous` → `number` as-is, `Discrete` → its symbol string,
//! `Missing` → `null`). `run` accepts one row object or an array of row
//! objects (batch) plus an optional `outputNames` filter.
//!
//! WASM has no filesystem, so construction is from in-memory PMML bytes
//! (`Uint8Array`). `InferenceSession.create(bytes, options?)` is the
//! ORT-style static factory; it is synchronous (the `wasm-bindgen-futures`
//! crate does not resolve offline here) — `await`ing it in JS still works.
//! Unknown `executionProviders` entries are an error, never ignored.
//!
//! INTEGRATION-TODO(phase1 core contract): metadata helpers below read
//! `session.ir.*` and the output filter is applied post-run. Once the
//! frozen core contract lands, repoint to `Session::inputs()` /
//! `Session::outputs()` / `Session::symbol_name(SymbolId)` and
//! `Session::run_with(batch, output_names, &RunOptions)`; the JS surface
//! must not change shape when that happens.

use std::collections::{HashMap, HashSet};

use pmmlruntime::base::{SymbolId, Value};
use pmmlruntime::session::batch::Batch;
use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
use wasm_bindgen::prelude::*;

/// Execution providers accepted in `options.executionProviders`.
const KNOWN_PROVIDERS: [&str; 2] = ["cpu", "wasm"];

fn js_err(reason: impl Into<String>) -> JsValue {
    JsValue::from_str(&reason.into())
}

/// Validate `options.executionProviders` (`"cpu"` / `"wasm"` only).
///
/// Returns the normalized (lowercase) provider names; an absent options
/// object or absent field yields an empty list. Unknown providers are an
/// error (never silently ignored), matching the core contract rule (§3.2).
/// INTEGRATION-TODO(phase1): forward validated providers into the new core
/// `SessionOptions.providers` field once it exists.
fn parse_providers(options: Option<&JsValue>) -> Result<Vec<String>, JsValue> {
    let Some(options) = options else {
        return Ok(Vec::new());
    };
    if options.is_null() || options.is_undefined() {
        return Ok(Vec::new());
    }
    let providers = js_sys::Reflect::get(options, &JsValue::from_str("executionProviders"))
        .map_err(|_| js_err("SessionOptions: cannot read executionProviders"))?;
    if providers.is_undefined() || providers.is_null() {
        return Ok(Vec::new());
    }
    if !js_sys::Array::is_array(&providers) {
        return Err(js_err(
            "SessionOptions.executionProviders must be an array of strings",
        ));
    }
    let arr = js_sys::Array::from(&providers);
    let mut out = Vec::with_capacity(arr.length() as usize);
    for p in arr.iter() {
        let p = p
            .as_string()
            .ok_or_else(|| js_err("SessionOptions.executionProviders entries must be strings"))?;
        let normalized = p.to_ascii_lowercase();
        if !KNOWN_PROVIDERS.contains(&normalized.as_str()) {
            return Err(js_err(format!(
                "unsupported execution provider '{p}' (available: cpu, wasm)"
            )));
        }
        out.push(normalized);
    }
    Ok(out)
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
/// INTEGRATION-TODO on `Session::outputs()` in the module docs).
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

fn infos_to_js_array(infos: Vec<(String, String, String)>) -> js_sys::Array {
    let arr = js_sys::Array::new();
    for (name, ty, op_type) in infos {
        arr.push(&info_to_js_object(&name, &ty, &op_type));
    }
    arr
}

fn info_to_js_object(name: &str, ty: &str, op_type: &str) -> js_sys::Object {
    let obj = js_sys::Object::new();
    for (key, value) in [("name", name), ("type", ty), ("opType", op_type)] {
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(key), &JsValue::from_str(value));
    }
    obj
}

fn js_to_value(sess: &Session, field: &str, v: &JsValue) -> Result<Value, JsValue> {
    if v.is_null() || v.is_undefined() {
        return Ok(Value::Missing);
    }
    if let Some(b) = v.as_bool() {
        return Ok(Value::Continuous(if b { 1.0 } else { 0.0 }));
    }
    if let Some(f) = v.as_f64() {
        return Ok(Value::Continuous(f));
    }
    if let Some(s) = v.as_string() {
        return Ok(sess.string_to_value(field, &s));
    }
    Err(js_err(format!(
        "run: input '{field}' must be string | number | boolean | null"
    )))
}

fn value_to_js(sess: &Session, v: Value) -> JsValue {
    match v {
        Value::Continuous(f) => JsValue::from_f64(f),
        // INTEGRATION-TODO(phase1): `sess.symbol_name(id)` once it exists.
        Value::Discrete(SymbolId(id)) => JsValue::from_str(
            &sess
                .ir
                .symbol_names
                .get(&SymbolId(id))
                .cloned()
                .unwrap_or_else(|| format!("Symbol({id})")),
        ),
        Value::Missing => JsValue::NULL,
    }
}

fn row_to_js(
    sess: &Session,
    row: HashMap<String, Value>,
    wanted: Option<&HashSet<String>>,
) -> Result<js_sys::Object, JsValue> {
    let out = js_sys::Object::new();
    for (k, v) in row {
        if wanted.is_some_and(|w| !w.contains(&k)) {
            continue;
        }
        js_sys::Reflect::set(&out, &JsValue::from_str(&k), &value_to_js(sess, v))
            .map_err(|_| js_err("run: Reflect::set failed"))?;
    }
    Ok(out)
}

fn parse_output_names(output_names: Option<&JsValue>) -> Result<Option<HashSet<String>>, JsValue> {
    let Some(names) = output_names else {
        return Ok(None);
    };
    if names.is_null() || names.is_undefined() {
        return Ok(None);
    }
    if !js_sys::Array::is_array(names) {
        return Err(js_err("run: outputNames must be an array of strings"));
    }
    let arr = js_sys::Array::from(names);
    let mut out = HashSet::with_capacity(arr.length() as usize);
    for n in arr.iter() {
        let n = n
            .as_string()
            .ok_or_else(|| js_err("run: outputNames entries must be strings"))?;
        out.insert(n);
    }
    Ok(Some(out))
}

#[wasm_bindgen]
#[must_use]
pub fn hello() -> String {
    "pmml-runtime".to_string()
}

#[wasm_bindgen]
pub struct InferenceSession {
    sess: Session,
    _env: PmmlEnv,
    // Validated `executionProviders`; enforced (=error on unknown) at
    // construction, forwarded to the core once Phase 1 options land.
    _providers: Vec<String>,
}

#[wasm_bindgen]
impl InferenceSession {
    /// Create a session from PMML XML bytes (`Uint8Array`).
    ///
    /// # Errors
    ///
    /// Returns a JS error when `options.executionProviders` contains an
    /// unsupported provider, or when the model cannot be loaded.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::needless_pass_by_value)] // wasm-bindgen owns the JS arguments
    pub fn new(bytes: &[u8], options: Option<JsValue>) -> Result<InferenceSession, JsValue> {
        let providers = parse_providers(options.as_ref())?;
        let env = PmmlEnv::new();
        let sess = Session::from_bytes(&env, bytes, SessionOptions::default())
            .map_err(|e| js_err(e.to_string()))?;
        Ok(Self {
            sess,
            _env: env,
            _providers: providers,
        })
    }

    /// ORT-style static factory mirroring the constructor. Synchronous:
    /// `wasm-bindgen-futures` is unavailable in this build, so no Promise
    /// is returned — `await InferenceSession.create(bytes)` still works.
    ///
    /// # Errors
    ///
    /// Same errors as the constructor.
    pub fn create(bytes: &[u8], options: Option<JsValue>) -> Result<InferenceSession, JsValue> {
        Self::new(bytes, options)
    }

    /// Score one row object, or a batch when `input` is an array of row
    /// objects. `output_names`, when given, filters the returned keys
    /// (post-run until `Session::run_with` lands; see module TODO).
    ///
    /// Inputs are typed: number → continuous, string → categorical/numeric
    /// via `Session::string_to_value`, boolean → 1/0, null/undefined →
    /// missing. Outputs are typed the same way back (number / string /
    /// null), never stringified.
    ///
    /// # Errors
    ///
    /// Returns a JS error when `input` is not an object / array of objects,
    /// when a field value is not `string | number | boolean | null`, or
    /// when scoring itself fails.
    #[allow(clippy::needless_pass_by_value)] // wasm-bindgen owns the JS arguments
    pub fn run(&self, input: &JsValue, output_names: Option<JsValue>) -> Result<JsValue, JsValue> {
        let wanted = parse_output_names(output_names.as_ref())?;
        let is_batch = js_sys::Array::is_array(input);
        let obj_rows: Vec<js_sys::Object> = if is_batch {
            let arr = js_sys::Array::from(input);
            let mut rows = Vec::with_capacity(arr.length() as usize);
            for item in arr.iter() {
                let obj = item
                    .dyn_ref::<js_sys::Object>()
                    .ok_or_else(|| js_err("run: batch entries must be objects"))?
                    .clone();
                rows.push(obj);
            }
            rows
        } else {
            let obj = input
                .dyn_ref::<js_sys::Object>()
                .ok_or_else(|| js_err("run: input must be an object or an array of objects"))?
                .clone();
            vec![obj]
        };
        let mut batch: Vec<HashMap<String, Value>> = Vec::with_capacity(obj_rows.len());
        for obj in &obj_rows {
            let mut map = HashMap::with_capacity(js_sys::Object::keys(obj).length() as usize);
            for key in js_sys::Object::keys(obj).iter() {
                let name = key
                    .as_string()
                    .ok_or_else(|| js_err("run: non-string key"))?;
                let v = js_sys::Reflect::get(obj, &key)
                    .map_err(|_| js_err("run: Reflect::get failed"))?;
                map.insert(name.clone(), js_to_value(&self.sess, &name, &v)?);
            }
            batch.push(map);
        }
        let rows = self
            .sess
            .run(&batch as &dyn Batch)
            .map_err(|e| js_err(e.to_string()))?
            .into_rows();
        if is_batch {
            let arr = js_sys::Array::new();
            for row in rows {
                arr.push(&JsValue::from(row_to_js(&self.sess, row, wanted.as_ref())?));
            }
            Ok(JsValue::from(arr))
        } else {
            let row = rows
                .into_iter()
                .next()
                .ok_or_else(|| js_err("run: empty result"))?;
            Ok(JsValue::from(row_to_js(&self.sess, row, wanted.as_ref())?))
        }
    }

    /// `[{ name, type, opType }]` for the active input fields.
    #[must_use]
    pub fn get_inputs(&self) -> js_sys::Array {
        infos_to_js_array(input_infos(&self.sess))
    }

    /// `[{ name, type, opType }]` for the declared outputs.
    #[must_use]
    pub fn get_outputs(&self) -> js_sys::Array {
        infos_to_js_array(output_infos(&self.sess))
    }

    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn input_names(&self) -> js_sys::Array {
        names_to_js_array(input_infos(&self.sess))
    }

    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn output_names(&self) -> js_sys::Array {
        names_to_js_array(output_infos(&self.sess))
    }
}

fn names_to_js_array(infos: Vec<(String, String, String)>) -> js_sys::Array {
    let arr = js_sys::Array::new();
    for (name, _, _) in infos {
        arr.push(&JsValue::from_str(&name));
    }
    arr
}
