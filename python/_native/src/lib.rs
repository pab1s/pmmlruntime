//! `_native` — pyo3 `InferenceSession` over `pmmlruntime::Session` (ORT python pattern)
//!
//! pyo3's `#[pymethods]`/`#[pymodule]` macros generate owned `Bound` args and
//! identity `PyErr` conversions, which pedantic clippy flags on every method;
//! allow those two lints crate-wide instead of annotating each method.
#![allow(clippy::needless_pass_by_value, clippy::useless_conversion)]
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::Path;

use arrow::datatypes::DataType as ArrowDataType;
use arrow::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow::record_batch::{RecordBatch, RecordBatchReader};
use pmmlruntime::base::{FieldId, PmmlError, SymbolId, Value};
use pmmlruntime::ffi::PmmlErrorCode;
use pmmlruntime::ir::ModelIr;
use pmmlruntime::session::batch::Batch;
use pmmlruntime::session::GraphOptimizationLevel as RustGraphLevel;
use pmmlruntime::session::SessionOptions as RustSessionOptions;
use pmmlruntime::session::{PmmlEnv, Session};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyCapsule, PyDict, PyList, PyString, PyTuple};

/// Providers this runtime build actually offers (CPU-only, like the core provider).
const AVAILABLE_PROVIDERS: [&str; 1] = ["CPU"];

#[pyfunction]
fn hello() -> String {
    "pmml-runtime".into()
}

/// Available execution providers, mirroring `onnxruntime.get_available_providers()`.
#[pyfunction]
fn get_available_providers() -> Vec<&'static str> {
    AVAILABLE_PROVIDERS.to_vec()
}

fn error_code_name(code: PmmlErrorCode) -> &'static str {
    match code {
        PmmlErrorCode::Ok => "PMML_ERR_OK",
        PmmlErrorCode::InvalidArgument => "PMML_ERR_INVALID_ARGUMENT",
        PmmlErrorCode::Io => "PMML_ERR_IO",
        PmmlErrorCode::Parse => "PMML_ERR_PARSE",
        PmmlErrorCode::UnsupportedMarkup => "PMML_ERR_UNSUPPORTED_MARKUP",
        PmmlErrorCode::InvalidValue => "PMML_ERR_INVALID_VALUE",
        PmmlErrorCode::Validation => "PMML_ERR_VALIDATION",
        PmmlErrorCode::Oom => "PMML_ERR_OOM",
        PmmlErrorCode::Unknown => "PMML_ERR_UNKNOWN",
    }
}

fn format_pmml_error(e: &PmmlError) -> String {
    format!("{}: {e}", error_code_name(PmmlErrorCode::from(e)))
}

fn runtime_error(e: &PmmlError) -> PyErr {
    PyErr::new::<PyRuntimeError, _>(format_pmml_error(e))
}

fn invalid_argument_error(msg: impl Into<String>) -> PyErr {
    PyErr::new::<PyValueError, _>(format!(
        "{}: {}",
        error_code_name(PmmlErrorCode::InvalidArgument),
        msg.into()
    ))
}

fn pyany_to_value(obj: &Bound<'_, PyAny>, sess: &Session, field_name: &str) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Missing);
    }
    if obj.is_instance_of::<PyBool>() {
        let b: bool = obj.extract()?;
        return Ok(Value::Continuous(if b { 1.0 } else { 0.0 }));
    }
    // String — categorical/discrete or numeric string via sess.string_to_value
    if obj.is_instance_of::<PyString>() {
        let s: String = obj.extract()?;
        if s.is_empty() {
            return Ok(Value::Missing);
        }
        return Ok(sess.string_to_value(field_name, &s));
    }
    // Try float/int (including numpy scalars that can extract as f64)
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(Value::Continuous(f));
    }
    // Fallback try __float__
    if let Ok(f) = obj
        .call_method0("__float__")
        .and_then(|v| v.extract::<f64>())
    {
        return Ok(Value::Continuous(f));
    }
    Ok(Value::Missing)
}

fn value_to_pyobject(py: Python, v: Value, sess: &Session) -> PyObject {
    use pyo3::IntoPy;
    match v {
        Value::Missing => py.None(),
        Value::Continuous(f) => f.into_py(py),
        Value::Discrete(SymbolId(id)) => {
            // INTEGRATION-TODO(phase1): repoint at Session::symbol_name(SymbolId)
            // (frozen core contract) once it lands; ir.symbol_names is the
            // pre-contract equivalent on this base.
            let s = sess
                .ir
                .symbol_names
                .get(&SymbolId(id))
                .cloned()
                .unwrap_or_else(|| format!("Symbol({id})"));
            s.into_py(py)
        }
    }
}

fn model_type_name(model: &ModelIr) -> &'static str {
    match model {
        ModelIr::Tree(_) => "TreeModel",
        ModelIr::Regression(_) => "RegressionModel",
        ModelIr::Mining(_) => "MiningModel",
        ModelIr::Scorecard(_) => "Scorecard",
        ModelIr::Clustering(_) => "ClusteringModel",
        ModelIr::NaiveBayes(_) => "NaiveBayesModel",
        ModelIr::NearestNeighbor(_) => "NearestNeighborModel",
        ModelIr::SupportVectorMachine(_) => "SupportVectorMachineModel",
        ModelIr::GeneralRegression(_) => "GeneralRegressionModel",
        ModelIr::Association(_) => "AssociationModel",
        ModelIr::RuleSet(_) => "RuleSetModel",
        ModelIr::NeuralNetwork(_) => "NeuralNetwork",
        ModelIr::AnomalyDetection(_) => "AnomalyDetectionModel",
        ModelIr::Baseline(_) => "BaselineModel",
        ModelIr::GaussianProcess(_) => "GaussianProcessModel",
        ModelIr::Text(_) => "TextModel",
        ModelIr::TimeSeries(_) => "TimeSeriesModel",
        ModelIr::Sequence(_) => "SequenceModel",
        ModelIr::BayesianNetwork(_) => "BayesianNetworkModel",
    }
}

/// Active (input) field ids in mining-schema order, mined from `ir.model`.
///
/// INTEGRATION-TODO(phase1): repoint `get_inputs()` at `Session::inputs()`
/// (frozen core contract: active fields only, ordered) once it lands; deriving
/// it from each model's `mining_schema.active_fields` is equivalent today.
fn active_field_ids(model: &ModelIr) -> Vec<FieldId> {
    match model {
        ModelIr::Tree(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Regression(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Mining(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Scorecard(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Clustering(m) => m.mining_schema.active_fields.clone(),
        ModelIr::NaiveBayes(m) => m.mining_schema.active_fields.clone(),
        ModelIr::NearestNeighbor(m) => m.mining_schema.active_fields.clone(),
        ModelIr::SupportVectorMachine(m) => m.mining_schema.active_fields.clone(),
        ModelIr::GeneralRegression(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Association(m) => m.mining_schema.active_fields.clone(),
        ModelIr::RuleSet(m) => m.mining_schema.active_fields.clone(),
        ModelIr::NeuralNetwork(m) => m.mining_schema.active_fields.clone(),
        ModelIr::AnomalyDetection(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Baseline(m) => m.mining_schema.active_fields.clone(),
        ModelIr::GaussianProcess(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Text(m) => m.mining_schema.active_fields.clone(),
        ModelIr::TimeSeries(m) => m.mining_schema.active_fields.clone(),
        ModelIr::Sequence(m) => m.mining_schema.active_fields.clone(),
        ModelIr::BayesianNetwork(m) => m.mining_schema.active_fields.clone(),
    }
}

fn validate_run_options(run_options: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    match run_options {
        None => Ok(()),
        Some(obj) if obj.is_none() => Ok(()),
        Some(obj) => obj
            .extract::<PyRef<PyRunOptions>>()
            .map(|_| ())
            .map_err(|_| PyErr::new::<PyTypeError, _>("run_options must be RunOptions or None")),
    }
}

fn collect_items<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if let Ok(list) = obj.downcast::<PyList>() {
        return Ok(list.iter().collect());
    }
    if let Ok(tuple) = obj.downcast::<PyTuple>() {
        return Ok(tuple.iter().collect());
    }
    Err(PyErr::new::<PyTypeError, _>(
        "providers must be a list of str or (str, dict) tuples",
    ))
}

/// Validate `providers` / `provider_options` like ORT, but CPU-only and loud:
/// any provider other than `"CPU"` is a `ValueError` (never silently ignored).
fn validate_providers(
    providers: Option<&Bound<'_, PyAny>>,
    provider_options: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let mut names: Vec<String> = Vec::new();
    if let Some(obj) = providers {
        if !obj.is_none() {
            let items: Vec<Bound<'_, PyAny>> = if obj.is_instance_of::<PyString>() {
                vec![obj.clone()]
            } else {
                collect_items(obj)?
            };
            for item in &items {
                let name: String = if item.is_instance_of::<PyString>() {
                    item.extract()?
                } else if let Ok(tuple) = item.downcast::<PyTuple>() {
                    if tuple.is_empty() {
                        return Err(PyErr::new::<PyTypeError, _>(
                            "provider entries must be str or (str, dict) tuples",
                        ));
                    }
                    if tuple.len() > 1 {
                        let opts = tuple.get_item(1)?;
                        if !opts.is_none() && opts.downcast::<PyDict>().is_err() {
                            return Err(PyErr::new::<PyTypeError, _>(
                                "provider options must be a dict",
                            ));
                        }
                    }
                    tuple.get_item(0)?.extract()?
                } else if let Ok(list) = item.downcast::<PyList>() {
                    if list.is_empty() {
                        return Err(PyErr::new::<PyTypeError, _>(
                            "provider entries must be str or (str, dict) tuples",
                        ));
                    }
                    if list.len() > 1 {
                        let opts = list.get_item(1)?;
                        if !opts.is_none() && opts.downcast::<PyDict>().is_err() {
                            return Err(PyErr::new::<PyTypeError, _>(
                                "provider options must be a dict",
                            ));
                        }
                    }
                    list.get_item(0)?.extract()?
                } else {
                    return Err(PyErr::new::<PyTypeError, _>(
                        "providers must be a list of str or (str, dict) tuples",
                    ));
                };
                if name != "CPU" {
                    return Err(invalid_argument_error(format!(
                        "unknown provider '{name}': available providers: ['CPU']"
                    )));
                }
                names.push(name);
            }
        }
    }
    if let Some(opts) = provider_options {
        if !opts.is_none() {
            // provider_options is a parallel list (one dict per provider), or a
            // single dict for the single-provider case. With no explicit
            // providers it applies to the default CPU provider.
            let count = if opts.downcast::<PyDict>().is_ok() {
                1usize
            } else if let Ok(list) = opts.downcast::<PyList>() {
                for item in list.iter() {
                    if !item.is_none() && item.downcast::<PyDict>().is_err() {
                        return Err(PyErr::new::<PyTypeError, _>(
                            "provider_options entries must be dicts",
                        ));
                    }
                }
                list.len()
            } else if let Ok(tuple) = opts.downcast::<PyTuple>() {
                for item in tuple.iter() {
                    if !item.is_none() && item.downcast::<PyDict>().is_err() {
                        return Err(PyErr::new::<PyTypeError, _>(
                            "provider_options entries must be dicts",
                        ));
                    }
                }
                tuple.len()
            } else {
                return Err(PyErr::new::<PyTypeError, _>(
                    "provider_options must be a list of dicts parallel to providers",
                ));
            };
            if !names.is_empty() && count != names.len() {
                return Err(invalid_argument_error(format!(
                    "provider_options must be parallel to providers: {} option(s) for {} provider(s)",
                    count,
                    names.len()
                )));
            }
        }
    }
    Ok(())
}

fn dict_to_value_map(dict: &Bound<'_, PyDict>, sess: &Session) -> PyResult<HashMap<String, Value>> {
    let mut map = HashMap::new();
    for (k, v) in dict.iter() {
        let key = k.extract::<String>()?;
        let val = pyany_to_value(&v, sess, &key)?;
        map.insert(key, val);
    }
    Ok(map)
}

fn rows_to_pylist<'py>(
    py: Python<'py>,
    rows: Vec<HashMap<String, Value>>,
    sess: &Session,
    wanted: Option<&HashSet<String>>,
) -> PyResult<Bound<'py, PyList>> {
    let pylist = PyList::empty_bound(py);
    for row in rows {
        let d = PyDict::new_bound(py);
        for (k, v) in row {
            if wanted.is_some_and(|w| !w.contains(&k)) {
                continue;
            }
            d.set_item(k, value_to_pyobject(py, v, sess))?;
        }
        pylist.append(d)?;
    }
    Ok(pylist)
}

fn capsule_pointer(obj: &Bound<'_, PyAny>) -> Option<*mut c_void> {
    let cap = obj.downcast::<PyCapsule>().ok()?;
    let ptr = cap.pointer();
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

/// Pointer carried by a pyarrow C-interface return value: either a capsule
/// (current pyarrow) or an integer address / `__int__` object (older pyarrow).
fn pointer_from_py(obj: &Bound<'_, PyAny>) -> Option<*mut c_void> {
    if let Some(ptr) = capsule_pointer(obj) {
        return Some(ptr);
    }
    if let Ok(addr) = obj.extract::<usize>() {
        if addr == 0 {
            return None;
        }
        #[allow(clippy::cast_ptr_alignment)]
        return Some(addr as *mut c_void);
    }
    if let Ok(v) = obj.call_method0("__int__") {
        if let Ok(addr) = v.extract::<usize>() {
            if addr == 0 {
                return None;
            }
            #[allow(clippy::cast_ptr_alignment)]
            return Some(addr as *mut c_void);
        }
    }
    None
}

/// The core `RecordBatch` materializer understands Float64/Utf8 columns;
/// anything else (ints, dictionary, ...) must go through the `to_pylist()`
/// copy path instead of silently scoring as `Missing`.
fn record_batch_supported(batch: &RecordBatch) -> bool {
    batch
        .schema()
        .fields()
        .iter()
        .all(|f| matches!(f.data_type(), ArrowDataType::Float64 | ArrowDataType::Utf8))
}

fn import_batches_via_array(obj: &Bound<'_, PyAny>) -> Result<Vec<RecordBatch>, String> {
    let pair = obj
        .call_method0("__arrow_c_array__")
        .map_err(|e| e.to_string())?;
    let tuple = pair
        .downcast::<PyTuple>()
        .map_err(|_| "__arrow_c_array__ did not return a (schema, array) tuple".to_string())?;
    if tuple.len() != 2 {
        return Err("__arrow_c_array__ did not return a (schema, array) tuple".to_string());
    }
    let schema_obj = tuple.get_item(0).map_err(|e| e.to_string())?;
    let array_obj = tuple.get_item(1).map_err(|e| e.to_string())?;
    let schema_ptr = pointer_from_py(&schema_obj)
        .ok_or_else(|| "__arrow_c_array__ schema is not a capsule or address".to_string())?
        .cast::<FFI_ArrowSchema>();
    let array_ptr = pointer_from_py(&array_obj)
        .ok_or_else(|| "__arrow_c_array__ array is not a capsule or address".to_string())?
        .cast::<FFI_ArrowArray>();
    if schema_ptr.is_null() || array_ptr.is_null() {
        return Err("__arrow_c_array__ returned a null pointer".to_string());
    }
    // SAFETY: the pointers come straight from pyarrow's C Data Interface
    // export (capsule or address tuple); `from_raw` moves ownership out of
    // the exported structs (leaving empty, release=None exports behind), so
    // dropping the Python capsules afterwards cannot double-release.
    let schema = unsafe { FFI_ArrowSchema::from_raw(schema_ptr) };
    let dtype = arrow::datatypes::DataType::try_from(&schema).map_err(|e| e.to_string())?;
    if !matches!(dtype, ArrowDataType::Struct(_)) {
        return Err("__arrow_c_array__ export is not a struct/record batch".to_string());
    }
    let array = unsafe { FFI_ArrowArray::from_raw(array_ptr) };
    let data = unsafe { from_ffi(array, &schema) }.map_err(|e| e.to_string())?;
    let batch = RecordBatch::from(arrow::array::StructArray::from(data));
    if !record_batch_supported(&batch) {
        return Err(format!(
            "unsupported column types for zero-copy import: {:?}",
            batch.schema()
        ));
    }
    Ok(vec![batch])
}

fn import_batches_via_stream(obj: &Bound<'_, PyAny>) -> Result<Vec<RecordBatch>, String> {
    let capsule = obj
        .call_method0("__arrow_c_stream__")
        .map_err(|e| e.to_string())?;
    let raw = capsule_pointer(&capsule)
        .ok_or_else(|| "__arrow_c_stream__ did not return a capsule".to_string())?
        .cast::<FFI_ArrowArrayStream>();
    if raw.is_null() {
        return Err("__arrow_c_stream__ returned a null pointer".to_string());
    }
    // SAFETY: same ownership transfer as `import_batches_via_array`, for the
    // ArrowArrayStream C interface (`FFI_ArrowArrayStream::from_raw`).
    let mut reader = unsafe { ArrowArrayStreamReader::from_raw(raw) }.map_err(|e| e.to_string())?;
    let supported = reader
        .schema()
        .fields()
        .iter()
        .all(|f| matches!(f.data_type(), ArrowDataType::Float64 | ArrowDataType::Utf8));
    if !supported {
        return Err(format!(
            "unsupported column types for zero-copy import: {:?}",
            reader.schema()
        ));
    }
    let mut batches = Vec::new();
    for batch in &mut reader {
        batches.push(batch.map_err(|e| e.to_string())?);
    }
    Ok(batches)
}

/// Try the Arrow C Data Interface (zero-copy); `None` means "copy instead".
fn try_import_arrow_batches(obj: &Bound<'_, PyAny>) -> Option<Vec<RecordBatch>> {
    if obj.hasattr("__arrow_c_array__").unwrap_or(false) {
        if let Ok(batches) = import_batches_via_array(obj) {
            return Some(batches);
        }
    }
    if obj.hasattr("__arrow_c_stream__").unwrap_or(false) {
        if let Ok(batches) = import_batches_via_stream(obj) {
            return Some(batches);
        }
    }
    None
}

fn rows_to_pyarrow_table(py: Python<'_>, rows: Bound<'_, PyList>) -> PyResult<PyObject> {
    let pa = PyModule::import_bound(py, "pyarrow")?;
    let table_cls = pa.getattr("Table")?;
    let out = table_cls.call_method1("from_pylist", (rows,))?;
    Ok(out.unbind())
}

fn run_arrow_input(
    py: Python<'_>,
    sess: &Session,
    input_feed: &Bound<'_, PyAny>,
    is_table: bool,
    wanted: Option<&HashSet<String>>,
) -> PyResult<PyObject> {
    let rows: Vec<HashMap<String, Value>> =
        if let Some(batches) = try_import_arrow_batches(input_feed) {
            let mut all = Vec::new();
            for batch in &batches {
                let result = py
                    .allow_threads(|| sess.run(batch as &dyn Batch))
                    .map_err(|e| runtime_error(&e))?;
                all.extend(result.into_rows());
            }
            all
        } else {
            // Copy fallback: the capsule protocol failed or the columns are
            // not Float64/Utf8 (see `record_batch_supported`). `to_pylist()`
            // copy is always available on pyarrow objects; scoring values go
            // through the same `pyany_to_value` conversion as dict inputs.
            let pylist = input_feed.call_method0("to_pylist").map_err(|_| {
                PyErr::new::<PyTypeError, _>(
                    "pyarrow input must provide to_pylist() (pyarrow Table/RecordBatch expected)",
                )
            })?;
            let list = pylist.downcast::<PyList>().map_err(|_| {
                PyErr::new::<PyTypeError, _>("to_pylist() must return a list[dict]")
            })?;
            let mut batch: Vec<HashMap<String, Value>> = Vec::with_capacity(list.len());
            for item in list.iter() {
                let d = item
                    .downcast::<PyDict>()
                    .map_err(|_| PyErr::new::<PyTypeError, _>("to_pylist() rows must be dict"))?;
                batch.push(dict_to_value_map(d, sess)?);
            }
            let result = py
                .allow_threads(|| sess.run(&batch as &dyn Batch))
                .map_err(|e| runtime_error(&e))?;
            result.into_rows()
        };
    let out_list = rows_to_pylist(py, rows, sess, wanted)?;
    if is_table {
        rows_to_pyarrow_table(py, out_list)
    } else {
        Ok(out_list.unbind().into())
    }
}

/// Per-run options, mirroring `onnxruntime.RunOptions` (subset).
///
/// The stored fields are validated at `run()` call sites today and forwarded
/// to the core `RunOptions` when the Phase-1 contract lands
/// (INTEGRATION-TODO(phase1): `Session::run_with(..., &RunOptions)`).
#[pyclass(name = "RunOptions")]
struct PyRunOptions {
    tag: Option<String>,
    log_verbosity_level: i32,
}

#[pymethods]
impl PyRunOptions {
    #[new]
    #[pyo3(signature = (tag=None, log_verbosity_level=0))]
    fn new(tag: Option<String>, log_verbosity_level: i32) -> Self {
        Self {
            tag,
            log_verbosity_level,
        }
    }

    #[getter]
    fn get_tag(&self) -> Option<&str> {
        self.tag.as_deref()
    }

    #[setter]
    fn set_tag(&mut self, tag: Option<String>) {
        self.tag = tag;
    }

    #[getter]
    fn get_log_verbosity_level(&self) -> i32 {
        self.log_verbosity_level
    }

    #[setter]
    fn set_log_verbosity_level(&mut self, level: i32) {
        self.log_verbosity_level = level;
    }

    fn __repr__(&self) -> String {
        let tag = match &self.tag {
            Some(t) => format!("'{t}'"),
            None => "None".to_string(),
        };
        format!(
            "RunOptions(tag={tag}, log_verbosity_level={})",
            self.log_verbosity_level
        )
    }
}

/// IO binding: bound inputs/output names plus the last run's outputs.
///
/// Bound values are kept as raw Python objects and converted with the
/// session at run time (`run_with_iobinding`); outputs are converted to
/// `list[dict]` at run time and served by `get_outputs()`.
///
/// INTEGRATION-TODO(phase1): repoint at the core `IoBinding` (frozen
/// contract) once it lands — `bind_input`/`bind_inputs`/`bind_output`/
/// `bind_outputs`/`run`/`get_outputs`; semantics here already match it.
#[pyclass(name = "IoBinding")]
struct PyIoBinding {
    inputs: RefCell<Vec<HashMap<String, PyObject>>>,
    output_names: RefCell<Vec<String>>,
    outputs: RefCell<Option<PyObject>>,
}

impl PyIoBinding {
    fn blank() -> Self {
        Self {
            inputs: RefCell::new(Vec::new()),
            output_names: RefCell::new(Vec::new()),
            outputs: RefCell::new(None),
        }
    }

    fn clear_outputs(&self) {
        *self.outputs.borrow_mut() = None;
    }
}

#[pymethods]
impl PyIoBinding {
    #[new]
    fn new() -> Self {
        Self::blank()
    }

    fn bind_input(&self, name: String, value: Bound<'_, PyAny>) {
        let mut rows = self.inputs.borrow_mut();
        if rows.is_empty() {
            rows.push(HashMap::new());
        }
        rows[0].insert(name, value.unbind());
        drop(rows);
        self.clear_outputs();
    }

    fn bind_inputs(&self, inputs: Bound<'_, PyAny>) -> PyResult<()> {
        let mut captured: Vec<HashMap<String, PyObject>> = Vec::new();
        if let Ok(dict) = inputs.downcast::<PyDict>() {
            captured.push(raw_dict_to_pyobjects(dict)?);
        } else if let Ok(list) = inputs.downcast::<PyList>() {
            for item in list.iter() {
                let d = item
                    .downcast::<PyDict>()
                    .map_err(|_| PyErr::new::<PyTypeError, _>("bind_inputs rows must be dict"))?;
                captured.push(raw_dict_to_pyobjects(d)?);
            }
        } else {
            return Err(PyErr::new::<PyTypeError, _>(
                "bind_inputs expects a dict or list[dict]",
            ));
        }
        *self.inputs.borrow_mut() = captured;
        self.clear_outputs();
        Ok(())
    }

    fn bind_output(&self, name: String) {
        let mut names = self.output_names.borrow_mut();
        if !names.contains(&name) {
            names.push(name);
        }
        drop(names);
        self.clear_outputs();
    }

    fn bind_outputs(&self, names: Vec<String>) {
        *self.output_names.borrow_mut() = names;
        self.clear_outputs();
    }

    fn get_outputs(&self, py: Python<'_>) -> PyObject {
        match &*self.outputs.borrow() {
            Some(out) => out.clone_ref(py),
            None => PyList::empty_bound(py).unbind().into(),
        }
    }
}

fn raw_dict_to_pyobjects(dict: &Bound<'_, PyDict>) -> PyResult<HashMap<String, PyObject>> {
    let mut map = HashMap::new();
    for (k, v) in dict.iter() {
        let key = k
            .extract::<String>()
            .map_err(|_| PyErr::new::<PyTypeError, _>("input field names must be str"))?;
        map.insert(key, v.unbind());
    }
    Ok(map)
}

#[pyclass]
struct InferenceSession {
    session: Session,
    _env: PmmlEnv,
}

#[pymethods]
impl InferenceSession {
    #[new]
    #[pyo3(signature = (path_or_bytes, sess_options=None, providers=None, provider_options=None))]
    fn new(
        path_or_bytes: Bound<'_, PyAny>,
        sess_options: Option<Bound<'_, PyAny>>,
        providers: Option<Bound<'_, PyAny>>,
        provider_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        validate_providers(providers.as_ref(), provider_options.as_ref())?;
        // Honor SessionOptions graph level when a PySessionOptions is passed; else default.
        // INTEGRATION-TODO(phase1): PySessionOptions also stores threads /
        // providers / config_entries; forward those fields into the core
        // SessionOptions once its new fields land.
        let opts: RustSessionOptions = sess_options
            .as_ref()
            .and_then(|o| {
                o.extract::<PyRef<PySessionOptions>>()
                    .ok()
                    .map(|r| r.inner.clone())
            })
            .unwrap_or_default();
        let env = PmmlEnv::new();
        // (opts moved into Session::from_* below)
        let session = if let Ok(s) = path_or_bytes.extract::<String>() {
            let p = Path::new(&s);
            if p.exists() {
                Session::from_file(&env, &s, opts).map_err(|e| runtime_error(&e))?
            } else if s.len() > 200 && s.contains("<PMML") {
                Session::from_bytes(&env, s.as_bytes(), opts).map_err(|e| runtime_error(&e))?
            } else {
                return Err(PyErr::new::<pyo3::exceptions::PyFileNotFoundError, _>(
                    format!(
                        "{}: model not found: {}",
                        error_code_name(PmmlErrorCode::Io),
                        s
                    ),
                ));
            }
        } else if let Ok(b) = path_or_bytes.downcast::<PyBytes>() {
            let bytes = b.as_bytes();
            Session::from_bytes(&env, bytes, opts).map_err(|e| runtime_error(&e))?
        } else if let Ok(b) = path_or_bytes.extract::<Vec<u8>>() {
            Session::from_bytes(&env, &b, opts).map_err(|e| runtime_error(&e))?
        } else if let Ok(path_str) = path_or_bytes
            .call_method0("__fspath__")
            .and_then(|v| v.extract::<String>())
        {
            if Path::new(&path_str).exists() {
                Session::from_file(&env, &path_str, opts).map_err(|e| runtime_error(&e))?
            } else {
                return Err(PyErr::new::<pyo3::exceptions::PyFileNotFoundError, _>(
                    format!(
                        "{}: model not found via fspath: {}",
                        error_code_name(PmmlErrorCode::Io),
                        path_str
                    ),
                ));
            }
        } else {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "path_or_bytes must be str, bytes or Path",
            ));
        };
        Ok(Self { session, _env: env })
    }

    #[staticmethod]
    #[pyo3(signature = (bytes, sess_options=None))]
    fn from_bytes(bytes: Vec<u8>, sess_options: Option<Bound<'_, PyAny>>) -> PyResult<Self> {
        // Honor SessionOptions graph level when provided; else default.
        // INTEGRATION-TODO(phase1): forward stored threads/providers/config
        // entries like `new` above.
        let opts: RustSessionOptions = sess_options
            .as_ref()
            .and_then(|o| {
                o.extract::<PyRef<PySessionOptions>>()
                    .ok()
                    .map(|r| r.inner.clone())
            })
            .unwrap_or_default();
        let env = PmmlEnv::new();
        let sess = Session::from_bytes(&env, &bytes, opts).map_err(|e| runtime_error(&e))?;
        Ok(Self {
            session: sess,
            _env: env,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "InferenceSession(model_type={}, inputs={})",
            model_type_name(&self.session.ir.model),
            self.session.num_active_fields()
        )
    }

    fn get_inputs(&self) -> Vec<HashMap<String, String>> {
        // Active fields only (mining schema), in order — see `active_field_ids`.
        // INTEGRATION-TODO(phase1): repoint at Session::inputs() when it lands.
        let mut out = Vec::new();
        for fid in active_field_ids(&self.session.ir.model) {
            let name = self
                .session
                .ir
                .field_names
                .get(&fid)
                .cloned()
                .unwrap_or_else(|| format!("Field({})", fid.as_usize()));
            let (dtype, optype) = match self
                .session
                .ir
                .data_dictionary
                .iter()
                .find(|m| m.field_id == fid)
            {
                Some(meta) => (
                    format!("{:?}", meta.data_type),
                    format!("{:?}", meta.op_type),
                ),
                None => match self
                    .session
                    .ir
                    .derived_fields
                    .iter()
                    .find(|d| d.field_id == fid)
                {
                    Some(derived) => (
                        format!("{:?}", derived.data_type),
                        format!("{:?}", derived.op_type),
                    ),
                    None => ("unknown".to_string(), "unknown".to_string()),
                },
            };
            let mut m = HashMap::new();
            m.insert("name".to_string(), name);
            m.insert("type".to_string(), dtype);
            m.insert("opType".to_string(), optype);
            out.push(m);
        }
        out
    }

    fn get_outputs(&self) -> Vec<HashMap<String, String>> {
        let mut out = Vec::new();
        let outs: Vec<pmmlruntime::ir::OutputFieldIr> = match &self.session.ir.model {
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
        if outs.is_empty() {
            let mut m = HashMap::new();
            m.insert("name".to_string(), "predictedValue".to_string());
            out.push(m);
        } else {
            for o in outs {
                let mut m = HashMap::new();
                m.insert("name".to_string(), o.name.clone());
                m.insert("feature".to_string(), format!("{:?}", o.feature));
                out.push(m);
            }
        }
        out
    }

    fn get_modelmeta(&self) -> HashMap<String, String> {
        let mut m = HashMap::new();
        m.insert("pmml_version".to_string(), "4.4".to_string());
        m.insert(
            "model_type".to_string(),
            model_type_name(&self.session.ir.model).to_string(),
        );
        m.insert("producer".to_string(), "pmmlruntime".to_string());
        m
    }

    /// Score one row (`dict`), a batch (`list[dict]`), or a pyarrow
    /// `Table`/`RecordBatch`.
    ///
    /// Pyarrow inputs are first imported zero-copy through the Arrow C Data
    /// Interface (`__arrow_c_array__` / `__arrow_c_stream__` capsules, via
    /// arrow-rs `ffi`), which the core materializes from Float64/Utf8
    /// columns. If that import fails or the columns have other types, the
    /// input falls back to a `to_pylist()` copy (same values, no zero-copy).
    /// A `Table` input returns a `pyarrow.Table` built from the output rows;
    /// `RecordBatch`, `dict` and `list[dict]` inputs return `list[dict]`.
    ///
    /// INTEGRATION-TODO(phase1): forward `run_options` + `output_names` to
    /// `Session::run_with` when it lands; today `output_names` filtering is
    /// done post-run here (behavior-identical).
    #[pyo3(signature = (output_names, input_feed, run_options=None))]
    fn run(
        &self,
        py: Python<'_>,
        output_names: Option<Vec<String>>,
        input_feed: Bound<'_, PyAny>,
        run_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        validate_run_options(run_options.as_ref())?;
        let wanted: Option<HashSet<String>> = output_names.map(|v| v.into_iter().collect());
        if let Ok(dict) = input_feed.downcast::<PyDict>() {
            let map = dict_to_value_map(dict, &self.session)?;
            let batch: &dyn Batch = &map as &dyn Batch;
            let result = py
                .allow_threads(|| self.session.run(batch))
                .map_err(|e| runtime_error(&e))?;
            let pylist = rows_to_pylist(py, result.into_rows(), &self.session, wanted.as_ref())?;
            return Ok(pylist.unbind().into());
        }
        if let Ok(list) = input_feed.downcast::<PyList>() {
            let mut batch: Vec<HashMap<String, Value>> = Vec::with_capacity(list.len());
            for item in list.iter() {
                let d = item
                    .downcast::<PyDict>()
                    .map_err(|_| PyErr::new::<PyTypeError, _>("batch items must be dict"))?;
                batch.push(dict_to_value_map(d, &self.session)?);
            }
            let result = py
                .allow_threads(|| self.session.run(&batch as &dyn Batch))
                .map_err(|e| runtime_error(&e))?;
            let pylist = rows_to_pylist(py, result.into_rows(), &self.session, wanted.as_ref())?;
            return Ok(pylist.unbind().into());
        }
        let type_name = input_feed
            .getattr("__class__")
            .and_then(|c| c.getattr("__name__"))
            .and_then(|n| n.extract::<String>())
            .unwrap_or_default();
        let is_table = type_name == "Table";
        let arrow_like = is_table
            || type_name == "RecordBatch"
            || input_feed.hasattr("__arrow_c_array__").unwrap_or(false)
            || input_feed.hasattr("__arrow_c_stream__").unwrap_or(false);
        if arrow_like {
            return run_arrow_input(py, &self.session, &input_feed, is_table, wanted.as_ref());
        }
        Err(PyErr::new::<PyTypeError, _>("input_feed must be dict or list[dict] or pyarrow Table/RecordBatch (other arrow-like objects: pass to_pylist() result)"))
    }

    #[allow(clippy::unused_self)] // Python-side instance method by design.
    fn io_binding(&self) -> PyIoBinding {
        PyIoBinding::blank()
    }

    /// Run the inputs bound in `binding` and store the outputs in it
    /// (read them back with `binding.get_outputs()`); returns `None`,
    /// like `onnxruntime`.
    #[pyo3(signature = (run_options=None, binding=None))]
    fn run_with_iobinding(
        &self,
        py: Python<'_>,
        run_options: Option<Bound<'_, PyAny>>,
        binding: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let binding_obj: Bound<'_, PyAny>;
        let run_opts: Option<&Bound<'_, PyAny>>;
        match (&run_options, &binding) {
            (_, Some(b)) => {
                binding_obj = b.clone();
                run_opts = run_options.as_ref();
            }
            (Some(r), None) => {
                if r.extract::<PyRef<PyIoBinding>>().is_ok() {
                    binding_obj = r.clone();
                    run_opts = None;
                } else {
                    return Err(PyErr::new::<PyTypeError, _>(
                        "run_with_iobinding requires an IoBinding: use run_with_iobinding(run_options, binding) or run_with_iobinding(binding)",
                    ));
                }
            }
            (None, None) => {
                return Err(PyErr::new::<PyTypeError, _>(
                    "run_with_iobinding requires an IoBinding: use run_with_iobinding(run_options, binding) or run_with_iobinding(binding)",
                ));
            }
        }
        validate_run_options(run_opts)?;
        let binding_type_err = || {
            PyErr::new::<PyTypeError, _>(
                "run_with_iobinding requires an IoBinding (see InferenceSession.io_binding())",
            )
        };
        let raw_rows: Vec<HashMap<String, PyObject>> = {
            let b = binding_obj
                .extract::<PyRef<PyIoBinding>>()
                .map_err(|_| binding_type_err())?;
            // `PyObject` is not `Clone` in pyo3 0.22; `clone_ref` under the GIL is.
            let rows: Vec<HashMap<String, PyObject>> = b
                .inputs
                .borrow()
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|(k, v)| (k.clone(), v.clone_ref(py)))
                        .collect()
                })
                .collect();
            rows
        };
        let wanted_names: Vec<String> = {
            let b = binding_obj
                .extract::<PyRef<PyIoBinding>>()
                .map_err(|_| binding_type_err())?;
            let names = b.output_names.borrow().clone();
            names
        };
        let mut batch: Vec<HashMap<String, Value>> = Vec::with_capacity(raw_rows.len());
        for raw in raw_rows {
            let mut map = HashMap::new();
            for (k, v) in raw {
                let val = pyany_to_value(v.bind(py), &self.session, &k)?;
                map.insert(k, val);
            }
            batch.push(map);
        }
        let wanted: Option<HashSet<String>> = if wanted_names.is_empty() {
            None
        } else {
            Some(wanted_names.into_iter().collect())
        };
        let result = py
            .allow_threads(|| self.session.run(&batch as &dyn Batch))
            .map_err(|e| runtime_error(&e))?;
        let pylist = rows_to_pylist(py, result.into_rows(), &self.session, wanted.as_ref())?;
        let b = binding_obj
            .extract::<PyRefMut<PyIoBinding>>()
            .map_err(|_| binding_type_err())?;
        *b.outputs.borrow_mut() = Some(pylist.unbind().into());
        Ok(())
    }
}

#[pyclass(name = "SessionOptions")]
struct PySessionOptions {
    inner: RustSessionOptions,
    // Stored-only until the Phase-1 core SessionOptions fields land.
    // INTEGRATION-TODO(phase1): forward intra/inter threads, providers and
    // config_entries into `pmmlruntime::session::SessionOptions` (frozen
    // contract fields) instead of dropping them at session construction.
    intra_op_num_threads: usize,
    inter_op_num_threads: usize,
    providers: Vec<String>,
    config_entries: HashMap<String, String>,
}

#[pymethods]
impl PySessionOptions {
    #[new]
    fn new() -> Self {
        Self {
            inner: RustSessionOptions::default(),
            intra_op_num_threads: 0,
            inter_op_num_threads: 0,
            providers: Vec::new(),
            config_entries: HashMap::new(),
        }
    }

    #[getter]
    fn get_graph_optimization_level(&self) -> i32 {
        self.inner.graph_optimization_level as i32
    }
    #[setter]
    fn set_graph_optimization_level(&mut self, lvl: i32) {
        let l = match lvl {
            0 => RustGraphLevel::DisableAll,
            2 => RustGraphLevel::EnableExtended,
            3 => RustGraphLevel::EnableAll,
            _ => RustGraphLevel::EnableBasic,
        };
        self.inner = self.inner.clone().graph_optimization_level(l);
    }

    #[getter]
    fn get_intra_op_num_threads(&self) -> usize {
        self.intra_op_num_threads
    }

    fn set_intra_op_num_threads(&mut self, n: i64) -> PyResult<()> {
        if n < 0 {
            return Err(invalid_argument_error(format!(
                "intra_op_num_threads must be >= 0, got {n}"
            )));
        }
        self.intra_op_num_threads = usize::try_from(n)
            .map_err(|_| invalid_argument_error("intra_op_num_threads out of range"))?;
        Ok(())
    }

    #[getter]
    fn get_inter_op_num_threads(&self) -> usize {
        self.inter_op_num_threads
    }

    fn set_inter_op_num_threads(&mut self, n: i64) -> PyResult<()> {
        if n < 0 {
            return Err(invalid_argument_error(format!(
                "inter_op_num_threads must be >= 0, got {n}"
            )));
        }
        self.inter_op_num_threads = usize::try_from(n)
            .map_err(|_| invalid_argument_error("inter_op_num_threads out of range"))?;
        Ok(())
    }

    #[getter]
    fn get_providers(&self) -> Vec<String> {
        self.providers.clone()
    }

    fn append_execution_provider(&mut self, name: String) -> PyResult<()> {
        if name != "CPU" {
            return Err(invalid_argument_error(format!(
                "unknown provider '{name}': available providers: ['CPU']"
            )));
        }
        self.providers.push(name);
        Ok(())
    }

    #[getter]
    fn get_config_entries(&self) -> HashMap<String, String> {
        self.config_entries.clone()
    }

    fn add_config_entry(&mut self, key: String, value: String) {
        self.config_entries.insert(key, value);
    }
}

#[pyclass]
struct GraphOptimizationLevelCls;

#[pymethods]
impl GraphOptimizationLevelCls {
    #[classattr]
    const ORT_DISABLE_ALL: i32 = 0;
    #[classattr]
    const ORT_ENABLE_BASIC: i32 = 1;
    #[classattr]
    const ORT_ENABLE_EXTENDED: i32 = 2;
    #[classattr]
    const ORT_ENABLE_ALL: i32 = 3;
}

#[pymodule]
#[allow(clippy::used_underscore_items)] // fn name must match the Python module name.
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    m.add_function(wrap_pyfunction!(get_available_providers, m)?)?;
    m.add_class::<InferenceSession>()?;
    m.add_class::<PySessionOptions>()?;
    m.add_class::<PyRunOptions>()?;
    m.add_class::<PyIoBinding>()?;
    m.add_class::<GraphOptimizationLevelCls>()?;
    Ok(())
}
