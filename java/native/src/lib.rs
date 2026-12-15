//! pmmlruntime-jni — JNI shim over `pmmlruntime::Session` (same process, no dlopen).
//!
//! Generic scoring: Java sends parallel `String[] names` / `Object[] values`
//! arrays plus an optional `String[] outputNames` filter; this layer converts
//! each value (`Number` -> `Continuous`, `String` ->
//! `Session::string_to_value`, `Boolean` -> `Continuous` 1/0, `null` ->
//! `Missing`), runs the single row, filters outputs post-run when names are
//! given, and returns a flat alternating `Object[]` of
//! `(name, Double|String|null)` pairs.
//!
//! Ownership: `nCreateEnv` boxes a `REnv` and returns it as `jlong`;
//! `nCreateSession*` clones that env (cheap `Arc`) into the session box
//! `Box<SessionHandle>`; `nRelease` / `nReleaseEnv` free the respective boxes.
//! Java zeroes its handle after `close()`, so double-free cannot happen
//! through the wrapper.
//!
//! Phase-1 core contract landed: metadata, options, discrete resolution,
//! and output filtering go through `Session::inputs()/outputs()`,
//! `Session::symbol_name`, the new core `SessionOptions` fields, and
//! `Session::run_with`.

use std::collections::HashMap;

use jni::objects::{JByteArray, JClass, JObject, JObjectArray, JString, JThrowable, JValue};
use jni::sys::{jboolean, jint, jlong, jobject, jsize};
use jni::JNIEnv;

use pmmlruntime::base::error::PmmlError;
use pmmlruntime::base::Value;
use pmmlruntime::session::batch::Batch;
use pmmlruntime::session::{
    GraphOptimizationLevel, PmmlEnv as REnv, RunOptions, Session as RSession, SessionOptions,
};

// C `PmmlErrorCode` values (include/pmml_runtime.h); mirrored by
// com.pmmlruntime.PmmlException.ErrorCode on the Java side.
const ERR_INVALID_ARGUMENT: jint = 1;
const ERR_IO: jint = 2;
const ERR_PARSE: jint = 3;
const ERR_UNSUPPORTED_MARKUP: jint = 4;
const ERR_INVALID_VALUE: jint = 5;
const ERR_VALIDATION: jint = 6;
const ERR_UNKNOWN: jint = 8;

/// Session options as passed from Java, retained in the session box and
/// applied to the core `SessionOptions` at creation via `core_options`.
#[derive(Debug, Default)]
// Fields are intentionally retained (not yet applied to the core); see above.
#[allow(dead_code)]
struct StoredSessionOptions {
    intra_op_num_threads: jint,
    inter_op_num_threads: jint,
    providers: Vec<String>,
    config_entries: HashMap<String, String>,
}

/// Boxed native state held as `jlong` on the Java side.
// `env`/`stored_options` are retained for the integrator (env clone into the
// box, stored options); the live scoring path reads only `session`.
#[allow(dead_code)]
struct SessionHandle {
    env: REnv,
    session: RSession,
    stored_options: StoredSessionOptions,
}

fn error_code(error: &PmmlError) -> jint {
    match error {
        PmmlError::Io(_) => ERR_IO,
        PmmlError::ParseError { .. } => ERR_PARSE,
        PmmlError::UnsupportedMarkup(_) => ERR_UNSUPPORTED_MARKUP,
        PmmlError::InvalidValue(_) | PmmlError::TypeError(_) | PmmlError::MissingField(_) => {
            ERR_INVALID_VALUE
        }
        PmmlError::ValidationError(_) => ERR_VALIDATION,
        PmmlError::ArithmeticOverflow(_) => ERR_INVALID_VALUE,
        PmmlError::Other(_) => ERR_UNKNOWN,
    }
}

/// Throw `com.pmmlruntime.PmmlException(code, message)`; falls back to a
/// plain `RuntimeException` if the exception class/constructor cannot be
/// built (e.g. a JNI failure already pending).
fn throw_pmml(env: &mut JNIEnv, code: jint, msg: String) {
    let _ = env.exception_clear();
    if let Ok(class) = env.find_class("com/pmmlruntime/PmmlException") {
        if let Ok(message) = env.new_string(&msg) {
            let args = [JValue::Int(code), JValue::Object(&message)];
            if let Ok(object) = env.new_object(&class, "(ILjava/lang/String;)V", &args) {
                let _ = env.throw(JThrowable::from(object));
                return;
            }
        }
    }
    let _ = env.exception_clear();
    let _ = env.throw_new("java/lang/RuntimeException", msg);
}

/// Build core `SessionOptions` from the Java-passed stored options plus
/// the graph-level code (Phase-1 fields: threads/providers/config entries;
/// empty providers list keeps the core `["CPU"]` default).
fn core_options(stored: &StoredSessionOptions, graph_code: jint) -> SessionOptions {
    let mut opts = SessionOptions::default()
        .graph_optimization_level(graph_level(graph_code))
        .intra_op_num_threads(usize::try_from(stored.intra_op_num_threads).unwrap_or(0))
        .inter_op_num_threads(usize::try_from(stored.inter_op_num_threads).unwrap_or(0));
    if !stored.providers.is_empty() {
        opts.providers.clone_from(&stored.providers);
    }
    opts.config_entries.clone_from(&stored.config_entries);
    opts
}

fn graph_level(code: jint) -> GraphOptimizationLevel {
    match code {
        0 => GraphOptimizationLevel::DisableAll,
        2 => GraphOptimizationLevel::EnableExtended,
        3 => GraphOptimizationLevel::EnableAll,
        _ => GraphOptimizationLevel::EnableBasic,
    }
}

#[allow(clippy::cast_possible_truncation)]
fn to_jsize(len: usize) -> Result<jsize, String> {
    jsize::try_from(len).map_err(|_| format!("array length {len} exceeds jsize range"))
}

/// Clone the Rust env behind a Java env handle; `0` (closed/absent) yields a
/// fresh env so a stray zero handle cannot crash the shim.
fn clone_env(env_handle: jlong) -> REnv {
    if env_handle == 0 {
        return REnv::new();
    }
    // SAFETY: env_handle came from `Box::into_raw(Box::new(REnv))` in
    // `nCreateEnv` and is only freed by `nReleaseEnv` after Java zeroes its
    // handle on close. The clone is an `Arc` bump, so the session owns its
    // own reference independently of the Java-side handle lifetime.
    unsafe { (&*(env_handle as *const REnv)).clone() }
}

/// Read a Java `String[]` into a Vec; null elements are an error naming `what`.
fn string_array_to_vec(
    env: &mut JNIEnv,
    array: &JObjectArray,
    what: &str,
) -> Result<Vec<String>, String> {
    let len = env
        .get_array_length(array)
        .map_err(|e| format!("{what}: bad array length: {e}"))?;
    let mut out = Vec::with_capacity(jsize_to_usize(len)?);
    for i in 0..len {
        let obj = env
            .get_object_array_element(array, i)
            .map_err(|e| format!("{what}: element {i}: {e}"))?;
        if obj.is_null() {
            return Err(format!("{what}: null element at index {i}"));
        }
        let string_obj: &JString = (&obj).into();
        let value: String = env
            .get_string(string_obj)
            .map_err(|e| format!("{what}: element {i} is not a string: {e}"))?
            .into();
        out.push(value);
    }
    Ok(out)
}

#[allow(clippy::cast_possible_truncation)]
fn jsize_to_usize(len: jsize) -> Result<usize, String> {
    usize::try_from(len).map_err(|_| format!("negative array length {len}"))
}

/// Parse the flattened config entries (`key, value, key, value, ...`).
fn stored_options_from_java(
    env: &mut JNIEnv,
    intra_op_num_threads: jint,
    inter_op_num_threads: jint,
    providers: &JObjectArray,
    config_entries_flat: &JObjectArray,
) -> Result<StoredSessionOptions, String> {
    let providers = if providers.is_null() {
        Vec::new()
    } else {
        string_array_to_vec(env, providers, "providers")?
    };
    let mut config_entries = HashMap::new();
    if !config_entries_flat.is_null() {
        let flat = string_array_to_vec(env, config_entries_flat, "configEntries")?;
        if flat.len() % 2 != 0 {
            return Err(format!(
                "configEntries must alternate key/value, got {} entries",
                flat.len()
            ));
        }
        for pair in flat.chunks(2) {
            config_entries.insert(pair[0].clone(), pair[1].clone());
        }
    }
    Ok(StoredSessionOptions {
        intra_op_num_threads,
        inter_op_num_threads,
        providers,
        config_entries,
    })
}

fn box_session(
    env: &mut JNIEnv,
    renv: REnv,
    result: Result<RSession, PmmlError>,
    stored_options: StoredSessionOptions,
    context: &str,
) -> jlong {
    match result {
        Ok(session) => {
            let handle = SessionHandle {
                env: renv,
                session,
                stored_options,
            };
            Box::into_raw(Box::new(handle)) as jlong
        }
        Err(error) => {
            let code = error_code(&error);
            throw_pmml(env, code, format!("{context}: {error}"));
            0
        }
    }
}

/// Active input names via the Phase-1 core contract (`Session::inputs`):
/// ordered active `MiningSchema` fields, derived fields excluded.
fn input_names(session: &RSession) -> Vec<String> {
    session
        .inputs()
        .iter()
        .map(|info| info.name.clone())
        .collect()
}

/// Declared output names via `Session::outputs()`, or `["predictedValue"]`
/// when none are declared.
fn declared_output_names(session: &RSession) -> Vec<String> {
    let names: Vec<String> = session
        .outputs()
        .iter()
        .map(|info| info.name.clone())
        .collect();
    if names.is_empty() {
        vec!["predictedValue".to_string()]
    } else {
        names
    }
}

/// Flattened `(name, dataType, opType)` triples from the core metadata APIs.
fn node_info_triples(session: &RSession, inputs: bool) -> Vec<String> {
    let infos = if inputs {
        session.inputs()
    } else {
        session.outputs()
    };
    let mut triples = Vec::with_capacity(infos.len() * 3);
    for info in &infos {
        triples.extend([
            info.name.clone(),
            info.data_type.as_str().to_string(),
            info.op_type.as_str().to_string(),
        ]);
    }
    if triples.is_empty() && !inputs {
        triples.extend([
            "predictedValue".to_string(),
            "string".to_string(),
            "categorical".to_string(),
        ]);
    }
    triples
}

fn make_string_array<'local>(
    env: &mut JNIEnv<'local>,
    items: &[String],
) -> Result<JObjectArray<'local>, String> {
    let len = to_jsize(items.len())?;
    let array = env
        .new_object_array(len, "java/lang/String", JObject::null())
        .map_err(|e| format!("new String[{len}] failed: {e}"))?;
    for (index, item) in items.iter().enumerate() {
        let index = to_jsize(index)?;
        let value = env
            .new_string(item)
            .map_err(|e| format!("new_string failed: {e}"))?;
        env.set_object_array_element(&array, index, &value)
            .map_err(|e| format!("set element {index} failed: {e}"))?;
    }
    Ok(array)
}

/// Convert one Java input value. `env` is required mutable for JNI calls;
/// on error a pending Java exception may be present and the caller clears it
/// before throwing the `PmmlException`.
fn java_object_to_value(
    env: &mut JNIEnv,
    session: &RSession,
    name: &str,
    obj: &JObject,
) -> Result<Value, String> {
    if obj.is_null() {
        return Ok(Value::Missing);
    }
    // Boolean before Number/String: a Boolean is neither, and the contract
    // maps it to Continuous 1/0 (it is not a discrete symbol).
    if env
        .is_instance_of(obj, "java/lang/Boolean")
        .map_err(|e| format!("is_instance_of Boolean failed: {e}"))?
    {
        let value = env
            .call_method(obj, "booleanValue", "()Z", &[])
            .map_err(|e| format!("booleanValue failed: {e}"))?
            .z()
            .map_err(|e| format!("booleanValue result is not boolean: {e}"))?;
        return Ok(Value::Continuous(if value { 1.0 } else { 0.0 }));
    }
    if env
        .is_instance_of(obj, "java/lang/String")
        .map_err(|e| format!("is_instance_of String failed: {e}"))?
    {
        let string_obj: &JString = obj.into();
        let text: String = env
            .get_string(string_obj)
            .map_err(|e| format!("value for {name} is not a string: {e}"))?
            .into();
        return Ok(session.string_to_value(name, &text));
    }
    if env
        .is_instance_of(obj, "java/lang/Number")
        .map_err(|e| format!("is_instance_of Number failed: {e}"))?
    {
        let value = env
            .call_method(obj, "doubleValue", "()D", &[])
            .map_err(|e| format!("doubleValue failed: {e}"))?
            .d()
            .map_err(|e| format!("doubleValue result is not double: {e}"))?;
        return Ok(Value::Continuous(value));
    }
    Err(format!(
        "unsupported input type for {name}: expected Number/String/Boolean/null"
    ))
}

/// Convert one output `Value` to a Java object (`Double`/`String`/null);
/// discrete symbols resolve via `Session::symbol_name`.
fn value_to_java_object<'local>(
    env: &mut JNIEnv<'local>,
    session: &RSession,
    value: Option<Value>,
) -> Result<JObject<'local>, String> {
    match value {
        None | Some(Value::Missing) => Ok(JObject::null()),
        Some(Value::Continuous(f)) => {
            let boxed = env
                .call_static_method(
                    "java/lang/Double",
                    "valueOf",
                    "(D)Ljava/lang/Double;",
                    &[JValue::Double(f)],
                )
                .map_err(|e| format!("Double.valueOf failed: {e}"))?;
            boxed
                .l()
                .map_err(|e| format!("Double.valueOf result is not an object: {e}"))
        }
        Some(Value::Discrete(symbol)) => {
            let text = session
                .symbol_name(symbol)
                .map_or_else(|| format!("Symbol({})", symbol.0), ToOwned::to_owned);
            let string = env
                .new_string(text)
                .map_err(|e| format!("new_string failed: {e}"))?;
            Ok(string.into())
        }
    }
}

/// Deterministic output key order: requested order when filtered, otherwise
/// declared outputs first (in declaration order) then remaining row keys
/// sorted. Filtered-out keys are dropped here; requested-but-absent keys are
/// kept (their value becomes Java `null`).
fn ordered_output_keys(
    session: &RSession,
    row: &HashMap<String, Value>,
    filter: Option<&Vec<String>>,
) -> Vec<String> {
    if let Some(wanted) = filter {
        return wanted.clone();
    }
    let mut keys: Vec<String> = declared_output_names(session)
        .into_iter()
        .filter(|name| row.contains_key(name))
        .collect();
    let mut extra: Vec<String> = row
        .keys()
        .filter(|name| !keys.contains(name))
        .cloned()
        .collect();
    extra.sort();
    keys.append(&mut extra);
    keys
}

/// Read the parallel `names`/`values` arrays into one input row.
fn read_input_row(
    env: &mut JNIEnv,
    session: &RSession,
    names: &JObjectArray,
    values: &JObjectArray,
) -> Result<HashMap<String, Value>, String> {
    let names_len = env
        .get_array_length(names)
        .map_err(|e| format!("bad names array: {e}"))?;
    let values_len = env
        .get_array_length(values)
        .map_err(|e| format!("bad values array: {e}"))?;
    if names_len != values_len {
        return Err(format!(
            "names/values length mismatch ({names_len} vs {values_len})"
        ));
    }
    let mut input = HashMap::with_capacity(jsize_to_usize(names_len)?);
    for i in 0..names_len {
        let name_obj = env
            .get_object_array_element(names, i)
            .map_err(|e| format!("names[{i}]: {e}"))?;
        if name_obj.is_null() {
            return Err(format!("names[{i}] is null"));
        }
        let name_string: &JString = (&name_obj).into();
        let name: String = env
            .get_string(name_string)
            .map_err(|e| format!("names[{i}] is not a string: {e}"))?
            .into();
        let value_obj = env
            .get_object_array_element(values, i)
            .map_err(|e| format!("values[{i}]: {e}"))?;
        let value = java_object_to_value(env, session, &name, &value_obj)?;
        input.insert(name, value);
    }
    Ok(input)
}

/// Build the flat alternating `(name, value)` Java `Object[]` for `keys`.
fn build_output_array<'local>(
    env: &mut JNIEnv<'local>,
    session: &RSession,
    row: &HashMap<String, Value>,
    keys: &[String],
) -> Result<JObjectArray<'local>, String> {
    let flat_len = to_jsize(keys.len() * 2)?;
    let array = env
        .new_object_array(flat_len, "java/lang/Object", JObject::null())
        .map_err(|e| format!("new Object[] failed: {e}"))?;
    for (position, key) in keys.iter().enumerate() {
        let name_index = to_jsize(position * 2)?;
        let value_index = name_index + 1;
        let name_string = env
            .new_string(key)
            .map_err(|e| format!("new_string failed: {e}"))?;
        env.set_object_array_element(&array, name_index, &name_string)
            .map_err(|e| format!("set name failed: {e}"))?;
        let value = value_to_java_object(env, session, row.get(key).copied())?;
        env.set_object_array_element(&array, value_index, &value)
            .map_err(|e| format!("set value failed: {e}"))?;
    }
    Ok(array)
}

// ---------------------------------------------------------------------------
// PmmlEnv natives (class com.pmmlruntime.PmmlEnv)
// ---------------------------------------------------------------------------

/// Java: `private static native long nCreateEnv();`
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlEnv_nCreateEnv(
    _env: JNIEnv,
    _class: JClass,
) -> jlong {
    Box::into_raw(Box::new(REnv::new())) as jlong
}

/// Java: `private static native void nReleaseEnv(long handle);`
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlEnv_nReleaseEnv(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: inverse of `Box::into_raw` in `nCreateEnv`; Java zeroes its
    // handle before calling, so double-free cannot happen via the wrapper.
    // Sessions hold their own `Arc` clone of the env and stay valid.
    unsafe {
        let _ = Box::from_raw(handle as *mut REnv);
    }
}

// ---------------------------------------------------------------------------
// PmmlSession natives (class com.pmmlruntime.PmmlSession)
// ---------------------------------------------------------------------------

/// Create a session from a PMML file path, with session options.
///
/// Java: `nCreateSession(envHandle, path, graphLevel, intra, inter,
/// providers, configEntriesFlat)`. The env handle is a boxed `REnv` from
/// `PmmlEnv.nCreateEnv`; it is cloned into the session box. Threads /
/// providers / config entries are stored in the box (see
/// `StoredSessionOptions` INTEGRATION-TODO); the graph level is applied.
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlSession_nCreateSession(
    mut env: JNIEnv,
    _class: JClass,
    env_handle: jlong,
    path: JString,
    graph_level_code: jint,
    intra_op_num_threads: jint,
    inter_op_num_threads: jint,
    providers: JObjectArray,
    config_entries: JObjectArray,
) -> jlong {
    let path: String = match env.get_string(&path) {
        Ok(s) => s.into(),
        Err(e) => {
            throw_pmml(
                &mut env,
                ERR_INVALID_ARGUMENT,
                format!("nCreateSession: bad path string: {e}"),
            );
            return 0;
        }
    };
    let stored = match stored_options_from_java(
        &mut env,
        intra_op_num_threads,
        inter_op_num_threads,
        &providers,
        &config_entries,
    ) {
        Ok(stored) => stored,
        Err(e) => {
            throw_pmml(
                &mut env,
                ERR_INVALID_ARGUMENT,
                format!("nCreateSession: {e}"),
            );
            return 0;
        }
    };
    let renv = clone_env(env_handle);
    let options = core_options(&stored, graph_level_code);
    let result = RSession::from_file(&renv, &path, options);
    box_session(&mut env, renv, result, stored, "nCreateSession")
}

/// Create a session from PMML bytes, with session options.
///
/// Java: `nCreateSessionFromBytes(envHandle, bytes, graphLevel, intra, inter,
/// providers, configEntriesFlat)`.
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlSession_nCreateSessionFromBytes(
    mut env: JNIEnv,
    _class: JClass,
    env_handle: jlong,
    bytes: JByteArray,
    graph_level_code: jint,
    intra_op_num_threads: jint,
    inter_op_num_threads: jint,
    providers: JObjectArray,
    config_entries: JObjectArray,
) -> jlong {
    if bytes.is_null() {
        throw_pmml(
            &mut env,
            ERR_INVALID_ARGUMENT,
            "nCreateSessionFromBytes: bytes is null".to_string(),
        );
        return 0;
    }
    let stored = match stored_options_from_java(
        &mut env,
        intra_op_num_threads,
        inter_op_num_threads,
        &providers,
        &config_entries,
    ) {
        Ok(stored) => stored,
        Err(e) => {
            throw_pmml(
                &mut env,
                ERR_INVALID_ARGUMENT,
                format!("nCreateSessionFromBytes: {e}"),
            );
            return 0;
        }
    };
    let pmml = match env.convert_byte_array(&bytes) {
        Ok(bytes) => bytes,
        Err(e) => {
            throw_pmml(
                &mut env,
                ERR_INVALID_ARGUMENT,
                format!("nCreateSessionFromBytes: bad byte array: {e}"),
            );
            return 0;
        }
    };
    let renv = clone_env(env_handle);
    let options = core_options(&stored, graph_level_code);
    let result = RSession::from_bytes(&renv, &pmml, options);
    box_session(&mut env, renv, result, stored, "nCreateSessionFromBytes")
}

/// Score one row generically.
///
/// Java: `nRun(handle, String[] names, Object[] values, String[] outputNames)`
/// where `outputNames` may be `null` (all outputs). Returns a flat
/// `Object[]` alternating `name` (`String`) and value (`Double`/`String`/
/// `null`). Output filtering is post-run here; INTEGRATION-TODO: repoint at
/// `Session::run_with` when the core filter lands.
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlSession_nRun(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    names: JObjectArray,
    values: JObjectArray,
    output_names: JObjectArray,
) -> jobject {
    if handle == 0 {
        throw_pmml(
            &mut env,
            ERR_INVALID_ARGUMENT,
            "nRun: null session handle".to_string(),
        );
        return std::ptr::null_mut();
    }
    if names.is_null() || values.is_null() {
        throw_pmml(
            &mut env,
            ERR_INVALID_ARGUMENT,
            "nRun: names/values must not be null".to_string(),
        );
        return std::ptr::null_mut();
    }
    // SAFETY: handle came from `Box::into_raw` in `nCreateSession*` and is
    // only freed in `nRelease` after Java zeroes its handle on close().
    let session_handle = unsafe { &*(handle as *const SessionHandle) };
    let session = &session_handle.session;

    let input = match read_input_row(&mut env, session, &names, &values) {
        Ok(input) => input,
        Err(e) => {
            throw_pmml(&mut env, ERR_INVALID_ARGUMENT, format!("nRun: {e}"));
            return std::ptr::null_mut();
        }
    };

    let filter: Option<Vec<String>> = if output_names.is_null() {
        None
    } else {
        match string_array_to_vec(&mut env, &output_names, "nRun outputNames") {
            Ok(names) => Some(names),
            Err(e) => {
                throw_pmml(&mut env, ERR_INVALID_ARGUMENT, format!("nRun: {e}"));
                return std::ptr::null_mut();
            }
        }
    };

    let output_refs: Option<Vec<&str>> = filter
        .as_ref()
        .map(|names| names.iter().map(String::as_str).collect());
    let row = match session.run_with(
        &input as &dyn Batch,
        output_refs.as_deref(),
        &RunOptions::default(),
    ) {
        Ok(result) => {
            if let Some(row) = result.into_single() {
                row
            } else {
                throw_pmml(
                    &mut env,
                    ERR_INVALID_VALUE,
                    "nRun: empty result".to_string(),
                );
                return std::ptr::null_mut();
            }
        }
        Err(e) => {
            let code = error_code(&e);
            throw_pmml(&mut env, code, format!("nRun: {e}"));
            return std::ptr::null_mut();
        }
    };

    let keys = ordered_output_keys(session, &row, filter.as_ref());
    match build_output_array(&mut env, session, &row, &keys) {
        Ok(array) => array.into_raw(),
        Err(e) => {
            throw_pmml(&mut env, ERR_UNKNOWN, format!("nRun: {e}"));
            std::ptr::null_mut()
        }
    }
}

/// Active input names. Java: `nGetInputNames(handle) -> String[]`.
/// INTEGRATION-TODO: repoint at `Session::inputs()` when the core lands.
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlSession_nGetInputNames(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jobject {
    if handle == 0 {
        throw_pmml(
            &mut env,
            ERR_INVALID_ARGUMENT,
            "nGetInputNames: null session handle".to_string(),
        );
        return std::ptr::null_mut();
    }
    // SAFETY: see `nRun`.
    let session_handle = unsafe { &*(handle as *const SessionHandle) };
    match make_string_array(&mut env, &input_names(&session_handle.session)) {
        Ok(array) => array.into_raw(),
        Err(e) => {
            throw_pmml(&mut env, ERR_UNKNOWN, format!("nGetInputNames: {e}"));
            std::ptr::null_mut()
        }
    }
}

/// Declared output names. Java: `nGetOutputNames(handle) -> String[]`.
/// INTEGRATION-TODO: repoint at `Session::outputs()` when the core lands.
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlSession_nGetOutputNames(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jobject {
    if handle == 0 {
        throw_pmml(
            &mut env,
            ERR_INVALID_ARGUMENT,
            "nGetOutputNames: null session handle".to_string(),
        );
        return std::ptr::null_mut();
    }
    // SAFETY: see `nRun`.
    let session_handle = unsafe { &*(handle as *const SessionHandle) };
    match make_string_array(&mut env, &declared_output_names(&session_handle.session)) {
        Ok(array) => array.into_raw(),
        Err(e) => {
            throw_pmml(&mut env, ERR_UNKNOWN, format!("nGetOutputNames: {e}"));
            std::ptr::null_mut()
        }
    }
}

/// Flattened `(name, dataType, opType)` triples for inputs (`inputs=true`)
/// or outputs. Java: `nGetNodeInfos(handle, boolean) -> String[]`.
/// INTEGRATION-TODO: repoint at `Session::inputs()`/`outputs()` `NodeInfos`
/// when the core lands.
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlSession_nGetNodeInfos(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    inputs: jboolean,
) -> jobject {
    if handle == 0 {
        throw_pmml(
            &mut env,
            ERR_INVALID_ARGUMENT,
            "nGetNodeInfos: null session handle".to_string(),
        );
        return std::ptr::null_mut();
    }
    // SAFETY: see `nRun`.
    let session_handle = unsafe { &*(handle as *const SessionHandle) };
    let triples = node_info_triples(&session_handle.session, inputs != 0);
    match make_string_array(&mut env, &triples) {
        Ok(array) => array.into_raw(),
        Err(e) => {
            throw_pmml(&mut env, ERR_UNKNOWN, format!("nGetNodeInfos: {e}"));
            std::ptr::null_mut()
        }
    }
}

/// Free the boxed `SessionHandle`.
///
/// Java: `private static native void nRelease(long handle);`
#[no_mangle]
pub extern "system" fn Java_com_pmmlruntime_PmmlSession_nRelease(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: inverse of `Box::into_raw` in `nCreateSession*`; Java zeroes
    // its handle after `close()` so double-free cannot happen via the wrapper.
    unsafe {
        let _ = Box::from_raw(handle as *mut SessionHandle);
    }
}
