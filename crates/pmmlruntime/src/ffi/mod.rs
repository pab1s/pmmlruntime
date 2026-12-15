//! C ABI — versioned `PmmlApi` table over `include/pmml_runtime.h`.
//!
//! ORT-style: single `PmmlGetApi(version)` returns function-pointer table.
//! All language bindings (java/python/javascript) call through it.
//! Old `PmmlCreateEnv` shims kept for 0.1 compat.
//!
//! # Versioning (append-only)
//!
//! `PmmlApi` v1 layout is frozen: new slots are appended at the end of the
//! struct. `PmmlGetApi(1)` and `PmmlGetApi(2)` both return a table; the
//! `version` field matches the requested version (`1` or `2`), other
//! versions return `NULL`. Clients compiled against the v1 header must only
//! read the v1 prefix fields; v2 clients (header `PMML_API_VERSION == 2u`)
//! may also read the appended `RunBatchEx`/`SessionGetSymbolString` slots.
//!
//! Handles are opaque: `*mut PmmlEnv` is actually `Box<EnvHandle>` etc.
//! Status is heap-allocated `PmmlStatus` — NULL means OK (OrtStatus pattern).
//!
//! # Main types
//!
//! - [`PmmlApi`] — versioned function table (see `PmmlGetApi`)
//! - [`PmmlEnv`]/[`PmmlSession`]/[`PmmlSessionOptions`] — opaque handles
//! - [`PmmlStatus`] — error out-param, `NULL` is success, caller must `PmmlReleaseStatus`
//! - [`PmmlValue`] — C value (`Missing`/`Continuous`/`Discrete`)
//!
//! # Safety
//!
//! All `extern "C"` functions are `unsafe`. Callers must ensure `*mut`
//! args are valid, NUL-terminated `*const c_char` where required, and
//! `PmmlStatus` is released. See each function's `# Safety` section.
//!
//! # Examples
//!
//! ```no_run
//! use std::ffi::CString;
//! // C: const PmmlApi* api = PmmlGetApi(1); api->CreateEnv(...)
//! ```

#![allow(
    non_snake_case,
    clippy::not_unsafe_ptr_arg_deref,
    clippy::missing_safety_doc
)]

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr;

use crate::base::{PmmlError, SymbolId, Value};
use crate::session::{PmmlEnv as RustEnv, Session, SessionOptions};

// ---------------------------------------------------------------------------
// Enums — must match include/pmml_runtime.h
// ---------------------------------------------------------------------------

/// Graph optimization level for `PmmlSessionOptions`, mirrors `ORT`.
///
/// Controls how much the [`crate::ir::Ir`] is optimized before execution.
/// Maps to [`crate::session::GraphOptimizationLevel`] via
/// `SessionOptionsHandle::to_rust`.
///
/// # Examples
///
/// ```rust
/// use pmmlruntime::ffi::PmmlGraphOptimizationLevel;
/// let lvl = PmmlGraphOptimizationLevel::EnableBasic;
/// assert_eq!(lvl as i32, 1);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmmlGraphOptimizationLevel {
    /// Disable all optimizations (interpreter, minimal cold overhead).
    DisableAll = 0,
    /// Basic bytecode optimization — default.
    EnableBasic = 1,
    /// Extended optimizations (SIMD, batch) — reserved, currently no-op.
    EnableExtended = 2,
    /// All optimizations including future JIT — reserved, currently no-op.
    EnableAll = 3,
}

/// Log level for `PmmlEnv` and `PmmlSessionOptions`, mirrors `ORT`.
///
///
/// # Examples
///
/// ```
/// use pmmlruntime::ffi::PmmlLogLevel;
/// assert_eq!(PmmlLogLevel::Warning as i32, 2);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmmlLogLevel {
    /// Verbose (trace).
    Verbose = 0,
    /// Info.
    Info = 1,
    /// Warning — default.
    Warning = 2,
    /// Error.
    Error = 3,
    /// Fatal.
    Fatal = 4,
}

/// Error code returned via [`PmmlStatus`], mirrors `ORT` status.
///
/// `Ok` (0) means success (`NULL` `PmmlStatus`). Other codes map from
/// [`crate::base::PmmlError`] via `From<&PmmlError>`.
///
/// # Examples
///
/// ```
/// use pmmlruntime::ffi::PmmlErrorCode;
/// assert_eq!(PmmlErrorCode::Ok as i32, 0);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmmlErrorCode {
    /// Success — `NULL` status pointer.
    Ok = 0,
    /// Invalid argument (NULL pointer, out of range).
    InvalidArgument = 1,
    /// I/O error (file read).
    Io = 2,
    /// XML parse error.
    Parse = 3,
    /// Valid PMML but unsupported markup.
    UnsupportedMarkup = 4,
    /// Invalid value (type mismatch, coercion failure).
    InvalidValue = 5,
    /// Validation error (depth >512, file >100 MB, empty schema).
    Validation = 6,
    /// Out of memory.
    Oom = 7,
    /// Unknown error (`anyhow::Error` wrapper).
    Unknown = 8,
}

impl From<&PmmlError> for PmmlErrorCode {
    fn from(e: &PmmlError) -> Self {
        match e {
            PmmlError::Io(_) => Self::Io,
            PmmlError::ParseError { .. } => Self::Parse,
            PmmlError::UnsupportedMarkup(_) => Self::UnsupportedMarkup,
            PmmlError::InvalidValue(_) => Self::InvalidValue,
            PmmlError::TypeError(_) => Self::InvalidValue,
            PmmlError::ValidationError(_) => Self::Validation,
            PmmlError::ArithmeticOverflow(_) => Self::InvalidValue,
            PmmlError::MissingField(_) => Self::InvalidValue,
            PmmlError::Other(_) => Self::Unknown,
        }
    }
}

/// Tag for [`PmmlValue`], indicating which union field is active.
///
/// Mirrors `ORT` value tagging. `Missing` is explicit, not `NULL`, to keep
/// the C ABI `Copy` and avoid double wrapping.
///
/// # Examples
///
/// ```
/// use pmmlruntime::ffi::PmmlValueTag;
/// assert_eq!(PmmlValueTag::Missing as i32, 0);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmmlValueTag {
    /// Missing / invalid after `MiningSchema` handling.
    Missing = 0,
    /// Continuous `f64` in `PmmlValueData::continuous`.
    Continuous = 1,
    /// Discrete interned `SymbolId(u32)` in `PmmlValueData::discrete`.
    Discrete = 2,
}

/// Union for [`PmmlValue`] payload.
///
/// Active field is determined by [`PmmlValueTag`]. `Copy` so it can live in
/// the C ABI stack. Access via `unsafe` per `PmmlValueTag`.
///
/// # Safety
///
/// Reading `continuous` when `tag != Continuous` or `discrete` when
/// `tag != Discrete` is undefined behavior in C. Rust callers must match
/// on [`PmmlValueTag`] before accessing.
#[repr(C)]
#[derive(Clone, Copy)]
pub union PmmlValueData {
    /// Active when `tag == Continuous`.
    pub continuous: f64,
    /// Active when `tag == Discrete`; stores `SymbolId.0`.
    pub discrete: u32,
}

/// C value for scoring, tagged union of `Missing`/`Continuous`/`Discrete`.
///
/// Bridges [`crate::base::Value`] over the C ABI. Construct via
/// [`PmmlValue::missing`]/[`PmmlValue::continuous`]/[`PmmlValue::discrete`].
/// `Copy` so callers can stack-allocate `PmmlValue[num]` arrays for `Run`/`RunBatch`.
///
/// # Examples
///
/// ```
/// use pmmlruntime::ffi::{PmmlValue, PmmlValueTag};
/// let v = PmmlValue::continuous(1.5);
/// assert_eq!(v.tag, PmmlValueTag::Continuous);
/// ```
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PmmlValue {
    /// Discriminant for `data`.
    pub tag: PmmlValueTag,
    /// Payload; active field set by `tag`.
    pub data: PmmlValueData,
}

impl PmmlValue {
    /// Creates a `Missing` value.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::ffi::{PmmlValue, PmmlValueTag};
    /// let v = PmmlValue::missing();
    /// assert_eq!(v.tag, PmmlValueTag::Missing);
    /// ```
    pub fn missing() -> Self {
        Self {
            tag: PmmlValueTag::Missing,
            data: PmmlValueData { discrete: 0 },
        }
    }
    /// Creates a `Continuous(f64)` value.
    ///
    /// Takes the `v` finite `f64` and returns a [`PmmlValue`] with
    /// `tag == Continuous` and `data.continuous == v`.
    pub fn continuous(v: f64) -> Self {
        Self {
            tag: PmmlValueTag::Continuous,
            data: PmmlValueData { continuous: v },
        }
    }
    /// Creates a `Discrete(SymbolId)` value.
    ///
    /// Takes the `id` (`SymbolId.0`) and returns a [`PmmlValue`] with
    /// `tag == Discrete` and `data.discrete == id`.
    pub fn discrete(id: u32) -> Self {
        Self {
            tag: PmmlValueTag::Discrete,
            data: PmmlValueData { discrete: id },
        }
    }
}

fn pmml_value_to_value(v: PmmlValue) -> Value {
    unsafe {
        match v.tag {
            PmmlValueTag::Missing => Value::Missing,
            PmmlValueTag::Continuous => Value::Continuous(v.data.continuous),
            PmmlValueTag::Discrete => Value::Discrete(SymbolId(v.data.discrete)),
        }
    }
}

fn value_to_pmml_value(v: Value) -> PmmlValue {
    match v {
        Value::Missing => PmmlValue::missing(),
        Value::Continuous(f) => PmmlValue::continuous(f),
        Value::Discrete(SymbolId(id)) => PmmlValue::discrete(id),
    }
}

// ---------------------------------------------------------------------------
// Opaque handles
// ---------------------------------------------------------------------------

/// Opaque handle for `PmmlEnv` (C ABI).
///
/// Actually `Box<EnvHandle>`; fields are private. Created by `PmmlApi::CreateEnv`
/// and freed by `ReleaseEnv`. Do not dereference in C.
#[repr(C)]
pub struct PmmlEnv {
    _private: [u8; 0],
}
/// Opaque handle for `PmmlSession`.
///
/// Actually `Box<SessionHandle>`; caches `CString`s for `GetInputName` etc.
/// Pointers remain valid until `ReleaseSession`.
#[repr(C)]
pub struct PmmlSession {
    _private: [u8; 0],
}
/// Opaque handle for `PmmlSessionOptions`.
///
/// Actually `Box<SessionOptionsHandle>`; builder for `Session` creation.
#[repr(C)]
pub struct PmmlSessionOptions {
    _private: [u8; 0],
}
/// Opaque handle for `PmmlRunOptions`.
///
/// Actually `Box<RunOptionsHandle>`; per-run `tag`/`log_level`.
#[repr(C)]
pub struct PmmlRunOptions {
    _private: [u8; 0],
}
/// Opaque handle for `PmmlIoBinding`.
///
/// Actually `Box<IoBindingHandle>`; binds inputs/outputs for `RunWithBinding`.
#[repr(C)]
pub struct PmmlIoBinding {
    _private: [u8; 0],
}
/// Opaque handle for `PmmlStatus`.
///
/// Heap-allocated error; `NULL` means `Ok`. Caller must `PmmlReleaseStatus`.
/// Contains [`PmmlErrorCode`] and message.
#[repr(C)]
pub struct PmmlStatus {
    _private: [u8; 0],
}

// Internal heap types behind opaque pointers

struct EnvHandle {
    env: RustEnv,
}

struct SessionHandle {
    session: Session,
    // Cached CStrings for metadata — pointers returned by GetInputName etc remain valid
    // until Session is released (caller must not free).
    input_names: Vec<CString>,
    input_ptrs: Vec<*const c_char>,
    output_names: Vec<CString>,
    output_ptrs: Vec<*const c_char>,
    model_type: CString,
    // Dense `SymbolId.0 -> CString` cache for `SessionGetSymbolString`
    // (owned by the session; returned pointers remain valid until release).
    symbol_names: Vec<CString>,
    symbol_ptrs: Vec<*const c_char>,
}

struct SessionOptionsHandle {
    graph_level: PmmlGraphOptimizationLevel,
    intra_threads: i32,
    inter_threads: i32,
    log_level: PmmlLogLevel,
    configs: HashMap<String, String>,
    providers: Vec<(String, HashMap<String, String>)>,
}

impl Default for SessionOptionsHandle {
    fn default() -> Self {
        Self {
            graph_level: PmmlGraphOptimizationLevel::EnableBasic,
            intra_threads: 0,
            inter_threads: 0,
            log_level: PmmlLogLevel::Warning,
            configs: HashMap::new(),
            providers: vec![("CPU".into(), HashMap::new())],
        }
    }
}

impl SessionOptionsHandle {
    fn to_rust(&self) -> SessionOptions {
        // INTEGRATION-TODO (Phase 1 frozen contract): once core
        // `SessionOptions` gains `intra_op_num_threads`,
        // `inter_op_num_threads`, `providers`, and `config_entries`,
        // carry this handle's stored values into them here. Today the
        // core struct only has `graph_optimization_level`.
        let lvl = match self.graph_level {
            PmmlGraphOptimizationLevel::DisableAll => {
                crate::session::GraphOptimizationLevel::DisableAll
            }
            PmmlGraphOptimizationLevel::EnableBasic => {
                crate::session::GraphOptimizationLevel::EnableBasic
            }
            PmmlGraphOptimizationLevel::EnableExtended => {
                crate::session::GraphOptimizationLevel::EnableExtended
            }
            PmmlGraphOptimizationLevel::EnableAll => {
                crate::session::GraphOptimizationLevel::EnableAll
            }
        };
        SessionOptions::default().graph_optimization_level(lvl)
    }
}

struct RunOptionsHandle {
    tag: Option<CString>,
    log_level: PmmlLogLevel,
}

struct IoBindingHandle {
    inputs: HashMap<String, Value>,
    outputs: Vec<String>,
    last: Option<Vec<HashMap<String, Value>>>,
    // Whole-batch Arrow input bound via `BindInputArrow`. When present,
    // `RunWithBinding` scores this batch instead of the single-row
    // `inputs` map.
    arrow_batch: Option<arrow::record_batch::RecordBatch>,
}

struct StatusHandle {
    code: PmmlErrorCode,
    message: CString,
}

// ---------------------------------------------------------------------------
// Status helpers
// ---------------------------------------------------------------------------

fn make_status(code: PmmlErrorCode, msg: impl Into<String>) -> *mut PmmlStatus {
    let cstr = CString::new(msg.into())
        .unwrap_or_else(|_| CString::new("invalid status message").unwrap());
    let h = Box::new(StatusHandle {
        code,
        message: cstr,
    });
    Box::into_raw(h) as *mut PmmlStatus
}

fn status_from_error(e: PmmlError) -> *mut PmmlStatus {
    let code = PmmlErrorCode::from(&e);
    make_status(code, e.to_string())
}

fn status_invalid_arg(msg: impl Into<String>) -> *mut PmmlStatus {
    make_status(PmmlErrorCode::InvalidArgument, msg)
}

// ---------------------------------------------------------------------------
// Arrow forward decls (opaque)
// ---------------------------------------------------------------------------

/// Opaque handle for `ArrowArray` (C Data Interface).
///
/// Forward-declared for `RunArrow`/`BindInputArrow`; actual layout is `arrow-rs` FFI.
#[repr(C)]
pub struct ArrowArray {
    _private: [u8; 0],
}
/// Opaque handle for `ArrowSchema` (C Data Interface).
#[repr(C)]
pub struct ArrowSchema {
    _private: [u8; 0],
}

// ---------------------------------------------------------------------------
// Api table
// ---------------------------------------------------------------------------

/// Versioned function table returned by [`PmmlGetApi`].
///
/// Mirrors `OrtApi` — callers fetch `&PmmlApi` once and call through it.
/// V1 layout is frozen; fields are only ever appended at the end (`version`
/// is `1` for [`PmmlGetApi`]`(1)` clients, `2` for v2). All function pointers
/// are `Option` so a newer caller can detect missing slot as `None`.
/// Function type for the v2 `RunBatchEx` table slot (kept as an alias so
/// the `PmmlApi` field stays readable).
type RunBatchExFn = unsafe extern "C" fn(
    *mut PmmlSession,
    *const PmmlRunOptions,
    *const *const c_char,
    usize,
    *const PmmlValue,
    usize,
    usize,
    *const *const c_char,
    usize,
    *mut PmmlValue,
    *mut usize,
) -> *mut PmmlStatus;

#[repr(C)]
pub struct PmmlApi {
    pub version: u32,

    pub CreateEnv: Option<
        unsafe extern "C" fn(PmmlLogLevel, *const c_char, *mut *mut PmmlEnv) -> *mut PmmlStatus,
    >,
    pub ReleaseEnv: Option<unsafe extern "C" fn(*mut PmmlEnv)>,

    pub CreateSessionOptions:
        Option<unsafe extern "C" fn(*mut *mut PmmlSessionOptions) -> *mut PmmlStatus>,
    pub ReleaseSessionOptions: Option<unsafe extern "C" fn(*mut PmmlSessionOptions)>,
    pub SetGraphOptimizationLevel: Option<
        unsafe extern "C" fn(
            *mut PmmlSessionOptions,
            PmmlGraphOptimizationLevel,
        ) -> *mut PmmlStatus,
    >,
    pub SetIntraOpNumThreads:
        Option<unsafe extern "C" fn(*mut PmmlSessionOptions, i32) -> *mut PmmlStatus>,
    pub SetInterOpNumThreads:
        Option<unsafe extern "C" fn(*mut PmmlSessionOptions, i32) -> *mut PmmlStatus>,
    pub SetLogLevel:
        Option<unsafe extern "C" fn(*mut PmmlSessionOptions, PmmlLogLevel) -> *mut PmmlStatus>,
    pub AddSessionConfigEntry: Option<
        unsafe extern "C" fn(
            *mut PmmlSessionOptions,
            *const c_char,
            *const c_char,
        ) -> *mut PmmlStatus,
    >,
    pub AppendExecutionProvider: Option<
        unsafe extern "C" fn(
            *mut PmmlSessionOptions,
            *const c_char,
            *const *const c_char,
            *const *const c_char,
            usize,
        ) -> *mut PmmlStatus,
    >,

    pub CreateSession: Option<
        unsafe extern "C" fn(
            *const PmmlEnv,
            *const c_char,
            *const PmmlSessionOptions,
            *mut *mut PmmlSession,
        ) -> *mut PmmlStatus,
    >,
    pub CreateSessionFromArray: Option<
        unsafe extern "C" fn(
            *const PmmlEnv,
            *const c_void,
            usize,
            *const PmmlSessionOptions,
            *mut *mut PmmlSession,
        ) -> *mut PmmlStatus,
    >,
    pub ReleaseSession: Option<unsafe extern "C" fn(*mut PmmlSession)>,

    pub SessionGetInputCount:
        Option<unsafe extern "C" fn(*const PmmlSession, *mut usize) -> *mut PmmlStatus>,
    pub SessionGetInputName: Option<
        unsafe extern "C" fn(*const PmmlSession, usize, *mut *const c_char) -> *mut PmmlStatus,
    >,
    pub SessionGetOutputCount:
        Option<unsafe extern "C" fn(*const PmmlSession, *mut usize) -> *mut PmmlStatus>,
    pub SessionGetOutputName: Option<
        unsafe extern "C" fn(*const PmmlSession, usize, *mut *const c_char) -> *mut PmmlStatus,
    >,
    pub SessionGetModelType:
        Option<unsafe extern "C" fn(*const PmmlSession, *mut *const c_char) -> *mut PmmlStatus>,
    pub GetVersionString: Option<unsafe extern "C" fn() -> *const c_char>,

    pub SessionGetFieldId: Option<
        unsafe extern "C" fn(
            *const PmmlSession,
            *const c_char,
            *mut u32,
            *mut i32,
        ) -> *mut PmmlStatus,
    >,
    pub SessionGetSymbolId: Option<
        unsafe extern "C" fn(
            *const PmmlSession,
            *const c_char,
            *mut u32,
            *mut i32,
        ) -> *mut PmmlStatus,
    >,

    pub Run: Option<
        unsafe extern "C" fn(
            *mut PmmlSession,
            *const PmmlRunOptions,
            *const *const c_char,
            *const PmmlValue,
            usize,
            *const *const c_char,
            usize,
            *mut PmmlValue,
        ) -> *mut PmmlStatus,
    >,
    pub RunBatch: Option<
        unsafe extern "C" fn(
            *mut PmmlSession,
            *const PmmlRunOptions,
            *const *const c_char,
            *const PmmlValue,
            usize,
            usize,
            *mut PmmlValue,
            *mut usize,
        ) -> *mut PmmlStatus,
    >,
    pub RunArrow: Option<
        unsafe extern "C" fn(
            *mut PmmlSession,
            *const PmmlRunOptions,
            *const ArrowArray,
            *const ArrowSchema,
            *mut ArrowArray,
            *mut ArrowSchema,
        ) -> *mut PmmlStatus,
    >,

    pub CreateIoBinding:
        Option<unsafe extern "C" fn(*mut PmmlSession, *mut *mut PmmlIoBinding) -> *mut PmmlStatus>,
    pub ReleaseIoBinding: Option<unsafe extern "C" fn(*mut PmmlIoBinding)>,
    pub BindInput: Option<
        unsafe extern "C" fn(*mut PmmlIoBinding, *const c_char, PmmlValue) -> *mut PmmlStatus,
    >,
    pub BindInputArrow: Option<
        unsafe extern "C" fn(
            *mut PmmlIoBinding,
            *const c_char,
            *const ArrowArray,
            *const ArrowSchema,
        ) -> *mut PmmlStatus,
    >,
    pub BindOutput:
        Option<unsafe extern "C" fn(*mut PmmlIoBinding, *const c_char) -> *mut PmmlStatus>,
    pub RunWithBinding: Option<
        unsafe extern "C" fn(
            *mut PmmlSession,
            *const PmmlRunOptions,
            *mut PmmlIoBinding,
        ) -> *mut PmmlStatus,
    >,
    pub CopyBindingOutputsToCpu: Option<
        unsafe extern "C" fn(*mut PmmlIoBinding, *mut PmmlValue, *mut usize) -> *mut PmmlStatus,
    >,

    pub CreateRunOptions: Option<unsafe extern "C" fn(*mut *mut PmmlRunOptions) -> *mut PmmlStatus>,
    pub ReleaseRunOptions: Option<unsafe extern "C" fn(*mut PmmlRunOptions)>,
    pub SetRunTag:
        Option<unsafe extern "C" fn(*mut PmmlRunOptions, *const c_char) -> *mut PmmlStatus>,
    pub SetRunLogLevel:
        Option<unsafe extern "C" fn(*mut PmmlRunOptions, PmmlLogLevel) -> *mut PmmlStatus>,

    // --- v2 additions (append-only; v1 prefix above is frozen) ---
    /// Multi-output batch run: row-major `n_rows x n_cols` inputs filtered
    /// to `out_names`, written row-major `rows x n_out` into `out_flat`.
    /// `out_cells_inout` is the capacity in cells on entry and
    /// `rows * n_out` on success.
    pub RunBatchEx: Option<RunBatchExFn>,
    /// Resolve a `SymbolId` to its string. The returned pointer is owned by
    /// the session and must not be freed.
    pub SessionGetSymbolString: Option<
        unsafe extern "C" fn(*const PmmlSession, u32, *mut *const c_char) -> *mut PmmlStatus,
    >,
}

// ---------------------------------------------------------------------------
// Individual extern "C" impls
// ---------------------------------------------------------------------------

unsafe extern "C" fn api_CreateEnv(
    level: PmmlLogLevel,
    log_id: *const c_char,
    out: *mut *mut PmmlEnv,
) -> *mut PmmlStatus {
    if out.is_null() {
        return status_invalid_arg("CreateEnv: out is null");
    }
    let name = if log_id.is_null() {
        "pmml-runtime".to_string()
    } else {
        unsafe { CStr::from_ptr(log_id) }
            .to_string_lossy()
            .into_owned()
    };
    // log_level currently only influences name prefix; future: logger callback
    let _ = level;
    let h = Box::new(EnvHandle {
        env: RustEnv::with_name(name),
    });
    unsafe { *out = Box::into_raw(h) as *mut PmmlEnv };
    ptr::null_mut()
}

unsafe extern "C" fn api_ReleaseEnv(env: *mut PmmlEnv) {
    if env.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(env as *mut EnvHandle);
    }
}

unsafe extern "C" fn api_CreateSessionOptions(
    out: *mut *mut PmmlSessionOptions,
) -> *mut PmmlStatus {
    if out.is_null() {
        return status_invalid_arg("CreateSessionOptions: out is null");
    }
    let h = Box::new(SessionOptionsHandle::default());
    unsafe { *out = Box::into_raw(h) as *mut PmmlSessionOptions };
    ptr::null_mut()
}

unsafe extern "C" fn api_ReleaseSessionOptions(opts: *mut PmmlSessionOptions) {
    if opts.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(opts as *mut SessionOptionsHandle);
    }
}

unsafe extern "C" fn api_SetGraphOptimizationLevel(
    opts: *mut PmmlSessionOptions,
    lvl: PmmlGraphOptimizationLevel,
) -> *mut PmmlStatus {
    if opts.is_null() {
        return status_invalid_arg("SetGraphOptimizationLevel: opts is null");
    }
    unsafe { (*(opts as *mut SessionOptionsHandle)).graph_level = lvl };
    ptr::null_mut()
}

unsafe extern "C" fn api_SetIntraOpNumThreads(
    opts: *mut PmmlSessionOptions,
    n: i32,
) -> *mut PmmlStatus {
    if opts.is_null() {
        return status_invalid_arg("SetIntraOpNumThreads: opts null");
    }
    unsafe { (*(opts as *mut SessionOptionsHandle)).intra_threads = n };
    ptr::null_mut()
}

unsafe extern "C" fn api_SetInterOpNumThreads(
    opts: *mut PmmlSessionOptions,
    n: i32,
) -> *mut PmmlStatus {
    if opts.is_null() {
        return status_invalid_arg("SetInterOpNumThreads: opts null");
    }
    unsafe { (*(opts as *mut SessionOptionsHandle)).inter_threads = n };
    ptr::null_mut()
}

unsafe extern "C" fn api_SetLogLevel(
    opts: *mut PmmlSessionOptions,
    lvl: PmmlLogLevel,
) -> *mut PmmlStatus {
    if opts.is_null() {
        return status_invalid_arg("SetLogLevel: opts null");
    }
    unsafe { (*(opts as *mut SessionOptionsHandle)).log_level = lvl };
    ptr::null_mut()
}

unsafe extern "C" fn api_AddSessionConfigEntry(
    opts: *mut PmmlSessionOptions,
    key: *const c_char,
    value: *const c_char,
) -> *mut PmmlStatus {
    if opts.is_null() || key.is_null() || value.is_null() {
        return status_invalid_arg("AddSessionConfigEntry: null arg");
    }
    let k = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    let v = unsafe { CStr::from_ptr(value) }
        .to_string_lossy()
        .into_owned();
    unsafe {
        (*(opts as *mut SessionOptionsHandle)).configs.insert(k, v);
    }
    ptr::null_mut()
}

unsafe extern "C" fn api_AppendExecutionProvider(
    opts: *mut PmmlSessionOptions,
    name: *const c_char,
    keys: *const *const c_char,
    values: *const *const c_char,
    count: usize,
) -> *mut PmmlStatus {
    if opts.is_null() || name.is_null() {
        return status_invalid_arg("AppendExecutionProvider: null");
    }
    let n = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    // Only the CPU provider exists today; fail loudly on typos instead of
    // silently falling back (ORT fails loudly too).
    if n != "CPU" {
        return status_invalid_arg(format!("unknown execution provider '{n}' (available: CPU)"));
    }
    let mut map = HashMap::new();
    if !keys.is_null() && !values.is_null() {
        for i in 0..count {
            let k = unsafe { CStr::from_ptr(*keys.add(i)) }
                .to_string_lossy()
                .into_owned();
            let v = unsafe { CStr::from_ptr(*values.add(i)) }
                .to_string_lossy()
                .into_owned();
            map.insert(k, v);
        }
    }
    unsafe {
        (*(opts as *mut SessionOptionsHandle))
            .providers
            .push((n, map));
    }
    ptr::null_mut()
}

fn build_session_handle(session: Session) -> SessionHandle {
    // INTEGRATION-TODO (Phase 1 frozen contract): repoint the input/output
    // name lists below at `Session::inputs()` / `Session::outputs()` once
    // they land. Until then this reaches into `session.ir` directly.
    // Cache input/output names as CStrings for stable pointers
    // Input names: active fields from model; fallback to field_names if unknown
    let input_names: Vec<String> = {
        // Try active fields first (ordered), else all field_names
        let n = session.num_active_fields();
        if n > 0 {
            // We need to get active field names in order. Use field_names map but order is not defined.
            // Instead, collect from model's mining schema order via session's public API.
            // For now, collect all field_names sorted by FieldId, which matches lower's intern order for single model.
            // Better: use session.ir.field_names and filter via active fields length check: just return field_names values
            // We'll implement input_names as Vec of active field names derived from session's internal caches:
            // Since Session doesn't expose active list ordering directly via public API beyond num_active_fields,
            // we will expose all field_names as inputs for C — callers can query field_id to validate.
            let mut v: Vec<(u32, String)> = session
                .ir
                .field_names
                .iter()
                .map(|(fid, name)| (fid.0, name.clone()))
                .collect();
            v.sort_by_key(|(id, _)| *id);
            v.into_iter().map(|(_, n)| n).collect()
        } else {
            vec![]
        }
    };
    let input_cstr: Vec<CString> = input_names
        .into_iter()
        .map(|s| CString::new(s).unwrap())
        .collect();
    let input_ptrs: Vec<*const c_char> = input_cstr.iter().map(|c| c.as_ptr()).collect();

    let output_names: Vec<String> = if session.ir.model.output_fields().is_empty() {
        vec!["predictedValue".to_string()]
    } else {
        session
            .ir
            .model
            .output_fields()
            .iter()
            .map(|o| o.name.clone())
            .collect()
    };
    let output_cstr: Vec<CString> = output_names
        .into_iter()
        .map(|s| CString::new(s).unwrap())
        .collect();
    let output_ptrs: Vec<*const c_char> = output_cstr.iter().map(|c| c.as_ptr()).collect();

    let model_type = match &session.ir.model {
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
    // Dense `SymbolId -> CString` cache for `SessionGetSymbolString`.
    // INTEGRATION-TODO (Phase 1): repoint at `session.symbol_name(SymbolId)`
    // once it lands; until then read `session.ir.symbol_names`.
    let symbol_cstr: Vec<CString> = {
        let max_id = session
            .ir
            .symbol_names
            .keys()
            .map(|sid| sid.0)
            .max()
            .unwrap_or(0);
        let mut dense: Vec<CString> = Vec::with_capacity(
            usize::try_from(max_id).unwrap_or(0) + usize::from(!session.ir.symbol_names.is_empty()),
        );
        if !session.ir.symbol_names.is_empty() {
            for id in 0..=max_id {
                let s = session
                    .ir
                    .symbol_names
                    .get(&SymbolId(id))
                    .cloned()
                    .unwrap_or_default();
                dense.push(CString::new(s).unwrap_or_default());
            }
        }
        dense
    };
    let symbol_ptrs: Vec<*const c_char> = symbol_cstr.iter().map(|c| c.as_ptr()).collect();
    SessionHandle {
        session,
        input_names: input_cstr,
        input_ptrs,
        output_names: output_cstr,
        output_ptrs,
        model_type: CString::new(model_type).unwrap(),
        symbol_names: symbol_cstr,
        symbol_ptrs,
    }
}

// Helper to resolve SessionOptions handle -> Rust SessionOptions
fn resolve_options(opts: *const PmmlSessionOptions) -> SessionOptions {
    if opts.is_null() {
        return SessionOptions::default();
    }
    let h = unsafe { &*(opts as *const SessionOptionsHandle) };
    h.to_rust()
}

unsafe extern "C" fn api_CreateSession(
    env: *const PmmlEnv,
    path: *const c_char,
    opts: *const PmmlSessionOptions,
    out: *mut *mut PmmlSession,
) -> *mut PmmlStatus {
    if env.is_null() || path.is_null() || out.is_null() {
        return status_invalid_arg("CreateSession: null arg");
    }
    let rust_env = unsafe { &*(env as *const EnvHandle) };
    let cstr = unsafe { CStr::from_ptr(path) };
    let path_str = cstr.to_string_lossy().into_owned();
    let rust_opts = resolve_options(opts);
    match Session::from_file(&rust_env.env, &path_str, rust_opts) {
        Ok(sess) => {
            let h = Box::new(build_session_handle(sess));
            unsafe { *out = Box::into_raw(h) as *mut PmmlSession };
            ptr::null_mut()
        }
        Err(e) => status_from_error(e),
    }
}

unsafe extern "C" fn api_CreateSessionFromArray(
    env: *const PmmlEnv,
    bytes: *const c_void,
    len: usize,
    opts: *const PmmlSessionOptions,
    out: *mut *mut PmmlSession,
) -> *mut PmmlStatus {
    if env.is_null() || bytes.is_null() || out.is_null() {
        return status_invalid_arg("CreateSessionFromArray: null arg");
    }
    let rust_env = unsafe { &*(env as *const EnvHandle) };
    let slice = unsafe { std::slice::from_raw_parts(bytes as *const u8, len) };
    let rust_opts = resolve_options(opts);
    match Session::from_bytes(&rust_env.env, slice, rust_opts) {
        Ok(sess) => {
            let h = Box::new(build_session_handle(sess));
            unsafe { *out = Box::into_raw(h) as *mut PmmlSession };
            ptr::null_mut()
        }
        Err(e) => status_from_error(e),
    }
}

unsafe extern "C" fn api_ReleaseSession(sess: *mut PmmlSession) {
    if sess.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(sess as *mut SessionHandle);
    }
}

unsafe extern "C" fn api_SessionGetInputCount(
    sess: *const PmmlSession,
    out: *mut usize,
) -> *mut PmmlStatus {
    if sess.is_null() || out.is_null() {
        return status_invalid_arg("SessionGetInputCount: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    unsafe { *out = h.input_names.len() };
    ptr::null_mut()
}

unsafe extern "C" fn api_SessionGetInputName(
    sess: *const PmmlSession,
    idx: usize,
    out: *mut *const c_char,
) -> *mut PmmlStatus {
    if sess.is_null() || out.is_null() {
        return status_invalid_arg("SessionGetInputName: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    if idx >= h.input_ptrs.len() {
        return status_invalid_arg("SessionGetInputName: index out of range");
    }
    unsafe { *out = h.input_ptrs[idx] };
    ptr::null_mut()
}

unsafe extern "C" fn api_SessionGetOutputCount(
    sess: *const PmmlSession,
    out: *mut usize,
) -> *mut PmmlStatus {
    if sess.is_null() || out.is_null() {
        return status_invalid_arg("SessionGetOutputCount: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    unsafe { *out = h.output_names.len() };
    ptr::null_mut()
}

unsafe extern "C" fn api_SessionGetOutputName(
    sess: *const PmmlSession,
    idx: usize,
    out: *mut *const c_char,
) -> *mut PmmlStatus {
    if sess.is_null() || out.is_null() {
        return status_invalid_arg("SessionGetOutputName: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    if idx >= h.output_ptrs.len() {
        return status_invalid_arg("SessionGetOutputName: index out of range");
    }
    unsafe { *out = h.output_ptrs[idx] };
    ptr::null_mut()
}

unsafe extern "C" fn api_SessionGetModelType(
    sess: *const PmmlSession,
    out: *mut *const c_char,
) -> *mut PmmlStatus {
    if sess.is_null() || out.is_null() {
        return status_invalid_arg("SessionGetModelType: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    unsafe { *out = h.model_type.as_ptr() };
    ptr::null_mut()
}

static VERSION_CSTR: &str = env!("CARGO_PKG_VERSION");
static VERSION_CSTRING: std::sync::OnceLock<CString> = std::sync::OnceLock::new();

unsafe extern "C" fn api_GetVersionString() -> *const c_char {
    VERSION_CSTRING
        .get_or_init(|| CString::new(VERSION_CSTR).unwrap())
        .as_ptr()
}

unsafe extern "C" fn api_SessionGetFieldId(
    sess: *const PmmlSession,
    name: *const c_char,
    out: *mut u32,
    found: *mut i32,
) -> *mut PmmlStatus {
    if sess.is_null() || name.is_null() || out.is_null() || found.is_null() {
        return status_invalid_arg("SessionGetFieldId: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    let s = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    if let Some(fid) = h.session.field_id(&s) {
        unsafe {
            *out = fid.0;
            *found = 1
        };
    } else {
        unsafe { *found = 0 };
    }
    ptr::null_mut()
}

unsafe extern "C" fn api_SessionGetSymbolId(
    sess: *const PmmlSession,
    s: *const c_char,
    out: *mut u32,
    found: *mut i32,
) -> *mut PmmlStatus {
    if sess.is_null() || s.is_null() || out.is_null() || found.is_null() {
        return status_invalid_arg("SessionGetSymbolId: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    let st = unsafe { CStr::from_ptr(s) }.to_string_lossy();
    if let Some(sid) = h.session.symbol_id(&st) {
        unsafe {
            *out = sid.0;
            *found = 1
        };
    } else {
        unsafe { *found = 0 };
    }
    ptr::null_mut()
}

// Run: single row via names+values -> output values
unsafe extern "C" fn api_Run(
    sess: *mut PmmlSession,
    _run_opts: *const PmmlRunOptions,
    input_names: *const *const c_char,
    input_values: *const PmmlValue,
    input_count: usize,
    output_names: *const *const c_char,
    output_count: usize,
    output_values: *mut PmmlValue,
) -> *mut PmmlStatus {
    if sess.is_null() || output_values.is_null() {
        return status_invalid_arg("Run: null sess/output");
    }
    if input_count > 0 && (input_names.is_null() || input_values.is_null()) {
        return status_invalid_arg("Run: input null but count>0");
    }
    let h = unsafe { &mut *(sess as *mut SessionHandle) };
    // Build HashMap<String, Value> from C inputs
    let mut map = HashMap::new();
    for i in 0..input_count {
        let name = unsafe { CStr::from_ptr(*input_names.add(i)) }
            .to_string_lossy()
            .into_owned();
        let pv = unsafe { *input_values.add(i) };
        map.insert(name, pmml_value_to_value(pv));
    }
    // Use unified Batch: HashMap is Batch (1 row)
    let batch: &dyn crate::session::batch::Batch = &map as &dyn crate::session::batch::Batch;
    // Run
    let result = match h.session.run(batch) {
        Ok(r) => r,
        Err(e) => return status_from_error(e),
    };
    let rows = result.into_rows();
    if rows.is_empty() {
        return status_invalid_arg("Run: empty result");
    }
    let row = &rows[0];
    // If caller provided output_names, use them; else return all outputs (caller must have allocated enough)
    if !output_names.is_null() && output_count > 0 {
        for i in 0..output_count {
            let oname = unsafe { CStr::from_ptr(*output_names.add(i)) }
                .to_string_lossy()
                .into_owned();
            let v = row.get(&oname).copied().unwrap_or(Value::Missing);
            unsafe { *output_values.add(i) = value_to_pmml_value(v) };
        }
    } else {
        // No output_names: fill in order of session output_names
        let mut idx = 0usize;
        for name in h
            .output_ptrs
            .iter()
            .map(|p| unsafe { CStr::from_ptr(*p).to_string_lossy().into_owned() })
        {
            if idx >= output_count {
                break;
            }
            let v = row.get(&name).copied().unwrap_or(Value::Missing);
            unsafe { *output_values.add(idx) = value_to_pmml_value(v) };
            idx += 1;
        }
        // Also include predictedValue if not already
        if idx < output_count {
            if let Some(v) = row.get("predictedValue") {
                unsafe { *output_values.add(idx) = value_to_pmml_value(*v) };
            }
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn api_RunBatch(
    sess: *mut PmmlSession,
    _run_opts: *const PmmlRunOptions,
    input_names: *const *const c_char,
    flat_values: *const PmmlValue,
    n_rows: usize,
    n_cols: usize,
    out_flat: *mut PmmlValue,
    out_rows_inout: *mut usize,
) -> *mut PmmlStatus {
    if sess.is_null() || flat_values.is_null() || out_flat.is_null() || out_rows_inout.is_null() {
        return status_invalid_arg("RunBatch: null");
    }
    let h = unsafe { &mut *(sess as *mut SessionHandle) };
    let n_in = unsafe { *out_rows_inout };
    if n_in < n_rows {
        return status_invalid_arg("RunBatch: out buffer too small");
    }
    // Build Vec<HashMap> from flat row-major [rows][cols]
    let names: Vec<String> = (0..n_cols)
        .map(|i| unsafe {
            CStr::from_ptr(*input_names.add(i))
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let mut batch: Vec<HashMap<String, Value>> = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let mut m = HashMap::new();
        for (c, name) in names.iter().enumerate() {
            let pv = unsafe { *flat_values.add(r * n_cols + c) };
            m.insert(name.clone(), pmml_value_to_value(pv));
        }
        batch.push(m);
    }
    let result = match h.session.run(&batch as &dyn crate::session::batch::Batch) {
        Ok(r) => r,
        Err(e) => return status_from_error(e),
    };
    let rows = result.into_rows();
    // v1 contract: RunBatch returns one PmmlValue per row = predictedValue (single output).
    // For multi-output, callers loop Run per row. Signature stable (no ABI break).
    for (i, row) in rows.iter().enumerate() {
        let v = row.get("predictedValue").copied().unwrap_or(Value::Missing);
        unsafe { *out_flat.add(i) = value_to_pmml_value(v) };
    }
    unsafe { *out_rows_inout = rows.len() };
    ptr::null_mut()
}

unsafe extern "C" fn api_RunBatchEx(
    sess: *mut PmmlSession,
    _run_opts: *const PmmlRunOptions,
    in_names: *const *const c_char,
    n_in: usize,
    flat_values: *const PmmlValue,
    n_rows: usize,
    n_cols: usize,
    out_names: *const *const c_char,
    n_out: usize,
    out_flat: *mut PmmlValue,
    out_cells_inout: *mut usize,
) -> *mut PmmlStatus {
    if sess.is_null() || out_cells_inout.is_null() {
        return status_invalid_arg("RunBatchEx: null sess/out_cells");
    }
    if n_in != n_cols {
        return status_invalid_arg("RunBatchEx: n_in must equal n_cols");
    }
    if n_cols > 0 && (in_names.is_null() || flat_values.is_null()) {
        return status_invalid_arg("RunBatchEx: input null but n_cols>0");
    }
    if n_rows > 0 && n_cols > 0 && flat_values.is_null() {
        return status_invalid_arg("RunBatchEx: flat_values null");
    }
    let h = unsafe { &mut *(sess as *mut SessionHandle) };
    // Resolve effective output names: caller list, else session outputs.
    let eff_out: Vec<String> = if !out_names.is_null() && n_out > 0 {
        let mut v = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let p = unsafe { *out_names.add(i) };
            if p.is_null() {
                return status_invalid_arg("RunBatchEx: out_names entry null");
            }
            v.push(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned());
        }
        v
    } else {
        h.output_names
            .iter()
            .map(|c| c.to_string_lossy().into_owned())
            .collect()
    };
    let needed = match n_rows.checked_mul(eff_out.len()) {
        Some(n) => n,
        None => return status_invalid_arg("RunBatchEx: cell count overflow"),
    };
    let capacity = unsafe { *out_cells_inout };
    if capacity < needed {
        return status_invalid_arg(format!(
            "RunBatchEx: out buffer too small (capacity {capacity} cells, need {needed})"
        ));
    }
    if needed > 0 && out_flat.is_null() {
        return status_invalid_arg("RunBatchEx: out_flat null");
    }
    if n_rows == 0 || eff_out.is_empty() {
        unsafe { *out_cells_inout = 0 };
        return ptr::null_mut();
    }
    let mut names: Vec<String> = Vec::with_capacity(n_cols);
    for i in 0..n_cols {
        let p = unsafe { *in_names.add(i) };
        if p.is_null() {
            return status_invalid_arg("RunBatchEx: in_names entry null");
        }
        names.push(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned());
    }
    let mut batch: Vec<HashMap<String, Value>> = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let mut m = HashMap::new();
        for (c, name) in names.iter().enumerate() {
            let pv = unsafe { *flat_values.add(r * n_cols + c) };
            m.insert(name.clone(), pmml_value_to_value(pv));
        }
        batch.push(m);
    }
    let result = match h.session.run(&batch as &dyn crate::session::batch::Batch) {
        Ok(r) => r,
        Err(e) => return status_from_error(e),
    };
    let rows = result.into_rows();
    let n_out_eff = eff_out.len();
    for (r, row) in rows.iter().enumerate() {
        for (c, name) in eff_out.iter().enumerate() {
            let v = row.get(name).copied().unwrap_or(Value::Missing);
            unsafe { *out_flat.add(r * n_out_eff + c) = value_to_pmml_value(v) };
        }
    }
    unsafe { *out_cells_inout = rows.len() * n_out_eff };
    ptr::null_mut()
}

unsafe extern "C" fn api_SessionGetSymbolString(
    sess: *const PmmlSession,
    symbol: u32,
    out: *mut *const c_char,
) -> *mut PmmlStatus {
    if sess.is_null() || out.is_null() {
        return status_invalid_arg("SessionGetSymbolString: null");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    let idx = symbol as usize;
    if idx >= h.symbol_ptrs.len() {
        unsafe { *out = ptr::null() };
        return status_invalid_arg(format!(
            "SessionGetSymbolString: symbol {symbol} out of range"
        ));
    }
    unsafe { *out = h.symbol_ptrs[idx] };
    ptr::null_mut()
}

// ---------------------------------------------------------------------------
// Arrow C Data Interface helpers (arrow-rs `ffi` feature)
// ---------------------------------------------------------------------------

/// Import a `RecordBatch` from C Data Interface pointers.
///
/// The array struct is *moved* out of the caller's storage (per the C Data
/// Interface move semantics, the caller's `release` is set to `NULL`); the
/// schema is only borrowed. The import is wrapped in `catch_unwind` so a
/// malformed producer struct surfaces as an error string instead of
/// unwinding across the C boundary.
///
/// # Errors
///
/// Returns `Err(String)` on any import failure (non-struct input, schema
/// mismatch, malformed buffers).
fn import_record_batch(
    array: *const ArrowArray,
    schema: *const ArrowSchema,
) -> Result<arrow::record_batch::RecordBatch, String> {
    use arrow::datatypes::Schema;
    use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<arrow::record_batch::RecordBatch, String> {
            // SAFETY: caller guarantees `array` points at a valid, movable
            // `FFI_ArrowArray` and `schema` at a valid `FFI_ArrowSchema`.
            let ffi_array = unsafe { FFI_ArrowArray::from_raw(array as *mut FFI_ArrowArray) };
            let schema_ref = unsafe { &*(schema as *const FFI_ArrowSchema) };
            let mut data = unsafe { arrow::ffi::from_ffi(ffi_array, schema_ref) }
                .map_err(|e| e.to_string())?;
            if !matches!(data.data_type(), arrow::datatypes::DataType::Struct(_)) {
                return Err("expected Struct (RecordBatch) input".to_string());
            }
            let row_count = data.len();
            // StructArray does not embed schema metadata; take the schema from
            // the producer struct verbatim.
            let out_schema =
                std::sync::Arc::new(Schema::try_from(schema_ref).map_err(|e| e.to_string())?);
            data.align_buffers();
            let array = arrow::array::StructArray::from(data);
            let (_fields, columns, nulls) = array.into_parts();
            if nulls.is_some_and(|n| n.null_count() > 0) {
                return Err("nullable Struct input is not a RecordBatch".to_string());
            }
            let options =
                arrow::record_batch::RecordBatchOptions::default().with_row_count(Some(row_count));
            arrow::record_batch::RecordBatch::try_new_with_options(out_schema, columns, &options)
                .map_err(|e| e.to_string())
        },
    ));
    match caught {
        Ok(r) => r,
        Err(_) => Err("malformed Arrow C Data Interface input".to_string()),
    }
}

/// Export a `RecordBatch` into caller-provided C Data Interface structs.
///
/// Ownership of the written structs (including their `release` callbacks)
/// transfers to the caller, who must release them when done.
///
/// # Errors
///
/// Returns `Err(String)` if the schema/array cannot be exported.
fn export_record_batch(
    batch: &arrow::record_batch::RecordBatch,
    out_array: *mut ArrowArray,
    out_schema: *mut ArrowSchema,
) -> Result<(), String> {
    use arrow::array::{Array, StructArray};
    use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
    let struct_array = StructArray::from(batch.clone());
    let data = struct_array.to_data();
    let ffi_array = FFI_ArrowArray::new(&data);
    let ffi_schema =
        FFI_ArrowSchema::try_from(batch.schema().as_ref()).map_err(|e| e.to_string())?;
    // SAFETY: caller guarantees both out-pointers are valid, writable,
    // properly aligned C Data Interface structs. Ownership moves into them.
    unsafe {
        ptr::write(out_array as *mut FFI_ArrowArray, ffi_array);
        ptr::write(out_schema as *mut FFI_ArrowSchema, ffi_schema);
    }
    Ok(())
}

/// Build the Arrow output batch for `RunArrow`: one column per session
/// output field (plus `predictedValue` when present in the rows but not a
/// declared output). `Continuous` -> `Float64`, `Discrete` -> `Utf8`
/// (resolved via the IR symbol table), `Missing` -> null.
///
/// # Errors
///
/// Returns `Err(String)` if the batch cannot be constructed.
fn rows_to_record_batch(
    rows: &[HashMap<String, Value>],
    h: &SessionHandle,
) -> Result<arrow::record_batch::RecordBatch, String> {
    let mut columns: Vec<String> = h
        .output_names
        .iter()
        .map(|c| c.to_string_lossy().into_owned())
        .collect();
    let has_predicted = rows.iter().any(|r| r.contains_key("predictedValue"));
    if has_predicted && !columns.iter().any(|c| c == "predictedValue") {
        columns.push("predictedValue".to_string());
    }
    if columns.is_empty() {
        columns.push("predictedValue".to_string());
    }
    let fields: Vec<arrow::datatypes::Field> = columns
        .iter()
        .map(|name| {
            let is_discrete = rows
                .iter()
                .any(|r| matches!(r.get(name), Some(Value::Discrete(_))));
            arrow::datatypes::Field::new(
                name.clone(),
                if is_discrete {
                    arrow::datatypes::DataType::Utf8
                } else {
                    arrow::datatypes::DataType::Float64
                },
                true,
            )
        })
        .collect();
    let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(fields));
    // INTEGRATION-TODO (Phase 1): repoint discrete resolution at
    // `session.symbol_name(SymbolId)` once it lands.
    crate::session::arrow::value_maps_to_record_batch(
        rows,
        schema,
        Some(&h.session.ir.symbol_names),
    )
}

unsafe extern "C" fn api_RunArrow(
    sess: *mut PmmlSession,
    _run_opts: *const PmmlRunOptions,
    in_array: *const ArrowArray,
    in_schema: *const ArrowSchema,
    out_array: *mut ArrowArray,
    out_schema: *mut ArrowSchema,
) -> *mut PmmlStatus {
    if sess.is_null()
        || in_array.is_null()
        || in_schema.is_null()
        || out_array.is_null()
        || out_schema.is_null()
    {
        return status_invalid_arg("RunArrow: null arg");
    }
    let h = unsafe { &*(sess as *const SessionHandle) };
    let input = match import_record_batch(in_array, in_schema) {
        Ok(b) => b,
        Err(e) => return status_invalid_arg(format!("RunArrow: {e}")),
    };
    // INTEGRATION-TODO (Phase 1): use `run_with` + core `RunOptions` once
    // they land; direct `Session::run` until then.
    let result = match h.session.run(&input as &dyn crate::session::batch::Batch) {
        Ok(r) => r,
        Err(e) => return status_from_error(e),
    };
    let rows = result.into_rows();
    let out_batch = match rows_to_record_batch(&rows, h) {
        Ok(b) => b,
        Err(e) => {
            return make_status(PmmlErrorCode::InvalidValue, format!("RunArrow: {e}"));
        }
    };
    match export_record_batch(&out_batch, out_array, out_schema) {
        Ok(()) => ptr::null_mut(),
        Err(e) => make_status(PmmlErrorCode::InvalidValue, format!("RunArrow export: {e}")),
    }
}

unsafe extern "C" fn api_CreateIoBinding(
    sess: *mut PmmlSession,
    out: *mut *mut PmmlIoBinding,
) -> *mut PmmlStatus {
    if sess.is_null() || out.is_null() {
        return status_invalid_arg("CreateIoBinding: null");
    }
    let h = Box::new(IoBindingHandle {
        inputs: HashMap::new(),
        outputs: Vec::new(),
        last: None,
        arrow_batch: None,
    });
    unsafe { *out = Box::into_raw(h) as *mut PmmlIoBinding };
    let _ = sess;
    ptr::null_mut()
}

unsafe extern "C" fn api_ReleaseIoBinding(b: *mut PmmlIoBinding) {
    if b.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(b as *mut IoBindingHandle);
    }
}

unsafe extern "C" fn api_BindInput(
    b: *mut PmmlIoBinding,
    name: *const c_char,
    value: PmmlValue,
) -> *mut PmmlStatus {
    if b.is_null() || name.is_null() {
        return status_invalid_arg("BindInput: null");
    }
    let h = unsafe { &mut *(b as *mut IoBindingHandle) };
    let n = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    h.inputs.insert(n, pmml_value_to_value(value));
    ptr::null_mut()
}

unsafe extern "C" fn api_BindInputArrow(
    b: *mut PmmlIoBinding,
    _name: *const c_char,
    array: *const ArrowArray,
    schema: *const ArrowSchema,
) -> *mut PmmlStatus {
    if b.is_null() || _name.is_null() || array.is_null() || schema.is_null() {
        return status_invalid_arg("BindInputArrow: null arg");
    }
    // The whole `RecordBatch` is stored as the binding input (`name` is
    // accepted for ORT-shape compatibility and currently unused beyond
    // validation). The array struct is moved, as in `RunArrow`.
    let batch = match import_record_batch(array, schema) {
        Ok(batch) => batch,
        Err(e) => return status_invalid_arg(format!("BindInputArrow: {e}")),
    };
    let h = unsafe { &mut *(b as *mut IoBindingHandle) };
    h.arrow_batch = Some(batch);
    ptr::null_mut()
}

unsafe extern "C" fn api_BindOutput(b: *mut PmmlIoBinding, name: *const c_char) -> *mut PmmlStatus {
    if b.is_null() || name.is_null() {
        return status_invalid_arg("BindOutput: null");
    }
    let h = unsafe { &mut *(b as *mut IoBindingHandle) };
    let n = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    h.outputs.push(n);
    ptr::null_mut()
}

unsafe extern "C" fn api_RunWithBinding(
    sess: *mut PmmlSession,
    _run_opts: *const PmmlRunOptions,
    binding: *mut PmmlIoBinding,
) -> *mut PmmlStatus {
    if sess.is_null() || binding.is_null() {
        return status_invalid_arg("RunWithBinding: null");
    }
    let h = unsafe { &mut *(sess as *mut SessionHandle) };
    let b = unsafe { &mut *(binding as *mut IoBindingHandle) };
    // INTEGRATION-TODO (Phase 1): use core `IoBinding`/`run_with` once they
    // land. Until then: Arrow-bound batch when present, else the
    // single-row `BindInput` map.
    let result = if let Some(batch) = &b.arrow_batch {
        match h.session.run(batch as &dyn crate::session::batch::Batch) {
            Ok(r) => r,
            Err(e) => return status_from_error(e),
        }
    } else {
        let map = b.inputs.clone();
        match h.session.run(&map as &dyn crate::session::batch::Batch) {
            Ok(r) => r,
            Err(e) => return status_from_error(e),
        }
    };
    b.last = Some(result.into_rows());
    ptr::null_mut()
}

unsafe extern "C" fn api_CopyBindingOutputsToCpu(
    binding: *mut PmmlIoBinding,
    out_flat: *mut PmmlValue,
    out_count: *mut usize,
) -> *mut PmmlStatus {
    if binding.is_null() || out_flat.is_null() || out_count.is_null() {
        return status_invalid_arg("CopyBindingOutputsToCpu: null");
    }
    let b = unsafe { &*(binding as *mut IoBindingHandle) };
    let rows = match b.last.as_ref() {
        Some(r) => r,
        None => return status_invalid_arg("CopyBindingOutputsToCpu: no run yet"),
    };
    if rows.is_empty() {
        unsafe { *out_count = 0 };
        return ptr::null_mut();
    }
    // Column order: explicit `BindOutput` order, else sorted row keys
    // (deterministic across rows; the previous single-row code used
    // arbitrary `HashMap` iteration order).
    let want: Vec<String> = if b.outputs.is_empty() {
        let mut keys: Vec<String> = rows[0].keys().cloned().collect();
        keys.sort();
        keys
    } else {
        b.outputs.clone()
    };
    let needed = match rows.len().checked_mul(want.len()) {
        Some(n) => n,
        None => return status_invalid_arg("CopyBindingOutputsToCpu: cell count overflow"),
    };
    let capacity = unsafe { *out_count };
    if capacity < needed {
        return status_invalid_arg(format!(
            "CopyBindingOutputsToCpu: buffer too small (capacity {capacity} cells, need {needed})"
        ));
    }
    // Multi-row row-major: cell (r, c) at `r * n_out + c`.
    let n_out = want.len();
    for (r, row) in rows.iter().enumerate() {
        for (c, name) in want.iter().enumerate() {
            let v = row.get(name).copied().unwrap_or(Value::Missing);
            unsafe { *out_flat.add(r * n_out + c) = value_to_pmml_value(v) };
        }
    }
    unsafe { *out_count = needed };
    ptr::null_mut()
}

unsafe extern "C" fn api_CreateRunOptions(out: *mut *mut PmmlRunOptions) -> *mut PmmlStatus {
    if out.is_null() {
        return status_invalid_arg("CreateRunOptions: null");
    }
    let h = Box::new(RunOptionsHandle {
        tag: None,
        log_level: PmmlLogLevel::Warning,
    });
    unsafe { *out = Box::into_raw(h) as *mut PmmlRunOptions };
    ptr::null_mut()
}

unsafe extern "C" fn api_ReleaseRunOptions(opts: *mut PmmlRunOptions) {
    if opts.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(opts as *mut RunOptionsHandle);
    }
}

unsafe extern "C" fn api_SetRunTag(
    opts: *mut PmmlRunOptions,
    tag: *const c_char,
) -> *mut PmmlStatus {
    if opts.is_null() || tag.is_null() {
        return status_invalid_arg("SetRunTag: null");
    }
    let s = unsafe { CStr::from_ptr(tag) }
        .to_string_lossy()
        .into_owned();
    let c = CString::new(s).unwrap();
    unsafe { (*(opts as *mut RunOptionsHandle)).tag = Some(c) };
    ptr::null_mut()
}

unsafe extern "C" fn api_SetRunLogLevel(
    opts: *mut PmmlRunOptions,
    lvl: PmmlLogLevel,
) -> *mut PmmlStatus {
    if opts.is_null() {
        return status_invalid_arg("SetRunLogLevel: null");
    }
    unsafe { (*(opts as *mut RunOptionsHandle)).log_level = lvl };
    ptr::null_mut()
}

// ---------------------------------------------------------------------------
// Status API (standalone, not in table)
// ---------------------------------------------------------------------------

/// Returns the [`PmmlErrorCode`] for a `PmmlStatus`.
///
/// Takes the `status` pointer returned by any `PmmlApi` call; `NULL` means
/// [`PmmlErrorCode::Ok`]. Does not free `status`; caller must still
/// `PmmlReleaseStatus`.
///
/// # Safety
///
/// `status` if non-null must be a valid `*const PmmlStatus` from `make_status`.
#[no_mangle]
pub unsafe extern "C" fn PmmlGetErrorCode(status: *const PmmlStatus) -> PmmlErrorCode {
    if status.is_null() {
        return PmmlErrorCode::Ok;
    }
    let h = &*(status as *const StatusHandle);
    h.code
}

/// Returns the error message `*const c_char` for a `PmmlStatus`.
///
/// Takes the `status` pointer; returns `NULL` if `status` is `NULL`.
/// The returned pointer is valid until `PmmlReleaseStatus(status)`.
///
/// # Safety
///
/// `status` if non-null must be valid `*const PmmlStatus`.
#[no_mangle]
pub unsafe extern "C" fn PmmlGetErrorMessage(status: *const PmmlStatus) -> *const c_char {
    if status.is_null() {
        return ptr::null();
    }
    let h = &*(status as *const StatusHandle);
    h.message.as_ptr()
}

/// Frees a `PmmlStatus` heap allocation.
///
/// Takes the `status` `*mut PmmlStatus` from any failing API call; `NULL` is
/// a no-op. Must be called exactly once per non-null status.
///
/// # Safety
///
/// `status` if non-null must be the box pointer from `make_status` and not
/// be used after this call.
#[no_mangle]
pub unsafe extern "C" fn PmmlReleaseStatus(status: *mut PmmlStatus) {
    if status.is_null() {
        return;
    }
    let _ = Box::from_raw(status as *mut StatusHandle);
}

// ---------------------------------------------------------------------------
// Global Api table
// ---------------------------------------------------------------------------

const fn make_pmml_api(version: u32) -> PmmlApi {
    PmmlApi {
        version,
        CreateEnv: Some(api_CreateEnv),
        ReleaseEnv: Some(api_ReleaseEnv),
        CreateSessionOptions: Some(api_CreateSessionOptions),
        ReleaseSessionOptions: Some(api_ReleaseSessionOptions),
        SetGraphOptimizationLevel: Some(api_SetGraphOptimizationLevel),
        SetIntraOpNumThreads: Some(api_SetIntraOpNumThreads),
        SetInterOpNumThreads: Some(api_SetInterOpNumThreads),
        SetLogLevel: Some(api_SetLogLevel),
        AddSessionConfigEntry: Some(api_AddSessionConfigEntry),
        AppendExecutionProvider: Some(api_AppendExecutionProvider),
        CreateSession: Some(api_CreateSession),
        CreateSessionFromArray: Some(api_CreateSessionFromArray),
        ReleaseSession: Some(api_ReleaseSession),
        SessionGetInputCount: Some(api_SessionGetInputCount),
        SessionGetInputName: Some(api_SessionGetInputName),
        SessionGetOutputCount: Some(api_SessionGetOutputCount),
        SessionGetOutputName: Some(api_SessionGetOutputName),
        SessionGetModelType: Some(api_SessionGetModelType),
        GetVersionString: Some(api_GetVersionString),
        SessionGetFieldId: Some(api_SessionGetFieldId),
        SessionGetSymbolId: Some(api_SessionGetSymbolId),
        Run: Some(api_Run),
        RunBatch: Some(api_RunBatch),
        RunArrow: Some(api_RunArrow),
        CreateIoBinding: Some(api_CreateIoBinding),
        ReleaseIoBinding: Some(api_ReleaseIoBinding),
        BindInput: Some(api_BindInput),
        BindInputArrow: Some(api_BindInputArrow),
        BindOutput: Some(api_BindOutput),
        RunWithBinding: Some(api_RunWithBinding),
        CopyBindingOutputsToCpu: Some(api_CopyBindingOutputsToCpu),
        CreateRunOptions: Some(api_CreateRunOptions),
        ReleaseRunOptions: Some(api_ReleaseRunOptions),
        SetRunTag: Some(api_SetRunTag),
        SetRunLogLevel: Some(api_SetRunLogLevel),
        RunBatchEx: Some(api_RunBatchEx),
        SessionGetSymbolString: Some(api_SessionGetSymbolString),
    }
}

static PMML_API_V1: PmmlApi = make_pmml_api(1);
static PMML_API_V2: PmmlApi = make_pmml_api(2);

/// Returns the global [`PmmlApi`] table for `version`.
///
/// Takes the `version` (`1` and `2` are supported; the returned table's
/// `version` field matches the request). Returns `NULL` if `version` is
/// unsupported. The returned pointer is `'static` and does not need freeing.
/// V1-layout clients must only read the v1 prefix fields of the table.
#[no_mangle]
pub extern "C" fn PmmlGetApi(version: u32) -> *const PmmlApi {
    match version {
        1 => &PMML_API_V1 as *const PmmlApi,
        2 => &PMML_API_V2 as *const PmmlApi,
        _ => ptr::null(),
    }
}

// ---------------------------------------------------------------------------
// Deprecated shims (0.1 compat) — call through table
// ---------------------------------------------------------------------------

/// Creates a `PmmlEnv` — deprecated shim for 0.1 compat.
///
/// Takes the `env_out` out-param (non-null). Returns `PmmlErrorCode` as `i32`.
/// Prefer `PmmlGetApi(1)->CreateEnv` via the table.
///
/// # Safety
///
/// `env_out` must be valid non-null `*mut *mut PmmlEnv`.
///
/// # Deprecated
///
/// Use `PmmlApi::CreateEnv` via `PmmlGetApi`.
#[no_mangle]
pub unsafe extern "C" fn PmmlCreateEnv(env_out: *mut *mut PmmlEnv) -> i32 {
    if env_out.is_null() {
        return PmmlErrorCode::InvalidArgument as i32;
    }
    let api = PmmlGetApi(1);
    if api.is_null() {
        return PmmlErrorCode::Unknown as i32;
    }
    let mut env: *mut PmmlEnv = ptr::null_mut();
    let status = ((*api).CreateEnv.unwrap())(PmmlLogLevel::Warning, ptr::null(), &mut env);
    if !status.is_null() {
        PmmlReleaseStatus(status);
        return PmmlErrorCode::Unknown as i32;
    }
    *env_out = env;
    PmmlErrorCode::Ok as i32
}

/// Releases a `PmmlEnv` — deprecated shim.
///
/// Takes the `env` pointer from `PmmlCreateEnv`; `NULL` is a no-op.
///
/// # Safety
///
/// `env` if non-null must be from `PmmlCreateEnv`.
#[no_mangle]
pub unsafe extern "C" fn PmmlReleaseEnv(env: *mut PmmlEnv) {
    let api = PmmlGetApi(1);
    if api.is_null() || env.is_null() {
        return;
    }
    if let Some(f) = (*api).ReleaseEnv {
        f(env)
    }
}

/// Creates a `PmmlSession` from file — deprecated shim.
///
/// Takes the `env`, NUL-terminated `path`, and `session_out` out-param.
/// Returns `PmmlErrorCode` as `i32`.
///
/// # Safety
///
/// `env`, `path`, `session_out` must be valid non-null pointers; `path`
/// must be NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn PmmlCreateSession(
    env: *mut PmmlEnv,
    path: *const c_char,
    session_out: *mut *mut PmmlSession,
) -> i32 {
    if env.is_null() || path.is_null() || session_out.is_null() {
        return PmmlErrorCode::InvalidArgument as i32;
    }
    let api = PmmlGetApi(1);
    if api.is_null() {
        return PmmlErrorCode::Unknown as i32;
    }
    let status =
        ((*api).CreateSession.unwrap())(env as *const PmmlEnv, path, ptr::null(), session_out);
    if !status.is_null() {
        PmmlReleaseStatus(status);
        return PmmlErrorCode::Unknown as i32;
    }
    PmmlErrorCode::Ok as i32
}

/// Releases a `PmmlSession` — deprecated shim.
///
/// Takes the `session` pointer; `NULL` is no-op.
///
/// # Safety
///
/// `session` if non-null must be from `PmmlCreateSession`.
#[no_mangle]
pub unsafe extern "C" fn PmmlReleaseSession(session: *mut PmmlSession) {
    let api = PmmlGetApi(1);
    if api.is_null() || session.is_null() {
        return;
    }
    if let Some(f) = (*api).ReleaseSession {
        f(session)
    }
}

// ---------------------------------------------------------------------------
// Trait helper for output_fields
// ---------------------------------------------------------------------------

trait ModelOutput {
    fn output_fields(&self) -> &[crate::ir::OutputFieldIr];
}

impl ModelOutput for crate::ir::ModelIr {
    fn output_fields(&self) -> &[crate::ir::OutputFieldIr] {
        match self {
            crate::ir::ModelIr::Tree(t) => &t.output,
            crate::ir::ModelIr::Regression(r) => &r.output,
            crate::ir::ModelIr::Mining(m) => &m.output,
            crate::ir::ModelIr::Scorecard(s) => &s.output,
            crate::ir::ModelIr::Clustering(c) => &c.output,
            crate::ir::ModelIr::NaiveBayes(n) => &n.output,
            crate::ir::ModelIr::NearestNeighbor(n) => &n.output,
            crate::ir::ModelIr::SupportVectorMachine(s) => &s.output,
            crate::ir::ModelIr::GeneralRegression(g) => &g.output,
            crate::ir::ModelIr::Association(a) => &a.output,
            crate::ir::ModelIr::RuleSet(r) => &r.output,
            crate::ir::ModelIr::NeuralNetwork(n) => &n.output,
            crate::ir::ModelIr::AnomalyDetection(a) => &a.output,
            crate::ir::ModelIr::Baseline(b) => &b.output,
            crate::ir::ModelIr::GaussianProcess(g) => &g.output,
            crate::ir::ModelIr::Text(t) => &t.output,
            crate::ir::ModelIr::TimeSeries(t) => &t.output,
            crate::ir::ModelIr::Sequence(s) => &s.output,
            crate::ir::ModelIr::BayesianNetwork(b) => &b.output,
        }
    }
}
