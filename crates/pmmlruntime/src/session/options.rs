//! `SessionOptions` and `RunOptions` — configuration for session creation and per-run execution.
//!
//! `SessionOptions` is consumed once by `Session::from_ir` (graph level,
//! intra-op thread pool, providers). `RunOptions` is passed per
//! `Session::run_with` call. `inter_op_num_threads` and `config_entries`
//! are accepted and stored but reserved: they currently have no behavioral
//! effect (documented honestly rather than silently faked).

use std::collections::HashMap;

/// Graph optimization level.
///
/// Controls how much the IR is optimized before execution.
///
/// # Variants
///
/// - `DisableAll` — disable all graph opts (interpreter path, minimal cold overhead).
/// - `EnableBasic` — basic opts (bytecode) — default.
/// - `EnableExtended` — extended opts (SIMD, batch) — currently no-op, reserved for future use.
/// - `EnableAll` — all opts (includes future JIT) — currently no-op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GraphOptimizationLevel {
    /// Disable all (interpreter, cold fastest).
    DisableAll = 0,
    /// Basic (bytecode) — default.
    #[default]
    EnableBasic = 1,
    /// Extended (SIMD, batch) — currently no-op.
    EnableExtended = 2,
    /// All (includes future JIT) — currently no-op.
    EnableAll = 3,
}

/// Log level for a run (ORT `OrtLoggingLevel` analogue).
///
/// Carried by [`RunOptions`]. Currently reserved: accepted and stored, no
/// subscriber is installed yet, so the level has no behavioral effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum LogLevel {
    /// Verbose (trace).
    Verbose = 0,
    /// Info.
    Info = 1,
    /// Warning — default (matches the C FFI `PmmlLogLevel` default).
    #[default]
    Warning = 2,
    /// Error.
    Error = 3,
    /// Fatal.
    Fatal = 4,
}

/// Per-run options passed to [`Session::run_with`](crate::session::Session::run_with).
///
/// `tag` is an opaque caller label carried for diagnostics; `log_level` is
/// reserved (see [`LogLevel`]). Neither changes scoring semantics today.
///
/// # Examples
///
/// ```
/// use pmmlruntime::session::{LogLevel, RunOptions};
/// let opts = RunOptions::default().tag("nightly-eval").log_level(LogLevel::Info);
/// assert_eq!(opts.tag.as_deref(), Some("nightly-eval"));
/// assert_eq!(opts.log_level, LogLevel::Info);
/// assert_eq!(RunOptions::default().log_level, LogLevel::Warning);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunOptions {
    /// Opaque per-run tag (diagnostics only, no behavioral effect).
    pub tag: Option<String>,
    /// Log level for this run (reserved, no behavioral effect yet).
    pub log_level: LogLevel,
}

impl RunOptions {
    /// Create default run options (`tag: None`, `log_level: Warning`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::RunOptions;
    /// let opts = RunOptions::new();
    /// assert_eq!(opts.tag, None);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the per-run tag.
    ///
    /// # Parameters
    ///
    /// - `tag`: opaque caller label stored as `Some(tag)`.
    pub fn tag(mut self, tag: impl Into<String>) -> Self {
        self.tag = Some(tag.into());
        self
    }

    /// Alias for [`tag`](Self::tag).
    pub fn with_tag(self, tag: impl Into<String>) -> Self {
        self.tag(tag)
    }

    /// Set the log level.
    ///
    /// # Parameters
    ///
    /// - `level`: [`LogLevel`] stored verbatim (reserved, no effect yet).
    pub fn log_level(mut self, level: LogLevel) -> Self {
        self.log_level = level;
        self
    }

    /// Alias for [`log_level`](Self::log_level).
    pub fn with_log_level(self, level: LogLevel) -> Self {
        self.log_level(level)
    }
}

/// Session options builder.
///
/// All fields have defaults so `SessionOptions::default()` is the common entry point.
///
/// # Examples
///
/// ```
/// use pmmlruntime::session::{SessionOptions, GraphOptimizationLevel};
/// let opts = SessionOptions::default()
///     .graph_optimization_level(GraphOptimizationLevel::EnableBasic);
/// assert_eq!(opts.graph_optimization_level, GraphOptimizationLevel::EnableBasic);
/// ```
#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// Graph optimization level (default `EnableBasic`).
    pub graph_optimization_level: GraphOptimizationLevel,
    /// Intra-op threads: `0` (default) = global `rayon` pool; `n > 0` builds a
    /// per-session `rayon` thread pool with `n` threads (1 = single-thread pool).
    pub intra_op_num_threads: usize,
    /// Inter-op threads: **reserved** — accepted and stored, currently no
    /// behavioral effect (intra-op parallelism is the only pool used).
    pub inter_op_num_threads: usize,
    /// Execution providers in preference order (default `["CPU"]`).
    ///
    /// Only `"CPU"` is available; any other name is rejected by
    /// `Session::from_ir` with `PmmlError::InvalidValue`.
    pub providers: Vec<String>,
    /// Free-form config entries: accepted and stored on the session, currently
    /// no keys are interpreted (reserved for future use).
    pub config_entries: HashMap<String, String>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            graph_optimization_level: GraphOptimizationLevel::EnableBasic,
            intra_op_num_threads: 0,
            inter_op_num_threads: 0,
            providers: vec!["CPU".to_string()],
            config_entries: HashMap::new(),
        }
    }
}

impl SessionOptions {
    /// Create default options (`EnableBasic`, threads `0`/`0`, providers `["CPU"]`).
    ///
    /// Equivalent to `SessionOptions::default()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::SessionOptions;
    /// let opts = SessionOptions::new();
    /// assert_eq!(opts.graph_optimization_level, pmmlruntime::session::GraphOptimizationLevel::EnableBasic);
    /// assert_eq!(opts.providers, vec!["CPU".to_string()]);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Set graph optimization level.
    ///
    /// # Parameters
    ///
    /// - `lvl`: `GraphOptimizationLevel` variant.
    ///
    /// # Returns
    ///
    /// `Self` with updated `graph_optimization_level`.
    pub fn graph_optimization_level(mut self, lvl: GraphOptimizationLevel) -> Self {
        self.graph_optimization_level = lvl;
        self
    }

    /// Set intra-op thread count (`0` = global pool, `n > 0` = per-session pool of `n`).
    ///
    /// # Parameters
    ///
    /// - `n`: number of intra-op threads.
    pub fn intra_op_num_threads(mut self, n: usize) -> Self {
        self.intra_op_num_threads = n;
        self
    }

    /// Set inter-op thread count (reserved: stored, no behavioral effect yet).
    ///
    /// # Parameters
    ///
    /// - `n`: number of inter-op threads (accepted verbatim).
    pub fn inter_op_num_threads(mut self, n: usize) -> Self {
        self.inter_op_num_threads = n;
        self
    }

    /// Append an execution provider name (only `"CPU"` is accepted at session creation).
    ///
    /// # Parameters
    ///
    /// - `name`: provider name, e.g. `"CPU"`.
    pub fn provider(mut self, name: impl Into<String>) -> Self {
        self.providers.push(name.into());
        self
    }

    /// Insert a config entry (stored verbatim; no keys interpreted yet).
    ///
    /// # Parameters
    ///
    /// - `key`: config key.
    /// - `value`: config value.
    pub fn config_entry(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.config_entries.insert(key.into(), value.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_options_defaults_and_builders() {
        let opts = SessionOptions::default();
        assert_eq!(opts.intra_op_num_threads, 0);
        assert_eq!(opts.inter_op_num_threads, 0);
        assert_eq!(opts.providers, vec!["CPU".to_string()]);
        assert!(opts.config_entries.is_empty());

        let opts = SessionOptions::default()
            .intra_op_num_threads(2)
            .inter_op_num_threads(3)
            .provider("CPU")
            .config_entry("k", "v");
        assert_eq!(opts.intra_op_num_threads, 2);
        assert_eq!(opts.inter_op_num_threads, 3);
        assert_eq!(opts.providers.len(), 2);
        assert_eq!(opts.config_entries.get("k").map(String::as_str), Some("v"));
    }

    #[test]
    fn run_options_builders() {
        let opts = RunOptions::default();
        assert_eq!(opts.tag, None);
        assert_eq!(opts.log_level, LogLevel::Warning);

        let opts = RunOptions::new().tag("t1").log_level(LogLevel::Error);
        assert_eq!(opts.tag.as_deref(), Some("t1"));
        assert_eq!(opts.log_level, LogLevel::Error);

        let opts = RunOptions::new()
            .with_tag("t2")
            .with_log_level(LogLevel::Verbose);
        assert_eq!(opts.tag.as_deref(), Some("t2"));
        assert_eq!(opts.log_level, LogLevel::Verbose);
    }
}
