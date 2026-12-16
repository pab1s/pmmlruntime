//! `IoBinding` — owned input/output binding for repeated scoring (ORT `IoBinding` analogue).
//!
//! A binding holds one input row (`HashMap<String, Value>`), the output
//! names requested on `run`, and the rows produced by the most recent run.
//! Create one via [`Session::io_binding`](crate::session::Session::io_binding)
//! or [`IoBinding::new`], bind inputs/outputs, then `run`.

use crate::base::error::Result;
use crate::base::Value;
use crate::session::batch::Batch;
use crate::session::options::RunOptions;
use crate::session::Session;
use std::collections::HashMap;

/// Owned IO binding: one input row, requested outputs, last run's rows.
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::Value;
/// use pmmlruntime::session::{IoBinding, PmmlEnv, RunOptions, Session, SessionOptions};
/// use std::collections::HashMap;
///
/// let xml = br#"<PMML version="4.4"><Header/><DataDictionary><DataField name="x" dataType="double" optype="continuous"/></DataDictionary><TreeModel functionName="classification"><MiningSchema><MiningField name="x"/></MiningSchema><Node score="a"><True/></Node></TreeModel></PMML>"#;
/// let env = PmmlEnv::new();
/// let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
/// let mut binding = sess.io_binding();
/// binding.bind_input("x", Value::Continuous(1.0));
/// binding.bind_output("predictedValue");
/// binding.run(&sess, &RunOptions::default()).unwrap();
/// assert!(binding.get_outputs()[0].contains_key("predictedValue"));
/// ```
#[derive(Clone, Debug, Default)]
pub struct IoBinding {
    /// Single-row inputs bound via `bind_input` / `bind_inputs`.
    pub inputs: HashMap<String, Value>,
    /// Output names requested on the next `run` (empty = all outputs).
    pub outputs: Vec<String>,
    /// Rows produced by the most recent `run` (empty before the first run).
    pub last: Vec<HashMap<String, Value>>,
}

impl IoBinding {
    /// Create an empty binding (no inputs, no requested outputs).
    ///
    /// # Examples
    ///
    /// ```
    /// use pmmlruntime::session::IoBinding;
    /// let binding = IoBinding::new();
    /// assert!(binding.get_outputs().is_empty());
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind one input field of the row.
    ///
    /// # Parameters
    ///
    /// - `name`: PMML field name.
    /// - `value`: field [`Value`] (use `Session::string_to_value` for categorical strings).
    ///
    /// # Returns
    ///
    /// `&mut Self` for chaining.
    pub fn bind_input(&mut self, name: impl Into<String>, value: Value) -> &mut Self {
        self.inputs.insert(name.into(), value);
        self
    }

    /// Bind a whole input row (extends/replaces entries in the bound row).
    ///
    /// # Parameters
    ///
    /// - `dict`: field-name → [`Value`] map for the single bound row.
    ///
    /// # Returns
    ///
    /// `&mut Self` for chaining.
    pub fn bind_inputs(&mut self, dict: HashMap<String, Value>) -> &mut Self {
        self.inputs.extend(dict);
        self
    }

    /// Request an output by name on subsequent runs (unknown names error at `run`).
    ///
    /// # Parameters
    ///
    /// - `name`: output name as returned in result rows (e.g. `predictedValue`).
    ///
    /// # Returns
    ///
    /// `&mut Self` for chaining.
    pub fn bind_output(&mut self, name: impl Into<String>) -> &mut Self {
        self.outputs.push(name.into());
        self
    }

    /// Clear all bound inputs, requested outputs, and the last run's rows.
    pub fn clear(&mut self) {
        self.inputs.clear();
        self.outputs.clear();
        self.last.clear();
    }

    /// Run the bound row through `sess`, storing result rows in `last`.
    ///
    /// Delegates to [`Session::run_with`] with the bound outputs as the
    /// filter when any outputs were bound (`bind_output`), otherwise all
    /// outputs are returned.
    ///
    /// # Parameters
    ///
    /// - `sess`: session to score with.
    /// - `opts`: per-run options.
    ///
    /// # Errors
    ///
    /// Propagates [`crate::base::PmmlError`] from `run_with`, including
    /// `InvalidValue` for an unknown bound output name.
    pub fn run(&mut self, sess: &Session, opts: &RunOptions) -> Result<()> {
        let batch: &dyn Batch = &self.inputs;
        let names: Option<Vec<&str>> = if self.outputs.is_empty() {
            None
        } else {
            Some(self.outputs.iter().map(String::as_str).collect())
        };
        let output_names: Option<&[&str]> = names.as_deref();
        let result = sess.run_with(batch, output_names, opts)?;
        self.last = result.into_rows();
        Ok(())
    }

    /// Rows produced by the most recent [`run`](Self::run) (empty before any run).
    ///
    /// # Returns
    ///
    /// Slice of output rows, one map per input row with only the bound
    /// outputs retained when outputs were bound.
    pub fn get_outputs(&self) -> &[HashMap<String, Value>] {
        &self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::SessionOptions;

    #[test]
    fn io_binding_roundtrip_iris() {
        let xml = include_bytes!("../../../../bench/pmml/DecisionTreeIris.pmml");
        let env = crate::session::PmmlEnv::new();
        let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
        let mut binding = sess.io_binding();
        binding.bind_input("Petal.Length", Value::Continuous(1.4));
        binding.bind_input("Petal.Width", Value::Continuous(0.2));
        binding.bind_output("predictedValue");
        binding.run(&sess, &RunOptions::default()).unwrap();
        let outs = binding.get_outputs();
        assert_eq!(outs.len(), 1);
        let pred = outs[0].get("predictedValue").expect("predictedValue");
        assert!(matches!(pred, Value::Discrete(_)));
        // Only the bound output is retained.
        assert_eq!(outs[0].len(), 1);
    }

    #[test]
    fn io_binding_bind_inputs_and_clear() {
        let xml = include_bytes!("../../../../bench/pmml/DecisionTreeIris.pmml");
        let env = crate::session::PmmlEnv::new();
        let sess = Session::from_bytes(&env, xml, SessionOptions::default()).unwrap();
        let mut binding = sess.io_binding();
        let mut row = HashMap::new();
        row.insert("Petal.Length".to_string(), Value::Continuous(6.0));
        row.insert("Petal.Width".to_string(), Value::Continuous(2.0));
        binding.bind_inputs(row);
        binding.run(&sess, &RunOptions::default()).unwrap();
        assert_eq!(binding.get_outputs().len(), 1);
        assert!(binding.get_outputs()[0].contains_key("predictedValue"));
        binding.clear();
        assert!(binding.inputs.is_empty());
        assert!(binding.outputs.is_empty());
        assert!(binding.get_outputs().is_empty());
    }
}
