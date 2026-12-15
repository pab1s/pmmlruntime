//! Public session metadata — `NodeInfo` and `ModelMetadata`.
//!
//! Mirrors the ONNX Runtime `NodeInfo` / `ModelMetadata` shape for PMML:
//! inputs are the ordered *active* `MiningSchema` fields (never derived
//! fields), outputs are the declared `OutputField`s, and model metadata
//! describes the lowered model. Produced by [`Session::inputs`](crate::session::Session::inputs),
//! [`Session::outputs`](crate::session::Session::outputs), and
//! [`Session::model_metadata`](crate::session::Session::model_metadata).

use crate::base::field::{DataType, OpType};

/// One named input or output field of a session (ORT `NodeInfo` analogue).
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::{DataType, OpType};
/// use pmmlruntime::session::NodeInfo;
/// let info = NodeInfo {
///     name: "Petal.Length".to_string(),
///     data_type: DataType::Double,
///     op_type: OpType::Continuous,
/// };
/// assert_eq!(info.name, "Petal.Length");
/// assert_eq!(info.data_type.as_str(), "double");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeInfo {
    /// PMML field name (e.g. `Petal.Length`).
    pub name: String,
    /// Declared PMML `dataType` for this field.
    pub data_type: DataType,
    /// Declared PMML `opType` for this field.
    pub op_type: OpType,
}

/// High-level description of the lowered model (ORT `ModelMetadata` analogue).
///
/// `Ir` does not retain the PMML `Header`/`Application` or the document
/// `@version`, so `pmml_version` is the runtime's PMML dialect (`"4.4"`) and
/// `producer` falls back to `"pmmlruntime"`.
///
/// # Examples
///
/// ```
/// use pmmlruntime::session::ModelMetadata;
/// let meta = ModelMetadata {
///     model_type: "TreeModel".to_string(),
///     pmml_version: "4.4".to_string(),
///     producer: "pmmlruntime".to_string(),
/// };
/// assert_eq!(meta.model_type, "TreeModel");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelMetadata {
    /// PMML model element name (e.g. `TreeModel`, `RegressionModel`, `MiningModel`).
    pub model_type: String,
    /// PMML dialect this runtime scores (`"4.4"`).
    pub pmml_version: String,
    /// Producer identity (`"pmmlruntime"` — `Ir` captures no `Header/Application`).
    pub producer: String,
}
