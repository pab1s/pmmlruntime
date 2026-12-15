//! MiningModel (segmentation) evaluation — combining segment predictions.
//!
//! Implements `MiningModel` with `Segmentation`. Each `Segment` has a
//! [`PredicateIr`](crate::ir::PredicateIr) tested via [`crate::engine::predicate::eval_predicate`];
//! when true the segment's boxed `ModelIr` is evaluated (`Tree`, `Regression`,
//! `Scorecard`, `Clustering`, etc.). `missingPredictionTreatment` (`ReturnMissing`,
//! `SkipSegment`, `Continue`) controls how `Missing` segment outputs affect the ensemble.
//! The ensemble is then combined per `multipleModelMethod` (`average`, `weightedAverage`,
//! `sum`, `weightedSum`, `majorityVote`, `weightedMajorityVote`, `selectFirst`,
//! `modelChain`, etc.). `modelChain` writes segment outputs back into `values`
//! so later segments can consume them as additional fields.
//!
//! # What belongs here
//!
//! - [`evaluate_mining`] — the single public entry point.
//! - [`evaluate_mining_with_probs`] — combined prediction plus class probabilities.
//! - [`model_mining_schema`] / [`model_outputs`] — per-variant IR accessors used for
//!   `modelChain` write-back and effective-output resolution.
//!
//! # Performance
//!
//! `O(segments * segment_model_cost)`. No per-row allocation beyond a small `Vec<(Value, weight)>`.

use crate::base::field::ResultFeature;
use crate::base::{SymbolId, Value};
use crate::ir::{
    MiningIr, MiningSchemaIr, MissingPredictionTreatment, ModelIr, MultipleModelMethod,
    OutputFieldIr, SymbolIdOrContinuous,
};
use std::collections::HashMap;

use crate::engine::predicate::eval_predicate;

/// Target/active-field schema of any [`ModelIr`] variant.
///
/// Every lowered model carries a `MiningSchemaIr`; this accessor exposes it
/// uniformly so `modelChain` write-back (and session output resolution) do not
/// need a per-variant match at each call site.
///
/// # Parameters
///
/// - `model`: Segment (or top-level) model to inspect.
///
/// # Returns
///
/// The model's mining schema (active fields + optional target field).
///
/// # Panics
///
/// Never panics.
///
/// # Performance
///
/// `O(1)`.
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::FieldId;
/// use pmmlruntime::ir::*;
/// use pmmlruntime::engine::models::mining::model_mining_schema;
///
/// let schema = MiningSchemaIr { active_fields: vec![FieldId(0)], target_field: None, field_metas: vec![], missing_value_replacement: None };
/// let model = ModelIr::Mining(MiningIr {
///     function_name: "regression".into(),
///     mining_schema: schema.clone(),
///     segmentation: SegmentationIr { multiple_model_method: MultipleModelMethod::Average, missing_prediction_treatment: MissingPredictionTreatment::ReturnMissing, segments: vec![] },
///     targets: vec![], output: vec![],
/// });
/// assert_eq!(model_mining_schema(&model).active_fields, schema.active_fields);
/// ```
pub fn model_mining_schema(model: &ModelIr) -> &MiningSchemaIr {
    match model {
        ModelIr::Tree(m) => &m.mining_schema,
        ModelIr::Regression(m) => &m.mining_schema,
        ModelIr::Mining(m) => &m.mining_schema,
        ModelIr::Scorecard(m) => &m.mining_schema,
        ModelIr::Clustering(m) => &m.mining_schema,
        ModelIr::NaiveBayes(m) => &m.mining_schema,
        ModelIr::NearestNeighbor(m) => &m.mining_schema,
        ModelIr::SupportVectorMachine(m) => &m.mining_schema,
        ModelIr::NeuralNetwork(m) => &m.mining_schema,
        ModelIr::GeneralRegression(m) => &m.mining_schema,
        ModelIr::Association(m) => &m.mining_schema,
        ModelIr::RuleSet(m) => &m.mining_schema,
        ModelIr::AnomalyDetection(m) => &m.mining_schema,
        ModelIr::Baseline(m) => &m.mining_schema,
        ModelIr::TimeSeries(m) => &m.mining_schema,
        ModelIr::GaussianProcess(m) => &m.mining_schema,
        ModelIr::Text(m) => &m.mining_schema,
        ModelIr::Sequence(m) => &m.mining_schema,
        ModelIr::BayesianNetwork(m) => &m.mining_schema,
    }
}

/// Declared `Output` fields of any [`ModelIr`] variant (empty when undeclared).
///
/// # Parameters
///
/// - `model`: Segment (or top-level) model to inspect.
///
/// # Returns
///
/// Slice of the model's declared [`OutputFieldIr`]s, in document order.
///
/// # Panics
///
/// Never panics.
///
/// # Performance
///
/// `O(1)`.
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::FieldId;
/// use pmmlruntime::ir::*;
/// use pmmlruntime::engine::models::mining::model_outputs;
///
/// let model = ModelIr::Tree(TreeIr {
///     function_name: "classification".into(),
///     missing_value_strategy: MissingValueStrategy::None,
///     no_true_child_strategy: NoTrueChildStrategy::ReturnNullPrediction,
///     nodes: vec![], targets: vec![], output: vec![],
///     mining_schema: MiningSchemaIr { active_fields: vec![FieldId(0)], target_field: None, field_metas: vec![], missing_value_replacement: None },
/// });
/// assert!(model_outputs(&model).is_empty());
/// ```
pub fn model_outputs(model: &ModelIr) -> &[OutputFieldIr] {
    match model {
        ModelIr::Tree(m) => &m.output,
        ModelIr::Regression(m) => &m.output,
        ModelIr::Mining(m) => &m.output,
        ModelIr::Scorecard(m) => &m.output,
        ModelIr::Clustering(m) => &m.output,
        ModelIr::NaiveBayes(m) => &m.output,
        ModelIr::NearestNeighbor(m) => &m.output,
        ModelIr::SupportVectorMachine(m) => &m.output,
        ModelIr::NeuralNetwork(m) => &m.output,
        ModelIr::GeneralRegression(m) => &m.output,
        ModelIr::Association(m) => &m.output,
        ModelIr::RuleSet(m) => &m.output,
        ModelIr::AnomalyDetection(m) => &m.output,
        ModelIr::Baseline(m) => &m.output,
        ModelIr::TimeSeries(m) => &m.output,
        ModelIr::GaussianProcess(m) => &m.output,
        ModelIr::Text(m) => &m.output,
        ModelIr::Sequence(m) => &m.output,
        ModelIr::BayesianNetwork(m) => &m.output,
    }
}

/// Evaluate a segmented [`MiningIr`] against a mutable `values` array.
///
/// Tests each segment's predicate via [`eval_predicate`](crate::engine::predicate::eval_predicate). For each
/// matching segment its model is evaluated (`Tree`, `Regression`, `Scorecard`, `Clustering`, and nested
/// `Mining` — evaluated by recursively calling this function; other segment types yield `Missing`, a
/// pre-existing partial-stub). `ModelChain` writes the segment's prediction into `values` for the next
/// segment, for **every** segment model type: to the segment model's mining-schema target field and to
/// any `values` slot aliased by a segment `OutputField` whose feature is `predictedValue` (e.g.
/// `decisionFunction(event)` produced by an inner sum-of-stumps `MiningModel` and consumed by a final
/// logistic `Regression`). `Tree` probability outputs keep their existing `write_tree_outputs` behavior.
///
/// Missing handling per `missingPredictionTreatment`:
/// - `ReturnMissing` → `Missing` immediately.
/// - `SkipSegment` → ignore this segment.
/// - `Continue` → push `Missing` into the predictions list and continue.
///
/// Combination per `multipleModelMethod`:
/// - `Average` → mean of continuous predictions.
/// - `WeightedAverage` → weighted mean.
/// - `Sum` / `WeightedSum` → sum / weighted sum.
/// - `MajorityVote` / `WeightedMajorityVote` → most frequent `Discrete` value.
/// - `SelectFirst` / `SelectAll` → first prediction.
/// - `ModelChain` → last prediction.
/// - Others → last prediction.
///
/// # Parameters
///
/// - `mining`: The lowered `MiningModel`.
/// - `values`: Dense mutable `&mut [Value]` indexed by [`FieldId`](crate::base::FieldId). For `ModelChain`,
///   intermediate outputs are written back here at `targetField` and any `OutputField` alias.
/// - `field_names`: `FieldId → name` snapshot from `Ir` (for `ModelChain` tree probability aliasing).
/// - `symbol_names`: `SymbolId → string` for probability lookup in `Tree` segment `ScoreDistribution`.
/// - `name_to_id`: `name → FieldId` reverse map for writing `ModelChain` outputs.
///
/// # Returns
///
/// `(predicted, probs)` where `predicted` is the combined [`Value`] (typically `Continuous` for regression
/// ensembles, `Discrete` for majority vote, `Missing` when no segment matches or `ReturnMissing` triggers)
/// and `probs` maps class [`SymbolId`] to probability. Probability semantics per `multipleModelMethod`:
///
/// - `ModelChain` (and the `Median`/`WeightedMedian`/`Max` fallback): probs of the **last** segment that
///   produced a prediction — final-segment semantics, since the last segment's result is the model result.
/// - `MajorityVote` / `WeightedMajorityVote`: the (weighted) segment-prediction vote distribution,
///   normalized to sum 1.
/// - `SelectFirst` / `SelectAll`: probs of the first evaluated segment.
/// - `Average` / `WeightedAverage` / `Sum` / `WeightedSum`: weighted average of the per-segment
///   probability distributions (segment weights for the `Weighted*` methods, unit weights otherwise),
///   renormalized over segments that produced a distribution. For plain `Sum` a raw sum of distributions
///   would not be a distribution, so the weighted-average form is used; this is the documented choice for
///   classification probability outputs of summed/averaged segment ensembles.
///
/// Segments whose model yields no distribution (`Scorecard`, `Clustering`, single-table `Regression`,
/// unsupported types) contribute no probabilities; if the selected segment(s) have none, `probs` is empty
/// and downstream `probability` outputs resolve to `Missing`.
///
/// # Panics
///
/// Never panics. All `FieldId` indexing is bounds-checked.
///
/// # Performance
///
/// `O(segments)` predicate tests plus the cost of each segment's `evaluate_*`. Allocates only the `predictions` vec.
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::{FieldId, SymbolId, Value};
/// use pmmlruntime::ir::*;
/// use pmmlruntime::engine::models::mining::evaluate_mining_with_probs;
/// use std::collections::HashMap;
///
/// let f = FieldId(0);
/// let tree = TreeIr {
///     function_name: "regression".into(),
///     missing_value_strategy: MissingValueStrategy::None,
///     no_true_child_strategy: NoTrueChildStrategy::ReturnNullPrediction,
///     nodes: vec![NodeIr { id: None, score: Some(SymbolIdOrContinuous::Continuous(1.0)), predicate: PredicateIr::True, children: vec![], default_child: None, score_distributions: vec![] }],
///     mining_schema: MiningSchemaIr { active_fields: vec![f], target_field: None, field_metas: vec![], missing_value_replacement: None },
///     targets: vec![], output: vec![],
/// };
/// let mining = MiningIr {
///     function_name: "regression".into(),
///     mining_schema: MiningSchemaIr { active_fields: vec![f], target_field: None, field_metas: vec![], missing_value_replacement: None },
///     segmentation: SegmentationIr {
///         multiple_model_method: MultipleModelMethod::Average,
///         missing_prediction_treatment: MissingPredictionTreatment::ReturnMissing,
///         segments: vec![SegmentIr { id: Some("s1".into()), predicate: PredicateIr::True, weight: 1.0, model: Box::new(ModelIr::Tree(tree)) }],
///     },
///     targets: vec![], output: vec![],
/// };
/// let mut values = vec![Value::Continuous(2.0)];
/// let (pred, _probs) = evaluate_mining_with_probs(&mining, &mut values, &HashMap::new(), &HashMap::new(), &HashMap::new());
/// assert_eq!(pred, Value::Continuous(1.0));
/// ```
pub fn evaluate_mining_with_probs(
    mining: &MiningIr,
    values: &mut [crate::base::Value],
    field_names: &HashMap<crate::base::FieldId, String>,
    symbol_names: &HashMap<crate::base::SymbolId, String>,
    name_to_id: &HashMap<String, crate::base::FieldId>,
) -> (Value, HashMap<SymbolId, f64>) {
    let mut predictions: Vec<(Value, f64)> = Vec::new(); // (pred, weight)
                                                         // Per-segment class probabilities aligned with `predictions` ((probs, weight));
                                                         // `last_probs` tracks the last segment that produced a prediction.
    let mut segment_probs: Vec<(HashMap<SymbolId, f64>, f64)> = Vec::new();
    let mut last_probs: HashMap<SymbolId, f64> = HashMap::new();
    let mut last_pred: Option<Value> = None;

    for seg in &mining.segmentation.segments {
        // Evaluate predicate
        let pred_true = eval_predicate(&seg.predicate, values);
        if !pred_true {
            continue;
        }

        // Evaluate segment model (nested Mining recurses into this function;
        // other unsupported segment types remain the pre-existing Missing stub).
        let (seg_pred, seg_probs) = match &*seg.model {
            ModelIr::Tree(tree) => {
                let (pred, probs) =
                    crate::engine::models::tree::evaluate_tree_with_probs(tree, values);
                if mining.segmentation.multiple_model_method == MultipleModelMethod::ModelChain {
                    write_tree_outputs(tree, pred, values, field_names, symbol_names, name_to_id);
                }
                (pred, probs)
            }
            ModelIr::Regression(reg) => {
                crate::engine::models::regression::evaluate_regression_with_probs(reg, values)
            }
            ModelIr::Scorecard(sc) => (
                crate::engine::models::scorecard::evaluate_scorecard(sc, values),
                HashMap::new(),
            ),
            ModelIr::Clustering(cl) => (
                crate::engine::models::clustering::evaluate_clustering(cl, values),
                HashMap::new(),
            ),
            ModelIr::Mining(inner) => {
                evaluate_mining_with_probs(inner, values, field_names, symbol_names, name_to_id)
            }
            _ => (Value::Missing, HashMap::new()), // other models stub
        };

        if seg_pred.is_missing() {
            match mining.segmentation.missing_prediction_treatment {
                MissingPredictionTreatment::ReturnMissing => {
                    return (Value::Missing, HashMap::new());
                }
                MissingPredictionTreatment::SkipSegment => continue,
                MissingPredictionTreatment::Continue => {
                    // treat as missing but continue
                    predictions.push((seg_pred, seg.weight));
                    segment_probs.push((HashMap::new(), seg.weight));
                    last_pred = Some(seg_pred);
                    continue;
                }
            }
        }

        predictions.push((seg_pred, seg.weight));
        last_probs.clone_from(&seg_probs);
        segment_probs.push((seg_probs, seg.weight));
        last_pred = Some(seg_pred);

        // For modelChain, write this segment's prediction as an intermediate
        // field for the next segment. Generalized to every segment model type
        // (target field + PredictedValue output aliases); Tree probability
        // outputs were already written by `write_tree_outputs` above.
        if mining.segmentation.multiple_model_method == MultipleModelMethod::ModelChain {
            write_model_chain_outputs(&seg.model, seg_pred, values, name_to_id);
        }
    }

    // Class probabilities per multipleModelMethod (see rustdoc for semantics):
    // last-segment for modelChain/fallback, vote distribution for majority
    // methods, first-segment for select*, weighted average otherwise.
    let method = mining.segmentation.multiple_model_method;
    let probs: HashMap<SymbolId, f64> = match method {
        MultipleModelMethod::ModelChain => last_probs.clone(),
        MultipleModelMethod::MajorityVote | MultipleModelMethod::WeightedMajorityVote => {
            let weighted = matches!(method, MultipleModelMethod::WeightedMajorityVote);
            let mut counts: HashMap<SymbolId, f64> = HashMap::new();
            for (v, w) in &predictions {
                if let Value::Discrete(sid) = v {
                    *counts.entry(*sid).or_default() += if weighted { *w } else { 1.0 };
                }
            }
            let total: f64 = counts.values().sum();
            if total <= 0.0 || !total.is_finite() {
                HashMap::new()
            } else {
                counts
                    .into_iter()
                    .map(|(sid, c)| (sid, c / total))
                    .collect()
            }
        }
        MultipleModelMethod::SelectFirst | MultipleModelMethod::SelectAll => segment_probs
            .first()
            .map(|(p, _)| p.clone())
            .unwrap_or_default(),
        MultipleModelMethod::Average | MultipleModelMethod::Sum => {
            weighted_average_probs(&segment_probs, false)
        }
        MultipleModelMethod::WeightedAverage | MultipleModelMethod::WeightedSum => {
            weighted_average_probs(&segment_probs, true)
        }
        _ => last_probs.clone(),
    };

    // Combine per multipleModelMethod
    let predicted = match mining.segmentation.multiple_model_method {
        MultipleModelMethod::ModelChain => last_pred.unwrap_or(Value::Missing),
        MultipleModelMethod::Average => {
            if predictions.is_empty() {
                return (Value::Missing, probs);
            }
            let sum: f64 = predictions
                .iter()
                .filter_map(|(v, _)| match v {
                    Value::Continuous(f) => Some(*f),
                    _ => None,
                })
                .sum();
            let count = predictions
                .iter()
                .filter(|(v, _)| matches!(v, Value::Continuous(_)))
                .count() as f64;
            if count == 0.0 {
                Value::Missing
            } else {
                Value::Continuous(sum / count)
            }
        }
        MultipleModelMethod::WeightedAverage => {
            let mut sum = 0.0;
            let mut wsum = 0.0;
            for (v, w) in &predictions {
                if let Value::Continuous(f) = v {
                    sum += f * w;
                    wsum += w;
                }
            }
            if wsum == 0.0 {
                Value::Missing
            } else {
                Value::Continuous(sum / wsum)
            }
        }
        MultipleModelMethod::Sum => {
            let sum: f64 = predictions
                .iter()
                .filter_map(|(v, _)| match v {
                    Value::Continuous(f) => Some(*f),
                    _ => None,
                })
                .sum();
            Value::Continuous(sum)
        }
        MultipleModelMethod::WeightedSum => {
            let sum: f64 = predictions
                .iter()
                .filter_map(|(v, w)| match v {
                    Value::Continuous(f) => Some(*f * *w),
                    _ => None,
                })
                .sum();
            Value::Continuous(sum)
        }
        MultipleModelMethod::MajorityVote | MultipleModelMethod::WeightedMajorityVote => {
            // For classification: vote for most frequent discrete value
            let mut counts: HashMap<crate::base::SymbolId, f64> = HashMap::new();
            for (v, w) in &predictions {
                if let Value::Discrete(sid) = v {
                    *counts.entry(*sid).or_default() += if matches!(
                        mining.segmentation.multiple_model_method,
                        MultipleModelMethod::WeightedMajorityVote
                    ) {
                        *w
                    } else {
                        1.0
                    };
                }
            }
            if counts.is_empty() {
                return (Value::Missing, probs);
            }
            let (best_sid, _) = counts
                .into_iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .unwrap();
            Value::Discrete(best_sid)
        }
        MultipleModelMethod::SelectFirst => predictions
            .into_iter()
            .next()
            .map(|(v, _)| v)
            .unwrap_or(Value::Missing),
        MultipleModelMethod::SelectAll => {
            // Return first
            predictions
                .into_iter()
                .next()
                .map(|(v, _)| v)
                .unwrap_or(Value::Missing)
        }
        _ => last_pred.unwrap_or(Value::Missing),
    };
    (predicted, probs)
}

/// Evaluate a segmented [`MiningIr`] against a mutable `values` array (prediction only).
///
/// Thin wrapper around [`evaluate_mining_with_probs`] that discards the class
/// probability map; see that function for segment evaluation, `modelChain`
/// write-back, missing-prediction, and combination semantics.
///
/// # Parameters
///
/// - `mining`: The lowered `MiningModel`.
/// - `values`: Dense mutable `&mut [Value]` indexed by [`FieldId`](crate::base::FieldId).
/// - `field_names`: `FieldId → name` snapshot from `Ir`.
/// - `symbol_names`: `SymbolId → string` for probability lookup in `Tree` segments.
/// - `name_to_id`: `name → FieldId` reverse map for writing `ModelChain` outputs.
///
/// # Returns
///
/// Combined predicted [`Value`].
///
/// # Panics
///
/// Never panics.
///
/// # Performance
///
/// Same as [`evaluate_mining_with_probs`] minus the probability maps.
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::{FieldId, SymbolId, Value};
/// use pmmlruntime::ir::*;
/// use pmmlruntime::engine::models::evaluate_mining;
/// use std::collections::HashMap;
///
/// let f = FieldId(0);
/// let tree = TreeIr {
///     function_name: "regression".into(),
///     missing_value_strategy: MissingValueStrategy::None,
///     no_true_child_strategy: NoTrueChildStrategy::ReturnNullPrediction,
///     nodes: vec![NodeIr { id: None, score: Some(SymbolIdOrContinuous::Continuous(1.0)), predicate: PredicateIr::True, children: vec![], default_child: None, score_distributions: vec![] }],
///     mining_schema: MiningSchemaIr { active_fields: vec![f], target_field: None, field_metas: vec![], missing_value_replacement: None },
///     targets: vec![], output: vec![],
/// };
/// let mining = MiningIr {
///     function_name: "regression".into(),
///     mining_schema: MiningSchemaIr { active_fields: vec![f], target_field: None, field_metas: vec![], missing_value_replacement: None },
///     segmentation: SegmentationIr {
///         multiple_model_method: MultipleModelMethod::Average,
///         missing_prediction_treatment: MissingPredictionTreatment::ReturnMissing,
///         segments: vec![SegmentIr { id: Some("s1".into()), predicate: PredicateIr::True, weight: 1.0, model: Box::new(ModelIr::Tree(tree)) }],
///     },
///     targets: vec![], output: vec![],
/// };
/// let mut values = vec![Value::Continuous(2.0)];
/// assert_eq!(evaluate_mining(&mining, &mut values, &HashMap::new(), &HashMap::new(), &HashMap::new()), Value::Continuous(1.0));
/// ```
pub fn evaluate_mining(
    mining: &MiningIr,
    values: &mut [crate::base::Value],
    field_names: &HashMap<crate::base::FieldId, String>,
    symbol_names: &HashMap<crate::base::SymbolId, String>,
    name_to_id: &HashMap<String, crate::base::FieldId>,
) -> Value {
    evaluate_mining_with_probs(mining, values, field_names, symbol_names, name_to_id).0
}

/// `modelChain` write-back for any segment model type: the segment prediction
/// is stored at the model's mining-schema target field (if any) and at every
/// `values` slot aliased by a declared `predictedValue` output. Bounds-checked.
fn write_model_chain_outputs(
    model: &ModelIr,
    seg_pred: Value,
    values: &mut [Value],
    name_to_id: &HashMap<String, crate::base::FieldId>,
) {
    if let Some(target_fid) = model_mining_schema(model).target_field {
        let idx = target_fid.as_usize();
        if idx < values.len() {
            values[idx] = seg_pred;
        }
    }
    for out in model_outputs(model) {
        if out.feature == ResultFeature::PredictedValue {
            if let Some(fid) = name_to_id.get(&out.name) {
                let idx = fid.as_usize();
                if idx < values.len() {
                    values[idx] = seg_pred;
                }
            }
        }
    }
}

/// Weighted average of per-segment probability distributions, renormalized
/// over segments that produced a distribution. `use_weights` selects segment
/// weights (`Weighted*` methods) vs unit weights. Empty when no segment
/// produced a distribution or all usable weights are non-positive/non-finite.
fn weighted_average_probs(
    segment_probs: &[(HashMap<SymbolId, f64>, f64)],
    use_weights: bool,
) -> HashMap<SymbolId, f64> {
    let mut acc: HashMap<SymbolId, f64> = HashMap::new();
    let mut total_w = 0.0;
    for (probs, w) in segment_probs {
        if probs.is_empty() {
            continue;
        }
        let weight = if use_weights { *w } else { 1.0 };
        if weight <= 0.0 || !weight.is_finite() {
            continue;
        }
        total_w += weight;
        for (sid, p) in probs {
            *acc.entry(*sid).or_default() += p * weight;
        }
    }
    if total_w <= 0.0 || !total_w.is_finite() {
        return HashMap::new();
    }
    acc.into_iter().map(|(sid, v)| (sid, v / total_w)).collect()
}

fn write_tree_outputs(
    tree: &crate::ir::TreeIr,
    predicted: Value,
    values: &mut [Value],
    _field_names: &HashMap<crate::base::FieldId, String>,
    symbol_names: &HashMap<crate::base::SymbolId, String>,
    name_to_id: &HashMap<String, crate::base::FieldId>,
) {
    // Find leaf node for this prediction to compute probabilities
    // We need to find the leaf node that gave this predicted value.
    // For now, we can compute probabilities from the leaf's ScoreDistributions.
    // We need to know which leaf was taken. Our evaluate_tree doesn't return leaf index.
    //  we can approximate: leaf is the one where score == predicted.
    // Iterate nodes that are leaves (no children) and score matches.
    for node in &tree.nodes {
        if !node.children.is_empty() {
            continue;
        }
        let node_score = match node.score {
            Some(SymbolIdOrContinuous::Symbol(s)) => Value::Discrete(s),
            Some(SymbolIdOrContinuous::Continuous(f)) => Value::Continuous(f),
            _ => continue,
        };
        if node_score != predicted {
            continue;
        }
        // Found leaf
        let total: f64 = node
            .score_distributions
            .iter()
            .map(|sd| sd.record_count)
            .sum();
        if total == 0.0 {
            continue;
        }
        for sd in &node.score_distributions {
            let prob = sd.record_count / total;
            // Find output field with feature probability and value == sd.value
            for out in &tree.output {
                if out.feature == crate::base::field::ResultFeature::Probability {
                    if let Some(cat_sid) = out.value {
                        if cat_sid == sd.value {
                            // output field name is like "Probability_setosa" or "Probability_versicolor"
                            if let Some(fid) = name_to_id.get(&out.name) {
                                if fid.as_usize() < values.len() {
                                    values[fid.as_usize()] = Value::Continuous(prob);
                                }
                            }
                        }
                    }
                }
            }
        }
        break;
    }
    // Also set predictedValue outputs? Not needed.
    let _ = symbol_names;
}

// eval_predicate now shared via crate::engine::predicate::eval_predicate (P5 deduplication)
