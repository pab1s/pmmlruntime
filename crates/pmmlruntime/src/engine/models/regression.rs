//! RegressionModel evaluation — intercept plus predictors with normalization.
//!
//! Implements `RegressionModel` scoring: `y = intercept + Σ coeff * field^exponent`
//! per [`RegressionTableIr`](crate::ir::RegressionTableIr), summed over numeric and
//! categorical predictors, then transformed by [`RegressionNormalizationMethod`].
//! Single-table regression returns `Continuous`; multi-table classification (multiple
//! `targetCategory` tables) returns the category whose normalized score is maximal.
//!
//! # What belongs here
//!
//! - [`evaluate_regression`] — public scoring entry point.
//! - [`evaluate_regression_with_probs`] — scoring plus per-category probabilities.
//! - `apply_normalization` — internal normalization helper (`Softmax`/`Logit`/`Probit`, `pub(crate)`).
//!
//! # Invariants
//!
//! - Missing numeric fields contribute `0` (skipped, matching PMML).
//! - Categorical predictors contribute only when `Discrete(field) == value`.
//! - `Softmax` for multi-table is simplified (single-table `sigmoid` path).

use crate::base::{SymbolId, Value};
use crate::ir::{RegressionIr, RegressionNormalizationMethod, RegressionTableIr};
use std::collections::HashMap;

/// Evaluate a [`RegressionIr`] against a dense `values` array.
///
/// Computes per-table scores as `intercept + Σ numeric_predictor.coefficient * values[field].powi(exponent)`
/// plus `Σ categorical_predictor.coefficient` when the discrete value matches. For a single table
/// (regression) the sum is normalized by `normalization_method` and returned as `Continuous`.
///
/// For multiple tables (classification) each table's score is normalized in the same way and the
/// `target_category` of the table with the greatest normalized score is returned as `Discrete`.
/// When `regression_tables` is empty, `Missing` is returned.
///
/// # Parameters
///
/// - `reg`: Lowered regression model (`RegressionIr`) with `regression_tables`, `numeric_predictors`,
///   `categorical_predictors`, and `normalization_method`.
/// - `values`: Dense `&[Value]` indexed by [`FieldId`](crate::base::FieldId). Out-of-bounds or `Missing` numeric fields are skipped.
///
/// # Returns
///
/// `(predicted, probs)` where `predicted` is `Continuous(normalized_score)` for single-table
/// regression, `Discrete(target_category)` for multi-table classification (max score), or
/// `Missing` when there are no tables or no `target_category` wins. `probs` maps each table's
/// `target_category` ([`SymbolId`]) to its probability for multi-table classification and is
/// empty for single-table regression (no per-category distribution exists).
///
/// Probability normalization mirrors the classification math already used here: for
/// `Softmax`/`None`/`SimpleMax`/`Exp` and the identity-stub methods
/// (`ClogLog`/`Loglog`/`Cauchit`, see [`apply_normalization`]) the per-category distribution
/// is the softmax over raw table scores (`exp(s)/Σexp(s)`, max-shifted) — for a binary model
/// with a zero-score reference table this is exactly the logistic `sigmoid` of the score
/// difference, e.g. gradient-boosting logit chains. For `Logit`/`Probit` the existing
/// per-table [`apply_normalization`] scores are normalized to sum 1. The predicted category
/// is unchanged in every case: it remains the argmax of the per-table normalized scores
/// computed exactly as before.
///
/// # Panics
///
/// Never panics. All `FieldId` indexing is bounds-checked.
///
/// # Performance
///
/// `O(tables * (numeric_predictors + categorical_predictors))`. No allocation; `powi` is used for integer exponents.
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::{FieldId, Value, SymbolId};
/// use pmmlruntime::ir::*;
/// use pmmlruntime::engine::models::evaluate_regression;
/// use pmmlruntime::engine::models::regression::evaluate_regression_with_probs;
///
/// let f = FieldId(0);
/// let reg = RegressionIr {
///     function_name: "regression".into(),
///     mining_schema: MiningSchemaIr { active_fields: vec![f], target_field: None, field_metas: vec![], missing_value_replacement: None },
///     regression_tables: vec![RegressionTableIr {
///         intercept: 0.0, target_category: None,
///         numeric_predictors: vec![NumericPredictorIr { field: f, coefficient: 2.0, exponent: 1 }],
///         categorical_predictors: vec![],
///     }],
///     normalization_method: RegressionNormalizationMethod::None, targets: vec![], output: vec![],
/// };
/// assert_eq!(evaluate_regression(&reg, &[Value::Continuous(2.5)]), Value::Continuous(5.0));
/// let (pred, probs) = evaluate_regression_with_probs(&reg, &[Value::Continuous(2.5)]);
/// assert_eq!(pred, Value::Continuous(5.0));
/// assert!(probs.is_empty()); // single-table regression: no category distribution
///
/// // Missing numeric contributes 0 → intercept only
/// assert_eq!(evaluate_regression(&reg, &[Value::Missing]), Value::Continuous(0.0));
/// ```
/// Raw score of one [`RegressionTableIr`]: `intercept + Σ coeff * field^exponent`
/// plus matching categorical predictor coefficients. Missing/non-numeric fields
/// contribute `0` (skipped), exactly as in the original single/multi-table loops.
fn table_raw_score(tbl: &RegressionTableIr, values: &[Value]) -> f64 {
    let mut sum = tbl.intercept;
    for np in &tbl.numeric_predictors {
        let idx = np.field.as_usize();
        let actual = if idx < values.len() {
            values[idx]
        } else {
            Value::Missing
        };
        if let Value::Continuous(v) = actual {
            sum += np.coefficient * v.powi(np.exponent);
        }
    }
    for cp in &tbl.categorical_predictors {
        let idx = cp.field.as_usize();
        let actual = if idx < values.len() {
            values[idx]
        } else {
            Value::Missing
        };
        if let Value::Discrete(sid) = actual {
            if sid == cp.value {
                sum += cp.coefficient;
            }
        }
    }
    sum
}

pub fn evaluate_regression_with_probs(
    reg: &RegressionIr,
    values: &[Value],
) -> (Value, HashMap<SymbolId, f64>) {
    if reg.regression_tables.is_empty() {
        return (Value::Missing, HashMap::new());
    }
    // For single table (regression): compute intercept + sum(coeff * field^exp)
    if reg.regression_tables.len() == 1 {
        let sum = table_raw_score(&reg.regression_tables[0], values);
        let normalized = apply_normalization(sum, reg.normalization_method);
        return (Value::Continuous(normalized), HashMap::new());
    }

    // Multiple tables (classification) — score per targetCategory. The predicted
    // category is the argmax of the per-table normalized scores, exactly as
    // before (first table wins ties); probabilities are derived per the
    // normalization rules documented on this function.
    let mut best_score = f64::NEG_INFINITY;
    let mut best_category: Option<SymbolId> = None;
    let mut raw_scores: Vec<(Option<SymbolId>, f64, f64)> =
        Vec::with_capacity(reg.regression_tables.len()); // (target_category, raw, normalized)
    for tbl in &reg.regression_tables {
        let sum = table_raw_score(tbl, values);
        let norm = apply_normalization(sum, reg.normalization_method);
        if norm > best_score {
            best_score = norm;
            best_category = tbl.target_category;
        }
        raw_scores.push((tbl.target_category, sum, norm));
    }
    let predicted = match best_category {
        Some(cat) => Value::Discrete(cat),
        None => Value::Missing,
    };

    // Per-category probabilities (only tables with a targetCategory participate;
    // a category-less table still counts toward the argmax above, as before).
    let probs = match reg.normalization_method {
        RegressionNormalizationMethod::Logit | RegressionNormalizationMethod::Probit => {
            // Mirror existing math: per-table apply_normalization scores, sum-normalized.
            let total: f64 = raw_scores
                .iter()
                .filter_map(|(cat, _, norm)| cat.map(|_| *norm))
                .sum();
            if total <= 0.0 || !total.is_finite() {
                HashMap::new()
            } else {
                raw_scores
                    .iter()
                    .filter_map(|(cat, _, norm)| cat.map(|c| (c, *norm / total)))
                    .collect()
            }
        }
        // Softmax / None / SimpleMax / Exp / identity-stub methods: softmax over
        // the raw table scores. For Exp this equals normalizing
        // apply_normalization's exp scores; for binary models with a zero-score
        // reference table it reduces to the logistic sigmoid.
        _ => {
            let max_raw = raw_scores
                .iter()
                .filter_map(|(cat, raw, _)| cat.map(|_| *raw))
                .fold(f64::NEG_INFINITY, f64::max);
            if !max_raw.is_finite() {
                HashMap::new()
            } else {
                let mut denom = 0.0;
                let mut exps: Vec<(SymbolId, f64)> = Vec::new();
                for (cat, raw, _) in &raw_scores {
                    if let Some(c) = cat {
                        let e = (raw - max_raw).exp();
                        denom += e;
                        exps.push((*c, e));
                    }
                }
                if denom <= 0.0 || !denom.is_finite() {
                    HashMap::new()
                } else {
                    exps.into_iter().map(|(c, e)| (c, e / denom)).collect()
                }
            }
        }
    };
    (predicted, probs)
}

/// Evaluate a [`RegressionIr`] against a dense `values` array (predicted value only).
///
/// Thin wrapper around [`evaluate_regression_with_probs`] that discards the
/// probability map; see that function for scoring/normalization semantics.
///
/// # Parameters
///
/// - `reg`: Lowered regression model (`RegressionIr`).
/// - `values`: Dense `&[Value]` indexed by [`FieldId`](crate::base::FieldId).
///
/// # Returns
///
/// `Continuous(normalized_score)` for single-table regression,
/// `Discrete(target_category)` for multi-table classification, or `Missing`.
///
/// # Panics
///
/// Never panics.
///
/// # Performance
///
/// Same as [`evaluate_regression_with_probs`] minus the probability map allocation.
///
/// # Examples
///
/// ```
/// use pmmlruntime::base::{FieldId, Value};
/// use pmmlruntime::ir::*;
/// use pmmlruntime::engine::models::evaluate_regression;
///
/// let f = FieldId(0);
/// let reg = RegressionIr {
///     function_name: "regression".into(),
///     mining_schema: MiningSchemaIr { active_fields: vec![f], target_field: None, field_metas: vec![], missing_value_replacement: None },
///     regression_tables: vec![RegressionTableIr {
///         intercept: 0.0, target_category: None,
///         numeric_predictors: vec![NumericPredictorIr { field: f, coefficient: 2.0, exponent: 1 }],
///         categorical_predictors: vec![],
///     }],
///     normalization_method: RegressionNormalizationMethod::None, targets: vec![], output: vec![],
/// };
/// assert_eq!(evaluate_regression(&reg, &[Value::Continuous(2.5)]), Value::Continuous(5.0));
/// ```
pub fn evaluate_regression(reg: &RegressionIr, values: &[Value]) -> Value {
    evaluate_regression_with_probs(reg, values).0
}

/// Apply a [`RegressionNormalizationMethod`] to a raw regression score.
///
/// Normalization is applied after the intercept plus predictor sum:
///
/// - `None` → identity
/// - `Logit` / `Softmax` (single-table) → `1 / (1 + exp(-score))` (sigmoid)
/// - `Exp` → `exp(score)`
/// - `Probit` → `0.5 * (1 + erf(score / √2))`
/// - `SimpleMax`, `ClogLog`, `Loglog`, `Cauchit` → currently identity (stub) except where mapped above.
///
/// This is `pub(crate)` so `simd` can reuse the same normalization for its lane results.
///
/// # Parameters
///
/// - `score`: Raw regression sum.
/// - `method`: Normalization method from `RegressionModel/@normalizationMethod`.
///
/// # Returns
///
/// Normalized `f64`. `NaN`/`±INFINITY` inputs follow IEEE 754 (`exp`, `erf`).
///
/// # Panics
///
/// Never panics.
///
/// # Performance
///
/// `O(1)`.
pub(crate) fn apply_normalization(score: f64, method: RegressionNormalizationMethod) -> f64 {
    match method {
        RegressionNormalizationMethod::None => score,
        RegressionNormalizationMethod::Softmax => 1.0 / (1.0 + (-score).exp()), // simplified sigmoid for single
        RegressionNormalizationMethod::Logit => 1.0 / (1.0 + (-score).exp()),
        RegressionNormalizationMethod::Exp => score.exp(),
        RegressionNormalizationMethod::SimpleMax => score, // stub
        RegressionNormalizationMethod::Probit => {
            0.5 * (1.0 + libm::erf(score / std::f64::consts::SQRT_2))
        }
        _ => score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::FieldId;
    use crate::ir::*;

    #[test]
    fn single_table_regression() {
        let f_input = FieldId(0);
        let reg = RegressionIr {
            function_name: "regression".into(),
            mining_schema: MiningSchemaIr {
                active_fields: vec![f_input],
                target_field: None,
                field_metas: vec![],
                missing_value_replacement: None,
            },
            regression_tables: vec![RegressionTableIr {
                intercept: 0.0,
                target_category: None,
                numeric_predictors: vec![NumericPredictorIr {
                    field: f_input,
                    coefficient: 2.0,
                    exponent: 1,
                }],
                categorical_predictors: vec![],
            }],
            normalization_method: RegressionNormalizationMethod::None,
            targets: vec![],
            output: vec![],
        };
        let vals = vec![Value::Continuous(2.5)];
        assert!(evaluate_regression(&reg, &vals).approx_eq(Value::Continuous(5.0), 1e-9));
    }
}
