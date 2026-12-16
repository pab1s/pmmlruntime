//! Regression tests for nested-`MiningModel` evaluation and probability outputs.
//!
//! Covers the gradient-boosting shape (`MiningModel modelChain` of
//! `[inner MiningModel sum of Regression stumps] -> [Regression classification]`),
//! where the inner sum produces `decisionFunction(event) = 3.5 * x` and the
//! final logistic regression yields `probability(event) = sigmoid(3.5 * x)`,
//! plus `TreeModel` leaf probabilities (Iris) and a plain numeric regression.

use pmmlruntime::base::Value;
use pmmlruntime::session::batch::Batch;
use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
use std::collections::HashMap;
use std::path::PathBuf;

fn load_fixture(name: &str) -> Session {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/pmml")
        .join(name);
    let env = PmmlEnv::new();
    Session::from_file(
        &env,
        path.to_str().expect("utf8 path"),
        SessionOptions::default(),
    )
    .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()))
}

fn run_one(sess: &Session, input: &HashMap<String, Value>) -> HashMap<String, Value> {
    sess.run(input as &dyn Batch)
        .expect("run")
        .into_single()
        .expect("single output row")
}

fn continuous(row: &HashMap<String, Value>, key: &str) -> f64 {
    match row.get(key) {
        Some(Value::Continuous(v)) => *v,
        other => panic!(
            "expected Continuous at {key:?}, got {other:?}; row keys: {:?}",
            row.keys().collect::<Vec<_>>()
        ),
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: actual={actual} expected={expected} tol={tol}"
    );
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn gradient_booster_zero_is_even_odds() {
    // x = 0 -> decisionFunction(event) = 3.5 * 0 = 0 -> sigmoid(0) = 0.5.
    let sess = load_fixture("GradientBoosterTest.pmml");
    let mut input = HashMap::new();
    input.insert("x".to_string(), Value::Continuous(0.0));
    let row = run_one(&sess, &input);
    assert_close(
        continuous(&row, "probability(event)"),
        0.5,
        1e-12,
        "probability(event) at x=0",
    );
    assert_close(
        continuous(&row, "probability(no event)"),
        0.5,
        1e-12,
        "probability(no event) at x=0",
    );
}

#[test]
fn gradient_booster_positive_x() {
    // x = 1 -> decisionFunction(event) = 3.5 -> probability(event) = sigmoid(3.5).
    // decisionFunction(event) is an intermediate (first-segment) output, not a
    // top-level output, so it is asserted through the probability value.
    let sess = load_fixture("GradientBoosterTest.pmml");
    let mut input = HashMap::new();
    input.insert("x".to_string(), Value::Continuous(1.0));
    let row = run_one(&sess, &input);
    let p_event = continuous(&row, "probability(event)");
    let p_no_event = continuous(&row, "probability(no event)");
    assert_close(p_event, sigmoid(3.5), 1e-6, "probability(event) at x=1");
    assert_close(
        p_no_event,
        1.0 - sigmoid(3.5),
        1e-6,
        "probability(no event) at x=1",
    );
    assert_close(p_event + p_no_event, 1.0, 1e-12, "probabilities sum at x=1");
    assert_eq!(
        row.get("predictedValue"),
        sess.symbol_id("event").map(Value::Discrete).as_ref()
    );
}

#[test]
fn gradient_booster_negative_x() {
    // x = -1 -> decisionFunction(event) = -3.5 -> probability(event) = sigmoid(-3.5).
    let sess = load_fixture("GradientBoosterTest.pmml");
    let mut input = HashMap::new();
    input.insert("x".to_string(), Value::Continuous(-1.0));
    let row = run_one(&sess, &input);
    assert_close(
        continuous(&row, "probability(event)"),
        sigmoid(-3.5),
        1e-6,
        "probability(event) at x=-1",
    );
    assert_close(
        continuous(&row, "probability(no event)"),
        1.0 - sigmoid(-3.5),
        1e-6,
        "probability(no event) at x=-1",
    );
    assert_eq!(
        row.get("predictedValue"),
        sess.symbol_id("no event").map(Value::Discrete).as_ref()
    );
}

#[test]
fn gradient_booster_parallel_batch_probabilities() {
    // 300 rows exercises the provider's parallel (rayon) branch, which must
    // produce the same probabilities as the serial branch.
    let sess = load_fixture("GradientBoosterTest.pmml");
    let xs = [0.0, 1.0, -1.0];
    let batch: Vec<HashMap<String, Value>> = (0..300)
        .map(|i| {
            let mut m = HashMap::new();
            m.insert("x".to_string(), Value::Continuous(xs[i % 3]));
            m
        })
        .collect();
    let rows = sess.run(&batch as &dyn Batch).unwrap().into_rows();
    assert_eq!(rows.len(), 300);
    for (i, row) in rows.iter().enumerate() {
        let x = xs[i % 3];
        assert_close(
            continuous(row, "probability(event)"),
            sigmoid(3.5 * x),
            1e-6,
            "batch probability(event)",
        );
    }
}

#[test]
fn iris_tree_probabilities() {
    // Petal.Length=1.4 / Petal.Width=0.2 lands in the pure setosa leaf (50/0/0).
    let sess = load_fixture("DecisionTreeIris.pmml");
    let mut input = HashMap::new();
    input.insert("Petal.Length".to_string(), Value::Continuous(1.4));
    input.insert("Petal.Width".to_string(), Value::Continuous(0.2));
    let row = run_one(&sess, &input);
    let p_setosa = continuous(&row, "probability(setosa)");
    let p_versicolor = continuous(&row, "probability(versicolor)");
    let p_virginica = continuous(&row, "probability(virginica)");
    assert_close(p_setosa, 1.0, 1e-12, "probability(setosa)");
    assert_close(p_versicolor, 0.0, 1e-12, "probability(versicolor)");
    assert_close(p_virginica, 0.0, 1e-12, "probability(virginica)");
    assert_close(
        p_setosa + p_versicolor + p_virginica,
        1.0,
        1e-12,
        "iris probabilities sum",
    );
    assert_eq!(
        row.get("predictedValue"),
        sess.symbol_id("setosa").map(Value::Discrete).as_ref()
    );
}

#[test]
fn regression_output_numeric_predicted_value() {
    // RegressionOutputTest: y = 2 * input -> input=3 yields Double 6.0.
    let sess = load_fixture("RegressionOutputTest.pmml");
    let mut input = HashMap::new();
    input.insert("input".to_string(), Value::Continuous(3.0));
    let row = run_one(&sess, &input);
    assert_close(
        continuous(&row, "predictedValue"),
        6.0,
        1e-12,
        "predictedValue (regression)",
    );
    assert_close(continuous(&row, "RawResult"), 6.0, 1e-12, "RawResult");
}
