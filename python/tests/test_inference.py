import pmmlruntime as pm
from pathlib import Path


def _root():
    return Path(__file__).resolve().parents[2]


def _iris():
    return pm.InferenceSession(str(_root() / "bench/pmml/DecisionTreeIris.pmml"))


def test_hello_not_exported():
    assert "hello" not in pm.__all__
    assert not hasattr(pm, "hello")


def test_inference_session_iris():
    sess = _iris()
    names = [f["name"] for f in sess.get_inputs()]
    assert "Petal.Length" in names
    assert "Petal.Width" in names
    # Species is the target (usageType=target), not an active input.
    assert "Species" not in names
    out = sess.run(None, {"Petal.Length": 1.4, "Petal.Width": 0.2})
    assert "predictedValue" in out[0]
    out2 = sess.run(["predictedValue"], {"Petal.Length": 1.4, "Petal.Width": 0.2})
    assert list(out2[0].keys()) == ["predictedValue"]


def test_batch_list_of_dicts_len_preserved():
    sess = _iris()
    batch = [
        {"Petal.Length": 1.4, "Petal.Width": 0.2},
        {"Petal.Length": 6.0, "Petal.Width": 2.5},
        {"Petal.Length": 4.5, "Petal.Width": 1.5},
    ]
    out = sess.run(None, batch)
    assert len(out) == len(batch)
    assert all("predictedValue" in row for row in out)


def test_categorical_str_input():
    # ClassificationOutputTest: boolean categorical `flag` drives the score
    # ("true" -> "1", "false" -> "0") via SimplePredicate on interned symbols.
    sess = pm.InferenceSession(str(_root() / "bench/pmml/ClassificationOutputTest.pmml"))
    out_true = sess.run(None, {"flag": "true"})
    out_false = sess.run(None, {"flag": "false"})
    # Score values "0"/"1" are numeric strings, surfaced as floats.
    assert out_true[0]["output_predictedValue"] == 1
    assert out_false[0]["output_predictedValue"] == 0


def test_categorical_schema_str_inputs():
    # CategoricalSchemaTest (association): all-string discrete inputs score.
    sess = pm.InferenceSession(str(_root() / "bench/pmml/CategoricalSchemaTest.pmml"))
    names = {f["name"] for f in sess.get_inputs()}
    assert {"Banana", "Coke", "Water"} <= names
    out = sess.run(
        None,
        {
            "Banana": "T",
            "Coke": "F",
            "Cracker": "T",
            "Nachos": "F",
            "Pear": "F",
            "Water": "T",
        },
    )
    assert len(out) == 1


def test_runtime_error_carries_pmml_error_code():
    import pytest

    with pytest.raises(RuntimeError) as excinfo:
        pm.InferenceSession.from_bytes(b"this is not pmml")
    assert "PMML_ERR_" in str(excinfo.value)
