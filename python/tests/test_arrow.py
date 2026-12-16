from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")

import pmmlruntime as pm


def _iris():
    root = Path(__file__).resolve().parents[2]
    return pm.InferenceSession(str(root / "bench/pmml/DecisionTreeIris.pmml"))


def test_table_roundtrip():
    sess = _iris()
    table = pa.table(
        {
            "Petal.Length": [1.4, 6.0],
            "Petal.Width": [0.2, 2.5],
        }
    )
    out = sess.run(None, table)
    assert isinstance(out, pa.Table)
    assert out.num_rows == 2
    assert "predictedValue" in out.column_names
    expected = sess.run(
        None,
        [
            {"Petal.Length": 1.4, "Petal.Width": 0.2},
            {"Petal.Length": 6.0, "Petal.Width": 2.5},
        ],
    )
    assert out.column("predictedValue").to_pylist() == [
        row["predictedValue"] for row in expected
    ]


def test_table_output_names_filter():
    sess = _iris()
    table = pa.table({"Petal.Length": [1.4], "Petal.Width": [0.2]})
    out = sess.run(["predictedValue"], table)
    assert isinstance(out, pa.Table)
    assert out.column_names == ["predictedValue"]


def test_record_batch_roundtrip_returns_list_of_dicts():
    sess = _iris()
    batch = pa.record_batch(
        {
            "Petal.Length": [1.4, 6.0, 4.5],
            "Petal.Width": [0.2, 2.5, 1.5],
        }
    )
    out = sess.run(None, batch)
    assert isinstance(out, list)
    assert len(out) == 3
    assert all("predictedValue" in row for row in out)


def test_int_table_falls_back_to_pylist_and_scores():
    # Int64 columns are not materialized by the core RecordBatch path, so
    # this Table must go through the to_pylist() copy — and still be scored.
    sess = _iris()
    table = pa.table(
        {
            "Petal.Length": pa.array([1, 6], type=pa.int64()),
            "Petal.Width": [0.2, 2.5],
        }
    )
    out = sess.run(None, table)
    assert isinstance(out, pa.Table)
    assert out.num_rows == 2
    assert out.column("predictedValue").to_pylist() == ["setosa", "virginica"]


def test_run_rejects_bad_input_with_clear_error():
    sess = _iris()
    with pytest.raises(TypeError) as excinfo:
        sess.run(None, "not-a-dict")
    msg = str(excinfo.value)
    assert "dict or list[dict]" in msg
    assert "pyarrow" in msg
    assert "to_pylist" in msg
