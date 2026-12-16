from pathlib import Path

import pytest

import pmmlruntime as pm


def _model():
    root = Path(__file__).resolve().parents[2]
    return str(root / "bench/pmml/DecisionTreeIris.pmml")


def test_get_available_providers():
    assert pm.get_available_providers() == ["CPU"]
    assert "get_available_providers" in pm.__all__


def test_unknown_provider_raises_value_error():
    with pytest.raises(ValueError) as excinfo:
        pm.InferenceSession(_model(), providers=["CUDAExecutionProvider"])
    msg = str(excinfo.value)
    assert "CPU" in msg
    assert "['CPU']" in msg


def test_unknown_provider_tuple_form_raises():
    with pytest.raises(ValueError):
        pm.InferenceSession(_model(), providers=[("GPU", {})])


def test_cpu_provider_forms_accepted():
    pm.InferenceSession(_model(), providers=["CPU"])
    pm.InferenceSession(_model(), providers=[("CPU", {})])
    pm.InferenceSession(
        _model(), providers=["CPU"], provider_options=[{"arena_mem": "1MB"}]
    )
    pm.InferenceSession(_model(), providers=[("CPU", {})], provider_options=[{}])


def test_provider_options_must_be_parallel():
    with pytest.raises(ValueError):
        pm.InferenceSession(
            _model(), providers=["CPU", "CPU"], provider_options=[{}]
        )


def test_session_options_setters_store_fields():
    opts = pm.SessionOptions()
    opts.set_intra_op_num_threads(2)
    opts.set_inter_op_num_threads(1)
    opts.add_config_entry("some.key", "some.value")
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1
    assert opts.config_entries == {"some.key": "some.value"}
    # Stored options must not break session construction.
    sess = pm.InferenceSession(_model(), sess_options=opts)
    out = sess.run(None, {"Petal.Length": 1.4, "Petal.Width": 0.2})
    assert "predictedValue" in out[0]


def test_session_options_negative_threads_raise():
    opts = pm.SessionOptions()
    with pytest.raises(ValueError):
        opts.set_intra_op_num_threads(-1)
    with pytest.raises(ValueError):
        opts.set_inter_op_num_threads(-2)


def test_run_options_fields_and_validation():
    ro = pm.RunOptions()
    assert ro.tag is None
    assert ro.log_verbosity_level == 0
    ro.tag = "scoring"
    ro.log_verbosity_level = 2
    assert ro.tag == "scoring"
    assert ro.log_verbosity_level == 2

    sess = pm.InferenceSession(_model())
    out = sess.run(None, {"Petal.Length": 1.4, "Petal.Width": 0.2}, run_options=ro)
    assert "predictedValue" in out[0]
    out = sess.run(None, {"Petal.Length": 1.4, "Petal.Width": 0.2}, run_options=None)
    assert "predictedValue" in out[0]
    with pytest.raises(TypeError):
        sess.run(None, {"Petal.Length": 1.4, "Petal.Width": 0.2}, run_options="nope")
