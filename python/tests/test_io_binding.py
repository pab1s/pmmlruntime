from pathlib import Path

import pmmlruntime as pm


def _iris():
    root = Path(__file__).resolve().parents[2]
    return pm.InferenceSession(str(root / "bench/pmml/DecisionTreeIris.pmml"))


def test_io_binding_roundtrip_bind_input():
    sess = _iris()
    binding = sess.io_binding()
    assert binding.get_outputs() == []
    binding.bind_input("Petal.Length", 1.4)
    binding.bind_input("Petal.Width", 0.2)
    binding.bind_output("predictedValue")
    sess.run_with_iobinding(None, binding)
    out = binding.get_outputs()
    assert len(out) == 1
    assert list(out[0].keys()) == ["predictedValue"]
    expected = sess.run(None, {"Petal.Length": 1.4, "Petal.Width": 0.2})
    assert out[0]["predictedValue"] == expected[0]["predictedValue"]


def test_io_binding_bind_inputs_and_outputs():
    sess = _iris()
    binding = sess.io_binding()
    binding.bind_inputs(
        [
            {"Petal.Length": 1.4, "Petal.Width": 0.2},
            {"Petal.Length": 6.0, "Petal.Width": 2.5},
        ]
    )
    binding.bind_outputs(["predictedValue"])
    # Single-argument ORT-style call: run_with_iobinding(binding)
    sess.run_with_iobinding(binding)
    out = binding.get_outputs()
    assert len(out) == 2
    assert all(list(row.keys()) == ["predictedValue"] for row in out)


def test_io_binding_bind_inputs_dict():
    sess = _iris()
    binding = pm.IoBinding()
    binding.bind_inputs({"Petal.Length": 6.0, "Petal.Width": 2.5})
    sess.run_with_iobinding(pm.RunOptions(), binding)
    out = binding.get_outputs()
    assert len(out) == 1
    assert "predictedValue" in out[0]
