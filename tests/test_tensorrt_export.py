from pathlib import Path

import onnxruntime as ort
import numpy as np

from prodbench.tensorrt.export import export_artifacts


def test_onnx_export_matches_sklearn(tmp_path):
    metrics = export_artifacts(
        Path("configs/tensorrt.json"), tmp_path, n_samples=2000
    )
    assert (tmp_path / "risk_mlp.onnx").exists()
    assert metrics["auc_numpy_fp32"] > 0.6
    assert metrics["onnxruntime_max_abs_diff"] is not None
    assert metrics["onnxruntime_max_abs_diff"] < 1e-5

    data = np.load(tmp_path / "test_data.npz")
    session = ort.InferenceSession(
        str(tmp_path / "risk_mlp.onnx"), providers=["CPUExecutionProvider"]
    )
    out = session.run(None, {"input": data["x_test"][:16]})[0].reshape(-1)
    assert np.allclose(out, data["proba_numpy"][:16], atol=1e-5)
