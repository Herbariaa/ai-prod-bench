from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def make_dataset(
    n_samples: int = 20000,
    n_features: int = 64,
    seed: int = 20261227,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    z = (
        0.95 * x[:, 0]
        - 0.75 * x[:, 1]
        + 0.60 * x[:, 2]
        + 0.50 * x[:, 3] * x[:, 4]
        + 0.40 * np.tanh(x[:, 5])
        - 0.35 * x[:, 6]
        + 0.25 * x[:, 7] ** 2
    )
    z = (z - z.mean()) / z.std()
    probability = 1.0 / (1.0 + np.exp(-2.85 * z))
    y = (rng.random(n_samples) < probability).astype(np.int64)
    return train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)


def export_onnx(model: MLPClassifier, n_features: int, path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes: list[Any] = []
    initializers: list[Any] = []
    current = "input"
    n_layers = len(model.coefs_)
    for idx, (weight, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
        w = weight.astype(np.float32)
        b = bias.astype(np.float32)
        initializers.append(numpy_helper.from_array(w, name=f"W{idx}"))
        initializers.append(numpy_helper.from_array(b, name=f"b{idx}"))
        matmul_out = f"matmul{idx}"
        add_out = f"add{idx}"
        nodes.append(helper.make_node("MatMul", [current, f"W{idx}"], [matmul_out]))
        nodes.append(helper.make_node("Add", [matmul_out, f"b{idx}"], [add_out]))
        if idx < n_layers - 1:
            relu_out = f"relu{idx}"
            nodes.append(helper.make_node("Relu", [add_out], [relu_out]))
            current = relu_out
        else:
            nodes.append(helper.make_node("Sigmoid", [add_out], ["prob"]))

    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", n_features])
    output_info = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch", 1])
    graph = helper.make_graph(nodes, "risk_mlp", [input_info], [output_info], initializer=initializers)
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx_model.ir_version = 8
    onnx.checker.check_model(onnx_model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, path)


def export_artifacts(config_path: Path, out_dir: Path, n_samples: int | None = None) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    n_samples = int(n_samples or config.get("n_samples", 20000))
    n_features = int(config.get("n_features", 64))
    hidden = tuple(config.get("hidden", [128, 64]))
    seed = int(config.get("seed", 20261227))
    x_train, x_test, y_train, y_test = make_dataset(n_samples, n_features, seed)
    model = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=80,
        early_stopping=True,
        n_iter_no_change=10,
        random_state=seed,
        verbose=False,
    )
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1].astype(np.float32)
    auc = float(roc_auc_score(y_test, proba))

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "risk_mlp.onnx"
    export_onnx(model, n_features, onnx_path)
    np.savez(out_dir / "test_data.npz", x_test=x_test, y_test=y_test, proba_numpy=proba)

    onnx_max_diff = None
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        sample = x_test[:256]
        ort_proba = session.run(None, {"input": sample})[0].reshape(-1)
        onnx_max_diff = float(np.max(np.abs(ort_proba - proba[:256])))
    except Exception as exc:  # pragma: no cover - optional local validation
        print(f"onnxruntime validation skipped: {exc}")

    metrics = {
        "synthetic": True,
        "n_samples": n_samples,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features": n_features,
        "hidden": list(hidden),
        "auc_numpy_fp32": auc,
        "onnxruntime_max_abs_diff": onnx_max_diff,
        "model": "sklearn.MLPClassifier -> ONNX MatMul/Add/Relu/Sigmoid",
        "note": "Synthetic risk-scoring proxy; not the company model and not the production AUC.",
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the synthetic risk MLP to ONNX.")
    parser.add_argument("--config", default="configs/tensorrt.json", type=Path)
    parser.add_argument("--out", default="artifacts", type=Path)
    parser.add_argument("--n-samples", default=None, type=int)
    args = parser.parse_args()
    metrics = export_artifacts(args.config, args.out, args.n_samples)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"wrote {args.out / 'risk_mlp.onnx'}")


if __name__ == "__main__":
    main()
