# Copyright 2026 JYPPX Training Framework Contributors
# Licensed under the Apache License, Version 2.0.
"""Generate offline test fixtures with the official Paddle CPU runtime."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import paddle
from paddle import inference
from safetensors.numpy import save_file


def verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected published asset: {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("static_model_dir", type=Path)
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if paddle.__version__ != "3.3.1":
        raise RuntimeError("This fixture uses PaddlePaddle CPU 3.3.1")

    graph = args.static_model_dir / "inference.json"
    weights = args.static_model_dir / "inference.pdiparams"
    graph_bytes = verified_bytes(
        graph, "b5b14770c7dcf092781e92f4278a2ae5f95048f08b4b8a04140e88cb2745f147"
    )
    weight_bytes = verified_bytes(
        weights, "bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57"
    )
    dictionary_bytes = verified_bytes(
        args.dictionary,
        "c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd",
    )

    paddle.set_device("cpu")
    config = inference.Config(str(graph), str(weights))
    config.disable_gpu()
    config.disable_mkldnn()
    config.set_cpu_math_library_num_threads(1)
    predictor = inference.create_predictor(config)
    (input_name,) = predictor.get_input_names()
    (output_name,) = predictor.get_output_names()
    source = predictor.get_input_handle(input_name)
    result = predictor.get_output_handle(output_name)
    probabilities = {}
    for width in (32, 95, 320):
        indices = np.arange(2 * 3 * 48 * width, dtype=np.int32)
        pixels = (((indices * 71 % 257).astype(np.float32) - 128) / 128).reshape(
            2, 3, 48, width
        )
        source.reshape(pixels.shape)
        source.copy_from_cpu(pixels)
        predictor.run()
        probabilities[f"probabilities_{width}"] = result.copy_to_cpu()

    paddle.enable_static()
    executor = paddle.static.Executor(paddle.CPUPlace())
    paddle.static.load_inference_model(str(graph.with_suffix("")), executor)
    scope = paddle.static.global_scope()
    ops = json.loads(graph_bytes)["program"]["regions"][0]["blocks"][0]["ops"]
    names = [op["A"][-1] for op in ops if op["#"] == "p"]
    state = {name: np.array(scope.find_var(name).get_tensor()) for name in names}
    if len(state) != 90:
        raise ValueError("Unexpected Paddle deployment state inventory")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "inference.pdiparams").write_bytes(weight_bytes)
    (args.output_dir / "dictionary.txt").write_bytes(dictionary_bytes)
    save_file(probabilities, args.output_dir / "paddle.safetensors")
    save_file(state, args.output_dir / "paddle_state.safetensors")


if __name__ == "__main__":
    main()
