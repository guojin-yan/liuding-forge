# Copyright 2026 JYPPX Training Framework Contributors
# Licensed under the Apache License, Version 2.0.
"""Generate a differential fixture from a pinned Paddle PP-OCRv6 detector."""

import argparse
import json
from pathlib import Path

import numpy as np
import paddle
from paddle import inference
from safetensors.numpy import save_file

from generate_ppocrv6_tiny_rec_reference import verified_bytes


MODEL_HASHES = {
    "tiny": (
        "935c18972799dd8f2a2ff424b9f8b2c6adee4b89f3a76f0746210ec33ba9b3d8",
        "853f7ed317d4f2f80de646842e5bbc32f9d39c601562cbe466cda42e4bafb1b1",
    ),
    "small": (
        "89240f689a4a77aad75ef55a8df0a15c8e1d4980a327d17e58f24bbadde5aeab",
        "5043d4ccc8d63402ccea8feefcee4db57077431a873e78d2191836a178a492da",
    ),
    "medium": (
        "0f1a7ec35da36173529c7a60238b7f7919e3831929c3f700ad90ad4896adecd5",
        "85218d2e3d98f5a21c58b4220627be923a97aee5db3cc71f39536ab31ac53960",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("static_model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--capacity", choices=MODEL_HASHES, default="tiny")
    args = parser.parse_args()
    if paddle.__version__ != "3.3.1":
        raise RuntimeError("This fixture uses PaddlePaddle CPU 3.3.1")
    graph = args.static_model_dir / "inference.json"
    weights = args.static_model_dir / "inference.pdiparams"
    graph_sha, weights_sha = MODEL_HASHES[args.capacity]
    graph_bytes = verified_bytes(graph, graph_sha)
    weights_bytes = verified_bytes(weights, weights_sha)
    paddle.set_device("cpu")
    config = inference.Config(str(graph), str(weights))
    config.disable_gpu()
    config.disable_mkldnn()
    config.set_cpu_math_library_num_threads(1)
    predictor = inference.create_predictor(config)
    source = predictor.get_input_handle(predictor.get_input_names()[0])
    result = predictor.get_output_handle(predictor.get_output_names()[0])
    outputs = {}
    for height, width in ((32, 32), (64, 96), (128, 160)):
        i = np.arange(2 * 3 * height * width, dtype=np.int32)
        x = (((i * 71 % 257).astype(np.float32) - 128) / 64).reshape(2, 3, height, width)
        source.reshape(x.shape)
        source.copy_from_cpu(x)
        predictor.run()
        outputs[f"input_{height}"] = x
        outputs[f"output_{height}"] = result.copy_to_cpu()

    if args.image is not None:
        import cv2

        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError("Cannot decode OCR pipeline fixture")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if args.capacity == "medium":
            resized = cv2.resize(image, (640, 384)).astype(np.float32)
            mean = np.array([0.485, 0.456, 0.406], np.float32)
            std = np.array([0.229, 0.224, 0.225], np.float32)
            x = np.ascontiguousarray(((resized / np.float32(255) - mean) / std)
                                     .transpose(2, 0, 1)[None])
            source.reshape(x.shape)
            source.copy_from_cpu(x)
            predictor.run()
            outputs["real_input"] = x
            outputs["real_output"] = result.copy_to_cpu()

    paddle.enable_static()
    executor = paddle.static.Executor(paddle.CPUPlace())
    paddle.static.load_inference_model(str(graph.with_suffix("")), executor)
    scope = paddle.static.global_scope()
    ops = json.loads(graph_bytes)["program"]["regions"][0]["blocks"][0]["ops"]
    names = [op["A"][-1] for op in ops if op["#"] == "p"]
    expected_count = 257 if args.capacity == "medium" else 162
    if len(names) != expected_count or len(set(names)) != expected_count:
        raise ValueError("Unexpected detector state inventory")
    state = {name: np.array(scope.find_var(name).get_tensor()) for name in names}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "detector.pdiparams").write_bytes(weights_bytes)
    save_file(outputs, args.output_dir / "detector_forward.safetensors")
    save_file(state, args.output_dir / "detector_state.safetensors")
    if args.image is not None:
        save_file({"image_rgb": image_rgb}, args.output_dir / "pipeline_image.safetensors")


if __name__ == "__main__":
    main()
