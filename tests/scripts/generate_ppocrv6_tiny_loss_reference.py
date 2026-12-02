# Copyright 2026 JYPPX Training Framework Contributors
# Licensed under the Apache License, Version 2.0.
"""Evaluate PP-OCRv6 tiny losses directly from pinned PaddleOCR v3.7.0."""

import argparse
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import paddle
from safetensors.numpy import save_file


def load_loss(root, name, cls):
    # Bypass package __init__, which imports unrelated training dependencies.
    package = types.ModuleType("paddle_ocr_loss_reference")
    package.__path__ = [str(root / "ppocr" / "losses")]
    sys.modules[package.__name__] = package
    return getattr(importlib.import_module(f"{package.__name__}.{name}"), cls)


def floats(shape, multiplier, shift=0):
    x = np.arange(np.prod(shape), dtype=np.int32)
    return (((x * multiplier + shift) % 97 - 48) / 64).astype(np.float32).reshape(shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paddle_ocr", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if paddle.__version__ != "3.3.1":
        raise RuntimeError("PaddlePaddle CPU 3.3.1 is required")
    paddle.set_device("cpu")
    root = args.paddle_ocr.resolve()
    ctc_loss = load_loss(root, "rec_ctc_loss", "CTCLoss")()
    nrtr_loss = load_loss(root, "rec_nrtr_loss", "NRTRLoss")()
    db_loss = load_loss(root, "det_db_loss", "DBLoss")(
        main_loss_type="DiceFocalLoss", focal_alpha=0.25, focal_gamma=2.5,
        aux_weight_p4=0.2, aux_weight_p3=0.3, aux_weight_p2=0.4,
    )
    ctc = paddle.to_tensor(floats((2, 40, 6906), 31), stop_gradient=False)
    nrtr = paddle.to_tensor(floats((2, 3, 6909), 29), stop_gradient=False)
    labels = paddle.to_tensor([[1, 1], [3, 0]])
    tokens = paddle.to_tensor([[2, 4, 4, 3], [2, 6, 3, 0]])
    lengths = paddle.to_tensor([2, 1])
    ctc_value = ctc_loss(ctc, [None, labels, lengths])["loss"]
    nrtr_value = nrtr_loss(nrtr, [None, tokens, lengths])["loss"]
    (ctc_value + nrtr_value).backward()
    tensors = dict(ctc=ctc, nrtr=nrtr, labels=labels, tokens=tokens, lengths=lengths,
                   ctc_loss=ctc_value, nrtr_loss=nrtr_value,
                   ctc_gradient=ctc.grad.contiguous(), nrtr_gradient=nrtr.grad)

    shape = (2, 3, 8, 11)
    keys = ("maps", "aux_maps_p4", "aux_maps_p3", "aux_maps_p2")
    maps = {key: paddle.to_tensor(0.5 + floats(shape, 17, i * 11) * 0.6,
                                  stop_gradient=False) for i, key in enumerate(keys)}
    mask_shape = (2, 8, 11)
    indices = np.arange(np.prod(mask_shape)).reshape(mask_shape)
    targets = dict(shrink=(indices % 9 < 3).astype(np.float32),
                   shrink_mask=(indices % 19 != 0).astype(np.float32),
                   threshold=0.5 + floats(mask_shape, 11) * 0.25,
                   threshold_mask=(indices % 13 < 6).astype(np.float32))
    maps_loss = db_loss(maps, [None] + [paddle.to_tensor(targets[field]) for field in
                        ("threshold", "threshold_mask", "shrink", "shrink_mask")])
    maps_loss["loss"].backward()
    tensors.update(maps)
    tensors.update({f"{key}_gradient": value.grad for key, value in maps.items()})
    tensors["db_loss"] = maps_loss["loss"]
    tensors["db_main"] = sum(maps_loss[key] for key in
                             ("loss_shrink_maps", "loss_threshold_maps", "loss_binary_maps"))
    tensors.update({f"db_aux{i}": maps_loss[f"loss_{key}"] for i, key in enumerate(keys[1:])})
    save_file({**targets, **{key: value.numpy() for key, value in tensors.items()}}, args.output)


if __name__ == "__main__":
    main()
