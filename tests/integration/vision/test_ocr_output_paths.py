# Copyright 2026 JYPPX Training Framework Contributors
# Product: 六丁炼算 (Liuding Forge)
# Project alias: JYPPX Training Framework
# Licensed under the Apache License, Version 2.0.
"""Verify OCR recipe and output-path validation through the public CLI."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from test_workflow import png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--small-det-weights", type=Path)
    args = parser.parse_args()
    cli = args.cli.resolve()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="ocr-output-paths-") as directory:
        root = Path(directory)

        def write(name, value):
            (root / name).write_text(json.dumps(value), encoding="utf-8")

        def run(*arguments):
            return subprocess.run(
                [str(cli), *arguments], cwd=root, env=env, check=False,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
                encoding="utf-8", errors="replace",
            )

        for index in range(2):
            png(root / f"{index}.png", index)
        os.link(root / "0.png", root / "image-alias.png")
        write("detection.json", [
            {"image": f"{index}.png",
             "boxes": [{"quad": [[8, 12], [50, 12], [50, 33], [8, 33]]},
                       {"quad": [[9, 1], [14, 1], [10, 9], [10, 9]], "ignore": True}]}
            for index in range(2)
        ])
        write("recognition.json", [{"image": "0.png", "text": "OCR"}])
        (root / "dict.txt").write_bytes(b"O\nC\nR\n")
        write("det.json", {
            "schema_version": 1, "task": "det", "manifest": "detection.json",
            "height": 64, "width": 64, "batch": 2, "device": "cpu",
        })
        write("rec.json", {
            "schema_version": 1, "task": "rec", "manifest": "recognition.json",
            "dictionary": "dict.txt", "device": "cpu", "nrtr_mode": "paddle_3_7",
        })
        (root / "init.pdparams").write_bytes(b"training weight input")
        os.link(root / "init.pdparams", root / "init-alias.pdparams")
        inputs = {path: path.read_bytes() for path in root.iterdir()}
        for command, source in (("ocr", "--source"), ("ocr-eval", "--manifest")):
            response = run(command, source, "0.png", "--dictionary", "dict.txt",
                           "--det-weights", "init.pdparams", "--rec-weights", "init.pdparams",
                           "--granularity", "character", "--output", "granularity.json")
            assert response.returncode != 0 and "OCR granularity must be line or word" in response.stdout
            assert not (root / "granularity.json").exists()
            response = run(command, source, "0.png", "--dictionary", "dict.txt",
                           "--det-weights", "init.pdparams", "--rec-weights", "init.pdparams",
                           "--det-resize", "stretch", "--output", "resize.json")
            assert response.returncode != 0 and "OCR det-resize must be long-side or paddle-short-side" in response.stdout
            assert not (root / "resize.json").exists()
            response = run(command, source, "0.png", "--dictionary", "dict.txt",
                           "--det-weights", "init.pdparams", "--rec-weights", "init.pdparams",
                           "--det-model", "unregistered", "--output", "det-model.json")
            assert response.returncode != 0 and "Unknown OCR detector model" in response.stdout
            assert not (root / "det-model.json").exists()
            response = run(command, source, "0.png", "--dictionary", "dict.txt",
                           "--det-weights", "init.pdparams", "--rec-weights", "init.pdparams",
                           "--rec-model", "unregistered", "--output", "rec-model.json")
            assert response.returncode != 0 and "Unknown OCR recognition model" in response.stdout
            assert not (root / "rec-model.json").exists()
        training = ["ocr-train", "--checkpoint", "rejected.checkpoint", "--steps", "1"]
        validation = ["ocr-val", "--checkpoint", "valid.checkpoint"]

        medium_det = dict(json.loads((root / "det.json").read_bytes()),
                          det_model="ppocrv6_medium_det")
        write("medium-det.json", dict(medium_det, det_freeze_bn_stats=True))
        response = run(*training, "--recipe", "medium-det.json")
        assert response.returncode != 0 and "OCR det_freeze_bn_stats requires --init-weights or --resume" in response.stdout
        assert not (root / "rejected.checkpoint").exists()

        for recipe, field, value, message in (
            ("det.json", "det_model", "unknown", "Unknown OCR detector model"),
            ("rec.json", "det_model", "ppocrv6_small_det", "OCR det_model requires a detection recipe"),
            ("det.json", "ctc_l2", 0, "Detection recipe takes no ctc_l2"),
            ("det.json", "ctc_hidden_l2", 0, "Detection recipe takes no ctc_hidden_l2"),
            *(("rec.json", field, value, f"OCR {field} must be a finite nonnegative number")
              for field in ("l2", "ctc_l2", "ctc_hidden_l2")
              for value in (-1e-5, "0", True, None)),
            ("det.json", "lr_schedule", "cosine", "OCR lr_schedule must be constant or paddle_cosine"),
            ("det.json", "warmup_epochs", 1, "OCR warmup_epochs requires paddle_cosine"),
            ("det.json", "warmup_epochs", -1, "OCR recipe requires an unsigned integer: warmup_epochs"),
            ("rec.json", "paddle_ema_decay", .9998, "OCR paddle_ema_decay requires a detection recipe"),
            *(("det.json", "paddle_ema_decay", value, "OCR paddle_ema_decay must be a number in [0,1)")
              for value in (-.01, 1, True, None)),
        ):
            specification = json.loads((root / recipe).read_bytes())
            write("invalid-l2.json", dict(specification, **{field: value}))
            result = run(*training, "--recipe", "invalid-l2.json")
            assert result.returncode != 0 and message in result.stdout, result.stdout
            assert not (root / "rejected.checkpoint").exists()

        small_rec = dict(json.loads((root / "rec.json").read_bytes()),
                         rec_model="ppocrv6_small_rec")
        for height in (32, 64):
            write("small-rec.json", dict(small_rec, height=height))
            response = run(*validation, "--recipe", "small-rec.json")
            assert response.returncode != 0 and "Invalid OCR recipe device, canvas" in response.stdout
        write("small-rec.json", dict(small_rec, height=40))
        response = run(*training, "--recipe", "small-rec.json")
        assert response.returncode != 0 and "Invalid OCR recipe device, canvas" in response.stdout
        assert not (root / "rejected.checkpoint").exists()
        for name, specification, message in (
            ("tiny-multi.json", dict(json.loads((root / "rec.json").read_bytes()), rec_sampling="multi_scale"),
             "OCR rec_sampling requires small or medium recognition"),
            ("small-multi-height.json", dict(small_rec, rec_sampling="multi_scale", height=32),
             "OCR multi_scale recognition requires the default 48 x 320 canvas"),
            ("small-multi-width.json", dict(small_rec, rec_sampling="multi_scale", width=256),
             "OCR multi_scale recognition requires the default 48 x 320 canvas"),
            ("tiny-frozen.json", dict(json.loads((root / "rec.json").read_bytes()), rec_freeze_backbone=True),
             "OCR rec_freeze_backbone requires small or medium recognition"),
            ("small-frozen-type.json", dict(small_rec, rec_freeze_backbone="true"),
             "OCR rec_freeze_backbone requires small or medium recognition and a boolean"),
            ("small-frozen-scratch.json", dict(small_rec, rec_freeze_backbone=True),
             "OCR rec_freeze_backbone requires --init-weights or --resume"),
        ):
            write(name, specification)
            response = run(*training, "--recipe", name)
            assert response.returncode != 0 and message in response.stdout, response.stdout
            assert not (root / "rejected.checkpoint").exists()

        def reject(command, recipe, output):
            result = run(*command, "--recipe", recipe, "--output", output)
            assert result.returncode != 0, (command, output, result.stdout)
            assert "OCR output path aliases an input file" in result.stdout, result.stdout
            assert not (root / "rejected.checkpoint").exists()
            for path, original in inputs.items():
                assert path.read_bytes() == original, path.name

        for output in ("detection.json", "image-alias.png"):
            reject(training, "det.json", output)
        reject(training, "rec.json", "dict.txt")
        reject([*training, "--init-weights", "init.pdparams"], "rec.json", "init-alias.pdparams")
        result = run(*training, "--recipe", "det.json", "--init-weights", "init.pdparams")
        assert result.returncode != 0 and "requires a paddle_3_7 recognition recipe or ppocrv6_small_det" in result.stdout
        assert not (root / "rejected.checkpoint").exists()
        reject(["ocr-train", "--checkpoint", "init-alias.pdparams", "--steps", "1",
                "--init-weights", "init.pdparams"], "rec.json", "rejected-report.json")
        reject(["ocr-val", "--weights", "init.pdparams"], "rec.json", "init-alias.pdparams")

        result = run("ocr-train", "--recipe", "det.json", "--steps", "1",
                     "--checkpoint", "valid.checkpoint", "--output", "training-report.json")
        assert result.returncode == 0, result.stdout
        metrics = json.loads((root / "training-report.json").read_bytes())
        assert metrics["updates"] == 1 and metrics["completed"], metrics
        checkpoint = root / "valid.checkpoint"
        inputs[checkpoint] = checkpoint.read_bytes()

        result = run(*validation, "--recipe", "medium-det.json",
                     "--output", "wrong-det-checkpoint.json")
        assert result.returncode != 0 and "OCR detector checkpoint model mismatch" in result.stdout
        assert not (root / "wrong-det-checkpoint.json").exists()

        write("pages.json", [{"image": "0.png", "boxes": [
            {"quad": [[8, 12], [50, 12], [50, 33], [8, 33]], "text": "OCR"}
        ]}])
        for entrypoint in (("ocr", "--source", "0.png"), ("ocr-eval", "--manifest", "pages.json")):
            result = run(*entrypoint, "--dictionary", "dict.txt", "--rec-model", "ppocrv6_small_rec",
                         "--det-checkpoint", "valid.checkpoint", "--rec-checkpoint", "valid.checkpoint",
                         "--output", "wrong-rec-checkpoint.json")
            assert result.returncode != 0 and "OCR recognition checkpoint model mismatch" in result.stdout
            assert not (root / "wrong-rec-checkpoint.json").exists()

        for output in ("detection.json", "image-alias.png"):
            reject(validation, "det.json", output)
        reject(validation, "rec.json", "dict.txt")

        result = run(*validation, "--recipe", "det.json", "--output", "validation-report.json")
        assert result.returncode == 0, result.stdout
        metrics = json.loads((root / "validation-report.json").read_bytes())
        assert metrics["task"] == "det" and metrics["samples"] == 2, metrics

        scheduled = dict(json.loads((root / "det.json").read_bytes()),
                         epochs=3, lr_schedule="paddle_cosine", warmup_epochs=1)
        write("scheduled.json", scheduled)
        write("overlong.json", dict(scheduled, warmup_epochs=4))
        result = run(*training, "--recipe", "overlong.json")
        assert result.returncode != 0 and "OCR warmup_epochs exceeds epochs" in result.stdout
        assert not (root / "rejected.checkpoint").exists()

        def scheduled_run(label, steps, resume=None, recipe="scheduled.json"):
            command = ["ocr-train", "--recipe", recipe, "--steps", str(steps),
                       "--checkpoint", f"{label}.checkpoint", "--output", f"{label}.json"]
            if resume:
                command += ["--resume", f"{resume}.checkpoint"]
            response = run(*command)
            assert response.returncode == 0, response.stdout
            return json.loads((root / f"{label}.json").read_bytes())

        first = scheduled_run("warmup", 1)
        assert first["next_step"] == 1 and first["last_learning_rate"] == 0, first
        second = scheduled_run("base", 1, resume="warmup")
        assert second["next_step"] == 2 and second["last_learning_rate"] == .001, second
        continuous = scheduled_run("continuous", 3)
        resumed = scheduled_run("resumed", 2, resume="warmup")
        assert continuous["completed"] and resumed["completed"], (continuous, resumed)
        assert continuous["last_loss"] == resumed["last_loss"], (continuous, resumed)
        assert math.isclose(resumed["last_learning_rate"], .00075, rel_tol=1e-14), resumed
        assert continuous["last_learning_rate"] == resumed["last_learning_rate"], (continuous, resumed)

        write("changed-schedule.json", dict(scheduled, warmup_epochs=0))
        result = run(*training, "--recipe", "changed-schedule.json", "--resume", "warmup.checkpoint")
        assert result.returncode != 0 and "OCR resume requires the same recipe" in result.stdout
        assert not (root / "rejected.checkpoint").exists()

        write("ema.json", dict(scheduled, paddle_ema_decay=.9998))
        first = scheduled_run("ema-warmup", 1, recipe="ema.json")
        assert first["recipe"]["paddle_ema_decay"] == .9998, first
        ema_continuous = scheduled_run("ema-continuous", 3, recipe="ema.json")
        ema_resumed = scheduled_run("ema-resumed", 2, resume="ema-warmup", recipe="ema.json")
        assert ema_continuous == dict(ema_resumed, updates=3), (ema_continuous, ema_resumed)
        assert ema_continuous["last_loss"] == continuous["last_loss"], ema_continuous
        for label in ("ema-continuous", "ema-resumed"):
            response = run("ocr-val", "--recipe", "det.json", "--checkpoint", f"{label}.checkpoint",
                           "--output", f"{label}-val.json")
            assert response.returncode == 0, response.stdout
        assert (root / "ema-continuous-val.json").read_bytes() == (root / "ema-resumed-val.json").read_bytes()
        small = dict(scheduled, det_model="ppocrv6_small_det", l2=1e-5, paddle_ema_decay=.9997)
        write("small.json", small)
        if args.small_det_weights:
            small_det_weights = args.small_det_weights.resolve()
            weight_digest = hashlib.sha256(small_det_weights.read_bytes()).hexdigest()
            assert weight_digest == "5043d4ccc8d63402ccea8feefcee4db57077431a873e78d2191836a178a492da"
            write("small-frozen-det.json", dict(small, det_freeze_bn_stats=True))
            result = run(*training, "--recipe", "small-frozen-det.json")
            assert result.returncode != 0 and "OCR det_freeze_bn_stats requires --init-weights or --resume" in result.stdout
            result = run("ocr-train", "--recipe", "small-frozen-det.json", "--checkpoint",
                         "small-initialized.checkpoint", "--init-weights",
                         str(small_det_weights), "--steps", "1",
                         "--output", "small-initialized.json")
            assert result.returncode == 0, result.stdout
            initialized = json.loads((root / "small-initialized.json").read_bytes())
            assert initialized["updates"] == 1 and initialized["recipe"]["det_freeze_bn_stats"]
            assert initialized["initial_weights_sha256"] == weight_digest
            result = run(*training, "--recipe", "small.json", "--resume", "small-initialized.checkpoint")
            assert result.returncode != 0 and "OCR resume requires the same recipe" in result.stdout
            result = run("ocr-train", "--recipe", "small-frozen-det.json", "--checkpoint",
                         "small-initialized.checkpoint", "--resume",
                         "small-initialized.checkpoint", "--steps", "2",
                         "--output", "small-init-resumed.json")
            assert result.returncode == 0, result.stdout
            resumed = json.loads((root / "small-init-resumed.json").read_bytes())
            assert resumed["completed"] and resumed["next_step"] == 3
            assert resumed["initial_weights_sha256"] == weight_digest
            result = run("ocr-train", "--recipe", "small-frozen-det.json", "--checkpoint",
                         "small-init-continuous.checkpoint", "--init-weights", str(small_det_weights),
                         "--steps", "3", "--output", "small-init-continuous.json")
            assert result.returncode == 0, result.stdout
            full = json.loads((root / "small-init-continuous.json").read_bytes())
            assert full == dict(resumed, updates=3), (full, resumed)
            response = run("ocr-val", "--recipe", "small.json", "--checkpoint",
                           "small-initialized.checkpoint", "--output", "small-init-resumed-val.json")
            assert response.returncode == 0, response.stdout
            metrics = json.loads((root / "small-init-resumed-val.json").read_bytes())
            assert metrics["task"] == "det" and metrics["samples"] == 2
        scheduled_run("small-warmup", 1, recipe="small.json")
        small_full = scheduled_run("small-full", 3, recipe="small.json")
        small_resumed = scheduled_run("small-resumed", 2, resume="small-warmup", recipe="small.json")
        assert small_full["recipe"]["det_model"] == "ppocrv6_small_det"
        assert small_full == dict(small_resumed, updates=3), (small_full, small_resumed)
        for label in ("small-full", "small-resumed"):
            response = run("ocr-val", "--recipe", "small.json", "--checkpoint", f"{label}.checkpoint",
                           "--output", f"{label}-val.json")
            assert response.returncode == 0, response.stdout
        assert (root / "small-full-val.json").read_bytes() == (root / "small-resumed-val.json").read_bytes()
        response = run("ocr-val", "--recipe", "small.json", "--checkpoint", "ema-continuous.checkpoint")
        assert response.returncode != 0 and "OCR detector checkpoint model mismatch" in response.stdout
        for recipe, checkpoint in (("ema.json", "warmup"), ("scheduled.json", "ema-warmup"),
                                   ("small.json", "ema-warmup"), ("ema.json", "small-warmup")):
            result = run(*training, "--recipe", recipe, "--resume", f"{checkpoint}.checkpoint")
            assert result.returncode != 0 and "OCR resume requires the same recipe" in result.stdout
            assert not (root / "rejected.checkpoint").exists()


if __name__ == "__main__":
    main()
