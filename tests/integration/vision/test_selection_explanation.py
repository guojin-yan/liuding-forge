# Copyright 2026 JYPPX Training Framework Contributors
# Product: 六丁炼算 (Liuding Forge)
# Project alias: JYPPX Training Framework
# Licensed under the Apache License, Version 2.0.
"""Check the optional native vision selection report and legacy recipe output."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    cli = parser.parse_args().cli.resolve()
    with tempfile.TemporaryDirectory(prefix="vision-selection-") as directory:
        root = Path(directory)
        input_path = root / "recipe.json"
        report_path = root / "selection.json"
        base = {
            "model": {"architecture": "yolov8n", "task": "detect",
                      "variant": "p5", "num_classes": 1},
            "dataset": {"format": "yolo", "source": "dataset.yaml"},
            "validation": {"format": "yolo", "source": "dataset.yaml",
                           "split": "validation"},
            "image_size": 64,
            "early_stopping_patience": 2,
        }

        def check(*args, path=input_path):
            result = subprocess.run(
                [str(cli), "check", "--recipe", str(path), *map(str, args)],
                cwd=root, capture_output=True, timeout=30)
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            assert not result.stderr, result.stderr
            return json.loads(result.stdout) if result.stdout else None

        cases = [
            ({}, "validation.map", True, "automatic", None, False),
            ({"full_validation_metrics": False, "selection_maximize": True},
             "validation.loss", False, "automatic", True, False),
            ({"selection_metric": "validation.loss"},
             "validation.loss", True, "legacy_default", None, True),
            ({"selection_metric": "validation.loss", "selection_maximize": True},
             "validation.loss", True, "explicit", True, True),
            ({"selection_metric": "validation.loss", "selection_maximize": False},
             "validation.loss", False, "explicit", False, False),
            ({"selection_metric": "validation.ap50", "selection_maximize": False},
             "validation.ap50", False, "explicit", False, True),
        ]
        for patch, metric, maximize, source, configured, warning in cases:
            input_path.write_text(json.dumps({**base, **patch}), encoding="utf-8")
            normalized = check()
            assert normalized["selection_metric"] == patch.get("selection_metric", "auto")
            assert normalized["selection_maximize"] == patch.get("selection_maximize", True)
            explanation = check("--explain-selection")
            assert explanation["schema"] == "vision.selection_explanation/v1"
            assert explanation["metric"] == metric
            assert explanation["maximize"] is maximize
            assert explanation["direction_source"] == source
            assert explanation["configured_maximize"] is configured
            assert explanation["validation_configured"] is True
            assert explanation["early_stopping_enabled"] is True
            assert (explanation["warning"] is not None) is warning
            if warning:
                assert explanation["warning"]["field"] == "selection_maximize"
                assert explanation["recommended_maximize"] is not maximize
            assert check() == normalized
            normalized_path = root / "normalized.json"
            normalized_path.write_text(json.dumps(normalized), encoding="utf-8")
            assert check(path=normalized_path) == normalized

        no_val = {key: value for key, value in base.items() if key != "validation"}
        no_val["selection_metric"] = "validation.loss"
        input_path.write_text(json.dumps(no_val), encoding="utf-8")
        assert check("--explain-selection", "--output", report_path) is None
        explanation = json.loads(report_path.read_text(encoding="utf-8"))
        assert explanation["validation_configured"] is False
        assert explanation["early_stopping_enabled"] is False
        assert explanation["warning"] is None
        print("Verified seven selection cases and plain check round trips")


if __name__ == "__main__":
    main()
