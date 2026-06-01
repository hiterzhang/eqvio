#!/usr/bin/env python3

import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]

EUROC_SEQUENCES = {
    "MH_01_easy": {"start": 40.0},
    "MH_02_easy": {"start": 35.0},
    "MH_03_medium": {"start": 10.0},
    "MH_04_difficult": {"start": 17.0},
    "MH_05_difficult": {"start": 18.0},
    "V1_01_easy": {},
    "V1_02_medium": {},
    "V1_03_difficult": {},
    "V2_01_easy": {},
    "V2_02_medium": {},
    "V2_03_difficult": {},
}

EUROC_SEQUENCE_ALIASES = {
    "MH01": "MH_01_easy",
    "MH02": "MH_02_easy",
    "MH03": "MH_03_medium",
    "MH04": "MH_04_difficult",
    "MH05": "MH_05_difficult",
    "V101": "V1_01_easy",
    "V102": "V1_02_medium",
    "V103": "V1_03_difficult",
    "V201": "V2_01_easy",
    "V202": "V2_02_medium",
    "V203": "V2_03_difficult",
}

COMPARISON_METRICS = {
    "position (m)/rmse": ["position (m)", "rmse"],
    "attitude (d)/rmse": ["attitude (d)", "rmse"],
    "velocity (m/s)/rmse": ["velocity (m/s)", "rmse"],
    "scale": ["scale"],
}


def canonical_sequence_name(name: str) -> str:
    return EUROC_SEQUENCE_ALIASES.get(name, name)


def sequence_dir_names(name: str) -> list:
    aliases = [alias for alias, canonical in EUROC_SEQUENCE_ALIASES.items() if canonical == name]
    return [name] + aliases


def is_euroc_sequence_dir(path: Path) -> bool:
    return (
        (path / "mav0/cam0/data").is_dir()
        and (path / "mav0/imu0/data.csv").is_file()
        and (path / "mav0/state_groundtruth_estimate0/data.csv").is_file()
    )


def sequence_path(root: Path, name: str) -> Path:
    dir_names = sequence_dir_names(name)
    if is_euroc_sequence_dir(root) and root.name in dir_names:
        return root
    for dir_name in dir_names:
        candidate = root / dir_name
        if is_euroc_sequence_dir(candidate):
            return candidate
    return root / name


def normalise_dataset_path(path: Path) -> str:
    return str(path.resolve()) + os.sep


def resolve_user_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def nested_get(data: dict, keys: list):
    value = data
    for key in keys:
        value = value[key]
    return value


def build_dataset_yaml(root: Path, sequence_names: list) -> dict:
    datasets = {}
    missing = []
    for requested_name in sequence_names:
        name = canonical_sequence_name(requested_name)
        path = sequence_path(root, name)
        if not is_euroc_sequence_dir(path):
            missing.append((requested_name, path))
            continue

        entry = {
            "fname": normalise_dataset_path(path),
            "mode": "asl",
        }
        entry.update(EUROC_SEQUENCES.get(name, {}))
        datasets[name] = entry

    if missing:
        message = "\n".join("  {} -> {}".format(name, path) for name, path in missing)
        raise FileNotFoundError("Missing or invalid EuRoC ASL sequence directories:\n" + message)

    return datasets


def check_python_dependencies():
    missing = []
    for module in ["numpy", "matplotlib", "yaml", "pylie"]:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)

    if missing:
        raise RuntimeError(
            "Missing Python analysis dependencies: {}. Install them with: "
            "python3 -m pip install --user numpy matplotlib PyYAML pylie".format(", ".join(missing))
        )


def run_command(command: list):
    print("+ " + " ".join(str(part) for part in command))
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def results_yaml_for_sequence(dataset_path: str) -> Path:
    return Path(dataset_path) / "results/results.yaml"


def compare_results(datasets: dict, reference_path: Path, output_path: Path):
    if not reference_path.is_file():
        print("Reference results not found at {}; skipping comparison.".format(reference_path))
        return

    with reference_path.open("r") as f:
        reference = yaml.safe_load(f)

    comparison = {}
    for name, info in datasets.items():
        result_path = results_yaml_for_sequence(info["fname"])
        if not result_path.is_file():
            print("No result file for {}; expected {}".format(name, result_path))
            continue

        with result_path.open("r") as f:
            result = yaml.safe_load(f)

        comparison[name] = {}
        for metric_name, result_keys in COMPARISON_METRICS.items():
            current_value = float(nested_get(result, result_keys))
            reference_value = float(reference[metric_name][name])
            comparison[name][metric_name] = {
                "current": current_value,
                "reference": reference_value,
                "delta": current_value - reference_value,
            }

        pos = comparison[name]["position (m)/rmse"]
        att = comparison[name]["attitude (d)/rmse"]
        print(
            "{:<16} position {:.3f} m (ref {:.3f}, {:+.3f}); "
            "attitude {:.2f} deg (ref {:.2f}, {:+.2f})".format(
                name,
                pos["current"],
                pos["reference"],
                pos["delta"],
                att["current"],
                att["reference"],
                att["delta"],
            )
        )

    if comparison:
        with output_path.open("w") as f:
            yaml.safe_dump(comparison, f, sort_keys=False)
        print("Comparison saved to {}".format(output_path))


def parse_args():
    parser = argparse.ArgumentParser(description="Run the EqVIO EuRoC reproduction workflow.")
    parser.add_argument(
        "euroc_root",
        type=Path,
        help="Directory containing EuRoC ASL sequence folders, or one EuRoC sequence directory.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/EQVIO_config_EuRoC_stationary.yaml",
        help="EqVIO configuration file.",
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        default=REPO_ROOT / "scripts/euroc_sequences_local.yaml",
        help="Where to write the generated local EuRoC sequence YAML.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=None,
        help="Subset of EuRoC sequences to run. Defaults to all known sequences, or the single sequence root.",
    )
    parser.add_argument("--generate-only", action="store_true", help="Only write the local YAML and exit.")
    parser.add_argument("--compare-only", action="store_true", help="Compare existing results without running EqVIO.")
    parser.add_argument("--skip-summary", action="store_true", help="Do not run scripts/summarise_results.py.")
    parser.add_argument("--verbose", action="store_true", help="Forward verbose output to run_and_analyse_dataset.py.")
    parser.add_argument("--simvis", action="store_true", help="Forward --simvis to run_and_analyse_dataset.py.")
    parser.add_argument("--display", action="store_true", help="Forward --display to run_and_analyse_dataset.py.")
    parser.add_argument(
        "--reference",
        type=Path,
        default=REPO_ROOT / "configs/EQVIO_results_EuRoC_stationary.yaml",
        help="Reference EuRoC results to compare against.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = resolve_user_path(args.euroc_root)
    config_path = resolve_user_path(args.config)
    yaml_path = resolve_user_path(args.yaml)
    reference_path = resolve_user_path(args.reference)

    if is_euroc_sequence_dir(root):
        sequence_names = args.sequences or [canonical_sequence_name(root.name)]
    else:
        sequence_names = [canonical_sequence_name(name) for name in (args.sequences or list(EUROC_SEQUENCES.keys()))]

    unknown = [name for name in sequence_names if name not in EUROC_SEQUENCES]
    if unknown:
        raise ValueError("Unknown EuRoC sequence names: {}".format(", ".join(unknown)))

    datasets = build_dataset_yaml(root, sequence_names)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with yaml_path.open("w") as f:
        yaml.safe_dump(datasets, f, sort_keys=False)
    print("Wrote local EuRoC list to {}".format(yaml_path))

    if args.generate_only:
        return

    check_python_dependencies()

    if not (REPO_ROOT / "build/eqvio_opt").is_file():
        raise FileNotFoundError("build/eqvio_opt not found. Build the project before running reproduction.")
    if not config_path.is_file():
        raise FileNotFoundError("Configuration file not found at {}".format(config_path))

    if not args.compare_only:
        command = [sys.executable, "scripts/euroc_eva/run_and_analyse_dataset.py"]
        if args.verbose:
            command.append("--verbose")
        if args.simvis:
            command.append("--simvis")
        if args.display:
            command.append("--display")
        command.extend([str(config_path), str(yaml_path)])
        run_command(command)

        if not args.skip_summary:
            run_command([sys.executable, "scripts/euroc_eva/summarise_results.py", str(yaml_path)])

    comparison_path = yaml_path.with_name(yaml_path.stem + "_comparison.yaml")
    compare_results(datasets, reference_path, comparison_path)


if __name__ == "__main__":
    main()
