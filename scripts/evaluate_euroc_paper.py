#!/usr/bin/env python3

import argparse
import bisect
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp


G_WORLD = np.array([0.0, 0.0, -9.81])


@dataclass
class PoseTrajectory:
    times: np.ndarray
    positions: np.ndarray
    rotations: Rotation
    body_velocities: Optional[np.ndarray] = None
    nan_flag: bool = False


def configure_plots(use_latex=False, papersize=False):
    plt.rcParams.update(
        {
            "text.usetex": use_latex,
            "font.family": "serif",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.0,
            "legend.frameon": False,
            "figure.dpi": 140,
            "savefig.dpi": 220,
        }
    )
    if papersize:
        plt.rcParams.update({"figure.figsize": (6.0, 4.2)})


def resolve_path(path):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


def normalize_quaternions(quats):
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("A zero-norm quaternion was found.")
    return quats / norms


def strictly_increasing_rows(times, *arrays):
    order = np.argsort(times)
    times = times[order]
    arrays = [array[order] for array in arrays]
    keep = np.concatenate(([True], np.diff(times) > 0.0))
    return (times[keep], *[array[keep] for array in arrays])


def sort_unique_trajectory(times, positions, rotations, body_velocities=None):
    order = np.argsort(times)
    times = times[order]
    positions = positions[order]
    quat_xyzw = rotations.as_quat()[order]
    if body_velocities is not None:
        body_velocities = body_velocities[order]

    keep = np.concatenate(([True], np.diff(times) > 0.0))
    times = times[keep]
    positions = positions[keep]
    rotations = Rotation.from_quat(quat_xyzw[keep])
    if body_velocities is not None:
        body_velocities = body_velocities[keep]
    return times, positions, rotations, body_velocities


def read_eqvio_imu(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    data = np.atleast_2d(data)
    nan_flag = not np.isfinite(data).all()
    valid = (data[:, 0] >= 0.0) & np.isfinite(data[:, :11]).all(axis=1)
    data = data[valid]
    if data.shape[0] < 3:
        raise RuntimeError(f"Not enough valid EqVIO states in {path}")

    times, positions, quats_wxyz, velocities = strictly_increasing_rows(
        data[:, 0], data[:, 1:4], data[:, 4:8], data[:, 8:11]
    )
    quats_wxyz = normalize_quaternions(quats_wxyz)
    rotations = Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])
    return PoseTrajectory(times, positions, rotations, velocities, nan_flag)


def read_euroc_groundtruth(dataset_dir, velocity_source="pose-derivative"):
    path = dataset_dir / "mav0/state_groundtruth_estimate0/data.csv"
    if not path.is_file():
        raise FileNotFoundError(f"EuRoC ground truth not found: {path}")

    data = np.loadtxt(path, delimiter=",", skiprows=1)
    data = np.atleast_2d(data)
    nan_flag = not np.isfinite(data[:, :8]).all()
    valid = np.isfinite(data[:, :8]).all(axis=1)
    data = data[valid]
    if data.shape[0] < 3:
        raise RuntimeError(f"Not enough valid EuRoC ground-truth states in {path}")

    times = data[:, 0] * 1.0e-9
    positions = data[:, 1:4]
    quats_wxyz = normalize_quaternions(data[:, 4:8])
    rotations = Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])

    if velocity_source == "csv":
        if data.shape[1] < 11:
            raise RuntimeError("The EuRoC ground-truth CSV has no velocity columns.")
        world_velocities = data[:, 8:11]
        body_velocities = rotations.inv().apply(world_velocities)
    else:
        body_velocities = None

    times, positions, rotations, body_velocities = sort_unique_trajectory(
        times, positions, rotations, body_velocities
    )
    return PoseTrajectory(times, positions, rotations, body_velocities, nan_flag)


def interpolate_vectors(source_t, source_v, target_t):
    return np.column_stack(
        [np.interp(target_t, source_t, source_v[:, i]) for i in range(source_v.shape[1])]
    )


def interpolate_trajectory(traj, target_t):
    eps = 1.0e-9
    if target_t[0] < traj.times[0] - eps or target_t[-1] > traj.times[-1] + eps:
        raise RuntimeError("Interpolation target is outside the source trajectory time range.")

    positions = interpolate_vectors(traj.times, traj.positions, target_t)
    rotations = Slerp(traj.times, traj.rotations)(target_t)
    velocities = None
    if traj.body_velocities is not None:
        velocities = interpolate_vectors(traj.times, traj.body_velocities, target_t)
    return PoseTrajectory(target_t, positions, rotations, velocities, traj.nan_flag)


def umeyama_alignment(src, dst, with_scale=True):
    src = np.asarray(src)
    dst = np.asarray(dst)
    if src.shape != dst.shape or src.shape[0] < src.shape[1]:
        raise RuntimeError("Invalid point clouds for Sim(3) alignment.")

    n, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / n
    u, singular_values, vt = np.linalg.svd(cov)
    s_mat = np.eye(dim)
    if np.linalg.det(u @ vt) < 0.0:
        s_mat[-1, -1] = -1.0
    rot = u @ s_mat @ vt
    if with_scale:
        src_var = np.sum(src_c**2) / n
        scale = np.trace(np.diag(singular_values) @ s_mat) / src_var
    else:
        scale = 1.0
    trans = dst_mean - scale * rot @ src_mean
    return scale, rot, trans


def apply_sim3(traj, scale, rot, trans):
    positions = (scale * (rot @ traj.positions.T)).T + trans
    rotations = Rotation.from_matrix(rot) * traj.rotations
    return PoseTrajectory(traj.times, positions, rotations, traj.body_velocities, traj.nan_flag)


def pose_derivative_body_velocities(times, positions, rotations):
    body_velocities = []
    for time in times:
        idx = bisect.bisect_left(times, time)
        i0 = max(0, min(idx - 1, times.size - 2))
        i1 = i0 + 1
        dt = times[i1] - times[i0]
        if dt <= 0.0:
            body_velocities.append(np.zeros(3))
            continue
        linear_world = (positions[i1] - positions[i0]) / dt
        rotation_idx = min(idx, times.size - 1)
        body_velocities.append(rotations[rotation_idx].inv().apply(linear_world))
    return np.asarray(body_velocities)


def compute_stats(values):
    values = np.asarray(values)
    return {
        "rmse": float(np.sqrt(np.mean(values**2))),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "med": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def trajectory_length(positions):
    return float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))


def wrapped_euler_deg(rotations):
    euler = rotations.as_euler("xyz", degrees=False)
    return np.rad2deg(np.unwrap(euler, axis=0))


def stack_plot(axs, times, values, ylabel_fmt, style, label=None):
    names = ["x", "y", "z", "norm"]
    for i, ax in enumerate(axs):
        ax.plot(times, values[:, i], style, label=label)
        ax.set_ylabel(ylabel_fmt.format(names[i]))
        ax.set_xlim(times[0], times[-1])
        if i < len(axs) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")


def save_figure(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)


def read_pose_csv(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    data = np.atleast_2d(data)
    valid = (data[:, 0] >= 0.0) & np.isfinite(data[:, :8]).all(axis=1)
    data = data[valid]
    times, positions, quats_wxyz = strictly_increasing_rows(data[:, 0], data[:, 1:4], data[:, 4:8])
    quats_wxyz = normalize_quaternions(quats_wxyz)
    rotations = Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])
    return PoseTrajectory(times, positions, rotations)


def read_bias_csv(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    data = np.atleast_2d(data)
    valid = (data[:, 0] >= 0.0) & np.isfinite(data[:, :7]).all(axis=1)
    data = data[valid]
    return data[:, 0], data[:, 1:4], data[:, 4:7]


def read_features(path):
    times = []
    feature_sets = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row:
                continue
            stamp = float(row[0])
            if stamp < 0.0:
                continue
            payload = row[1:]
            ids = {int(payload[3 * i]) for i in range(len(payload) // 3)}
            times.append(stamp)
            feature_sets.append(ids)

    counts = np.asarray([len(ids) for ids in feature_sets], dtype=float)
    first_seen = {}
    mean_age = []
    for i, ids in enumerate(feature_sets):
        ages = []
        for feature_id in ids:
            first_seen.setdefault(feature_id, i)
            ages.append(i - first_seen[feature_id] + 1)
        mean_age.append(float(np.mean(ages)) if ages else 0.0)
    return np.asarray(times), counts, np.asarray(mean_age)


def make_plots(out_dir, data, papersize=False):
    t0 = data["comp_t"][0]
    comp_t = data["comp_t"] - t0

    fig, axs = plt.subplots(3, 2, figsize=(6.0, 4.25) if papersize else (11.69, 8.27))
    est_euler = wrapped_euler_deg(data["est_aligned"].rotations)
    gt_euler = wrapped_euler_deg(data["gt_common"].rotations)
    for i, label in enumerate(["roll", "pitch", "yaw"]):
        axs[i, 0].plot(comp_t, gt_euler[:, i], "b-", label="True")
        axs[i, 0].plot(comp_t, est_euler[:, i], "r--", label="Est.")
        axs[i, 0].set_ylabel(f"Euler {label} (deg)")
        axs[i, 1].plot(comp_t, data["gt_common"].positions[:, i], "b-", label="True")
        axs[i, 1].plot(comp_t, data["est_aligned"].positions[:, i], "r--", label="Est.")
        axs[i, 1].set_ylabel(f"Position {['x', 'y', 'z'][i]} (m)")
        if i < 2:
            axs[i, 0].set_xticklabels([])
            axs[i, 1].set_xticklabels([])
        else:
            axs[i, 0].set_xlabel("Time (s)")
            axs[i, 1].set_xlabel("Time (s)")
    axs[0, 0].set_title("Robot (IMU) Attitude")
    axs[0, 1].set_title("Robot (IMU) Position")
    axs[-1, 0].legend(loc="lower left", labelspacing=0.2)
    axs[-1, 1].legend(loc="lower left", labelspacing=0.2)
    fig.suptitle("Robot (IMU) Trajectory")
    save_figure(fig, out_dir, "trajectory")

    fig, ax = plt.subplots(figsize=(6.0, 4.25) if papersize else (11.69, 8.27))
    ax.plot(data["est_aligned"].positions[:, 0], data["est_aligned"].positions[:, 1], "r--", label="Est.")
    ax.plot(data["gt_common"].positions[:, 0], data["gt_common"].positions[:, 1], "b-", label="True")
    ax.set_xlabel("Position x (m)")
    ax.set_ylabel("Position y (m)")
    ax.axis("equal")
    ax.legend(loc="lower left", labelspacing=0.2)
    fig.suptitle("Robot (IMU) Trajectory 2D")
    save_figure(fig, out_dir, "trajectory_xy")

    fig, axs = plt.subplots(4, 2, figsize=(6.0, 4.25) if papersize else (11.69, 8.27))
    stack_plot(axs[:, 0], comp_t, data["att_error_stack"], "{} (deg)", "m-", "Error")
    stack_plot(axs[:, 1], comp_t, data["pos_error_stack"], "{} (m)", "m-", "Error")
    axs[0, 0].set_title("Robot Attitude Error")
    axs[0, 1].set_title("Robot Position Error")
    axs[3, 0].set_ylim([0.0, None])
    axs[3, 1].set_ylim([0.0, None])
    save_figure(fig, out_dir, "trajectory_error")

    fig, axs = plt.subplots(3, 2, figsize=(6.0, 4.25) if papersize else (11.69, 8.27))
    stack_plot(axs[:, 0], comp_t, data["gt_gravity_body"], "gravity {} (m/s/s)", "b-", "True")
    stack_plot(axs[:, 0], comp_t, data["est_gravity_body"], "gravity {} (m/s/s)", "r--", "Est.")
    stack_plot(axs[:, 1], comp_t, data["gt_velocity_body"], "velocity {} (m/s)", "b-", "True")
    stack_plot(axs[:, 1], comp_t, data["est_velocity_body"], "velocity {} (m/s)", "r--", "Est.")
    axs[0, 0].set_title("Gravity Direction")
    axs[0, 1].set_title("Body-Fixed Velocity")
    axs[-1, 0].legend(loc="lower left", labelspacing=0.2)
    axs[-1, 1].legend(loc="lower left", labelspacing=0.2)
    save_figure(fig, out_dir, "gravity_and_velocity")


def make_optional_plots(out_dir, output_dir, papersize=False):
    bias_path = output_dir / "bias.csv"
    if bias_path.is_file():
        times, bias_gyr, bias_acc = read_bias_csv(bias_path)
        times = times - times[0]
        fig, axs = plt.subplots(3, 2, figsize=(6.0, 4.25) if papersize else (11.69, 8.27))
        for i, label in enumerate(["x", "y", "z"]):
            axs[i, 0].plot(times, bias_gyr[:, i], "r--")
            axs[i, 0].set_ylabel(f"Gyr b. {label} (rad/s)")
            axs[i, 1].plot(times, bias_acc[:, i], "r--")
            axs[i, 1].set_ylabel(f"Acc b. {label} (m/s/s)")
            if i < 2:
                axs[i, 0].set_xticklabels([])
                axs[i, 1].set_xticklabels([])
            else:
                axs[i, 0].set_xlabel("Time (s)")
                axs[i, 1].set_xlabel("Time (s)")
        axs[0, 0].set_title("IMU Gyr. Bias")
        axs[0, 1].set_title("IMU Acc. Bias")
        fig.suptitle("Estimated IMU Biases")
        save_figure(fig, out_dir, "biases")

    camera_path = output_dir / "camera.csv"
    if camera_path.is_file():
        cam = read_pose_csv(camera_path)
        times = cam.times - cam.times[0]
        euler = wrapped_euler_deg(cam.rotations)
        fig, axs = plt.subplots(3, 2, figsize=(6.0, 4.25) if papersize else (11.69, 8.27))
        for i, label in enumerate(["x", "y", "z"]):
            axs[i, 0].plot(times, euler[:, i], "r--")
            axs[i, 0].set_ylabel(f"Euler {label} (deg)")
            axs[i, 1].plot(times, cam.positions[:, i], "r--")
            axs[i, 1].set_ylabel(f"Position {label} (m)")
            if i < 2:
                axs[i, 0].set_xticklabels([])
                axs[i, 1].set_xticklabels([])
            else:
                axs[i, 0].set_xlabel("Time (s)")
                axs[i, 1].set_xlabel("Time (s)")
        axs[0, 0].set_title("IMU-Camera Offset Rotation")
        axs[0, 1].set_title("IMU-Camera Offset Position")
        fig.suptitle("Estimated IMU-Camera Offset Trajectory")
        save_figure(fig, out_dir, "camera_offset")

    features_path = output_dir / "features.csv"
    if features_path.is_file():
        times, counts, mean_age = read_features(features_path)
        times = times - times[0]
        fig, axs = plt.subplots(2, 1, figsize=(6.0, 4.25) if papersize else (11.69, 8.27))
        axs[0].plot(times, counts, "g-")
        axs[0].set_title("Features (#)")
        axs[0].set_ylabel("Features (#)")
        axs[0].set_xlim(times[0], times[-1])
        axs[0].set_ylim(0.0, None)
        axs[0].set_xticklabels([])
        axs[1].plot(times, mean_age, "g-")
        axs[1].set_title("Mean Feature Lifetime")
        axs[1].set_ylabel("Lifetime (frames)")
        axs[1].set_xlabel("Time (s)")
        axs[1].set_xlim(times[0], times[-1])
        axs[1].set_ylim(0.0, None)
        save_figure(fig, out_dir, "features")


def count_euroc_frames(dataset_dir):
    data_csv = dataset_dir / "mav0/cam0/data.csv"
    if data_csv.is_file():
        with open(data_csv, newline="") as f:
            return max(0, sum(1 for _ in f) - 1)
    image_dir = dataset_dir / "mav0/cam0/data"
    if image_dir.is_dir():
        return len([p for p in image_dir.iterdir() if p.is_file()])
    return 0


def write_summary(out_dir, results, metadata):
    with open(out_dir / "results.yaml", "w") as f:
        yaml.safe_dump(results, f, sort_keys=False)

    with open(out_dir / "summary.json", "w") as f:
        json.dump({"metadata": metadata, "results": results}, f, indent=2)
        f.write("\n")

    pos = results["position (m)"]
    att = results["attitude (d)"]
    vel = results["velocity (m/s)"]
    lines = [
        "# EqVIO EuRoC Paper-Style Evaluation",
        "",
        f"- Output: `{metadata['output_dir']}`",
        f"- Dataset: `{metadata['dataset_dir']}`",
        f"- Ground truth: `{metadata['groundtruth_file']}`",
        f"- Estimated states: {metadata['estimated_states']}",
        f"- Evaluation samples: {metadata['evaluation_samples']}",
        f"- Evaluation overlap: {metadata['overlap_duration_s']:.3f} s",
        f"- Ground-truth path length: {results['Trajectory length']:.3f} m",
        f"- Sim(3) alignment scale: {results['scale']:.6f}",
        "",
        "## Main Metrics",
        "",
        "| Metric | RMSE | Mean | Median | Max |",
        "|---|---:|---:|---:|---:|",
        f"| Position error (m) | {pos['rmse']:.4f} | {pos['mean']:.4f} | {pos['med']:.4f} | {pos['max']:.4f} |",
        f"| Attitude error (deg) | {att['rmse']:.4f} | {att['mean']:.4f} | {att['med']:.4f} | {att['max']:.4f} |",
        f"| Body velocity error (m/s) | {vel['rmse']:.4f} | {vel['mean']:.4f} | {vel['med']:.4f} | {vel['max']:.4f} |",
        "",
    ]
    with open(out_dir / "summary.md", "w") as f:
        f.write("\n".join(lines))


def evaluate(output_dir, dataset_dir, analysis_dir, velocity_source, make_figures=True, papersize=False):
    output_dir = resolve_path(output_dir)
    dataset_dir = resolve_path(dataset_dir)
    analysis_dir = resolve_path(analysis_dir) if analysis_dir else output_dir / "analysis_paper_euroc"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    est_full = read_eqvio_imu(output_dir / "IMUState.csv")
    gt_full = read_euroc_groundtruth(dataset_dir, velocity_source)

    common_start = max(est_full.times[0], gt_full.times[0])
    common_end = min(est_full.times[-1], gt_full.times[-1])
    est_overlap = est_full.times[(est_full.times >= common_start) & (est_full.times <= common_end)]
    gt_overlap = gt_full.times[(gt_full.times >= common_start) & (gt_full.times <= common_end)]
    comp_t = gt_overlap if gt_overlap.size < est_overlap.size else est_overlap
    if comp_t.size < 3:
        raise RuntimeError("Estimated trajectory and EuRoC ground truth do not overlap enough.")

    est_common = interpolate_trajectory(est_full, comp_t)
    gt_common = interpolate_trajectory(gt_full, comp_t)
    if velocity_source == "pose-derivative":
        gt_common.body_velocities = pose_derivative_body_velocities(
            gt_common.times, gt_common.positions, gt_common.rotations
        )
    scale, align_rot, align_trans = umeyama_alignment(est_common.positions, gt_common.positions, with_scale=True)
    est_aligned = apply_sim3(est_common, scale, align_rot, align_trans)

    rot_error = gt_common.rotations * est_aligned.rotations.inv()
    att_error_vec = np.rad2deg(rot_error.as_rotvec())
    att_error_norm = np.linalg.norm(att_error_vec, axis=1)
    pos_error_vec = gt_common.positions - est_aligned.positions
    pos_error_norm = np.linalg.norm(pos_error_vec, axis=1)
    vel_error_vec = gt_common.body_velocities - est_common.body_velocities
    vel_error_norm = np.linalg.norm(vel_error_vec, axis=1)

    est_gravity_body = est_aligned.rotations.inv().apply(np.tile(G_WORLD, (comp_t.size, 1)))
    gt_gravity_body = gt_common.rotations.inv().apply(np.tile(G_WORLD, (comp_t.size, 1)))

    early_finish = est_full.times[-1] <= 0.9 * (gt_full.times[-1] - gt_full.times[0]) + gt_full.times[0]
    results = {
        "NORESULT": False,
        "position (m)": compute_stats(pos_error_norm),
        "attitude (d)": compute_stats(att_error_norm),
        "velocity (m/s)": compute_stats(vel_error_norm),
        "scale": float(scale),
        "NaN flag": bool(est_full.nan_flag or gt_full.nan_flag),
        "Early Finish flag": bool(early_finish),
        "Trajectory length": trajectory_length(gt_common.positions),
    }

    metadata = {
        "output_dir": str(output_dir),
        "dataset_dir": str(dataset_dir),
        "groundtruth_file": str(dataset_dir / "mav0/state_groundtruth_estimate0/data.csv"),
        "analysis_dir": str(analysis_dir),
        "velocity_source": velocity_source,
        "estimated_states": int(est_full.times.size),
        "euroc_frames": int(count_euroc_frames(dataset_dir)),
        "evaluation_samples": int(comp_t.size),
        "estimated_time_start": float(est_full.times[0]),
        "estimated_time_end": float(est_full.times[-1]),
        "groundtruth_time_start": float(gt_full.times[0]),
        "groundtruth_time_end": float(gt_full.times[-1]),
        "overlap_time_start": float(comp_t[0]),
        "overlap_time_end": float(comp_t[-1]),
        "overlap_duration_s": float(comp_t[-1] - comp_t[0]),
    }

    if make_figures:
        plot_data = {
            "comp_t": comp_t,
            "est_aligned": est_aligned,
            "gt_common": gt_common,
            "att_error_stack": np.column_stack([att_error_vec, att_error_norm]),
            "pos_error_stack": np.column_stack([pos_error_vec, pos_error_norm]),
            "est_gravity_body": est_gravity_body,
            "gt_gravity_body": gt_gravity_body,
            "est_velocity_body": est_common.body_velocities,
            "gt_velocity_body": gt_common.body_velocities,
        }
        make_plots(analysis_dir, plot_data, papersize=papersize)
        make_optional_plots(analysis_dir, output_dir, papersize=papersize)

    write_summary(analysis_dir, results, metadata)
    return analysis_dir, results, metadata


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Paper-style EqVIO evaluation for EuRoC ASL datasets only."
    )
    parser.add_argument("output_dir", help="EqVIO output directory containing IMUState.csv.")
    parser.add_argument(
        "--dataset",
        default=str(repo_root / "data/euroc/V203"),
        help="EuRoC ASL sequence directory containing mav0/state_groundtruth_estimate0/data.csv.",
    )
    parser.add_argument(
        "--analysis-dir",
        default=None,
        help="Directory for results. Default: <output_dir>/analysis_paper_euroc.",
    )
    parser.add_argument(
        "--truth-velocity-source",
        choices=["pose-derivative", "csv"],
        default="pose-derivative",
        help="Use pose-derived body velocity to match the original paper script, or EuRoC CSV velocity columns.",
    )
    parser.add_argument("--noplot", action="store_true", help="Only write summary files.")
    parser.add_argument("--papersize", action="store_true", help="Use smaller single-column paper figures.")
    parser.add_argument("--latex", action="store_true", help="Use LaTeX text rendering for plots.")
    args = parser.parse_args()

    configure_plots(use_latex=args.latex, papersize=args.papersize)
    analysis_dir, results, _ = evaluate(
        args.output_dir,
        args.dataset,
        args.analysis_dir,
        args.truth_velocity_source,
        make_figures=not args.noplot,
        papersize=args.papersize,
    )

    print(f"Saved EuRoC paper-style analysis to {analysis_dir}")
    print(f"Position RMSE: {results['position (m)']['rmse']:.4f} m")
    print(f"Attitude RMSE: {results['attitude (d)']['rmse']:.4f} deg")
    print(f"Velocity RMSE: {results['velocity (m/s)']['rmse']:.4f} m/s")
    print(f"Scale: {results['scale']:.6f}")


if __name__ == "__main__":
    main()
