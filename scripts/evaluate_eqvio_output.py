#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


G_WORLD = np.array([0.0, 0.0, -9.81])


def configure_plots():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.2,
            "legend.frameon": False,
            "figure.dpi": 140,
            "savefig.dpi": 220,
        }
    )


def normalize_quaternions(q):
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def read_est_imu(fname):
    data = np.loadtxt(fname, delimiter=",", skiprows=1)
    times = data[:, 0]
    positions = data[:, 1:4]
    quats_wxyz = normalize_quaternions(data[:, 4:8])
    rotations = Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])
    body_vel = data[:, 8:11]
    return times, positions, rotations, body_vel


def read_groundtruth_uzh(fname):
    data = np.loadtxt(fname, comments="#")
    times = data[:, 0]
    positions = data[:, 1:4]
    quats_xyzw = normalize_quaternions(data[:, 4:8])
    rotations = Rotation.from_quat(quats_xyzw)
    world_vel = np.column_stack([np.gradient(positions[:, i], times) for i in range(3)])
    return times, positions, rotations, world_vel


def read_groundtruth_xw_csv(fname):
    data = np.loadtxt(fname, delimiter=",", skiprows=1)
    times = data[:, 0]
    positions = data[:, 1:4]
    quats_wxyz = normalize_quaternions(data[:, 4:8])
    rotations = Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])
    world_vel = np.column_stack([np.gradient(positions[:, i], times) for i in range(3)])
    return times, positions, rotations, world_vel


def read_groundtruth_euroc_asl(fname):
    data = np.loadtxt(fname, delimiter=",", skiprows=1)
    times = data[:, 0] * 1.0e-9
    positions = data[:, 1:4]
    quats_wxyz = normalize_quaternions(data[:, 4:8])
    rotations = Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])
    if data.shape[1] >= 11:
        world_vel = data[:, 8:11]
    else:
        world_vel = np.column_stack([np.gradient(positions[:, i], times) for i in range(3)])
    return times, positions, rotations, world_vel


def read_groundtruth(fname, fmt):
    if fmt == "uzh":
        return read_groundtruth_uzh(fname)
    if fmt == "xw":
        return read_groundtruth_xw_csv(fname)
    if fmt == "euroc-asl":
        return read_groundtruth_euroc_asl(fname)
    raise ValueError(f"Unsupported groundtruth format: {fmt}")


def read_state_csv(fname, cols):
    data = np.loadtxt(fname, delimiter=",", skiprows=1)
    return data[:, 0], data[:, cols]


def read_feature_stats(fname):
    times = []
    counts = []
    mean_age = []
    first_seen = {}
    with open(fname, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for frame_idx, row in enumerate(reader):
            if not row:
                continue
            stamp = float(row[0])
            ids = []
            payload = row[1:]
            for i in range(len(payload) // 3):
                ids.append(int(payload[3 * i]))
            for feature_id in ids:
                first_seen.setdefault(feature_id, frame_idx)
            ages = [frame_idx - first_seen[feature_id] + 1 for feature_id in ids]
            times.append(stamp)
            counts.append(len(ids))
            mean_age.append(float(np.mean(ages)) if ages else 0.0)
    return np.asarray(times), np.asarray(counts), np.asarray(mean_age)


def read_landmark_stats(fname):
    times = []
    counts = []
    median_range = []
    with open(fname, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row:
                continue
            stamp = float(row[0])
            payload = row[1:]
            n = len(payload) // 4
            ranges = []
            for i in range(n):
                xyz = np.asarray(payload[4 * i + 1 : 4 * i + 4], dtype=float)
                ranges.append(float(np.linalg.norm(xyz)))
            times.append(stamp)
            counts.append(n)
            median_range.append(float(np.median(ranges)) if ranges else 0.0)
    return np.asarray(times), np.asarray(counts), np.asarray(median_range)


def interp_vectors(source_t, source_v, target_t):
    return np.column_stack([np.interp(target_t, source_t, source_v[:, i]) for i in range(source_v.shape[1])])


def interpolate_truth(gt_t, gt_p, gt_r, gt_v, sample_t):
    positions = interp_vectors(gt_t, gt_p, sample_t)
    velocities = interp_vectors(gt_t, gt_v, sample_t)
    rotations = Slerp(gt_t, gt_r)(sample_t)
    return positions, rotations, velocities


def umeyama_alignment(src, dst, with_scale=True):
    src = np.asarray(src)
    dst = np.asarray(dst)
    n, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / n
    u, singular_values, vt = np.linalg.svd(cov)
    s_mat = np.eye(dim)
    if np.linalg.det(u @ vt) < 0:
        s_mat[-1, -1] = -1.0
    rot = u @ s_mat @ vt
    if with_scale:
        src_var = np.sum(src_c**2) / n
        scale = np.trace(np.diag(singular_values) @ s_mat) / src_var
    else:
        scale = 1.0
    trans = dst_mean - scale * rot @ src_mean
    return scale, rot, trans


def apply_sim3(positions, rotations, scale, rot, trans):
    aligned_positions = (scale * (rot @ positions.T)).T + trans
    aligned_rotations = Rotation.from_matrix(rot) * rotations
    return aligned_positions, aligned_rotations


def stats(values):
    values = np.asarray(values)
    return {
        "rmse": float(np.sqrt(np.mean(values**2))),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def wrap_euler(rotations):
    euler = rotations.as_euler("xyz", degrees=False)
    return np.rad2deg(np.unwrap(euler, axis=0))


def stack_plot(axs, t, values, ylabel, color, label=None, linestyle="-"):
    names = ["x", "y", "z", "norm"]
    for i, ax in enumerate(axs):
        ax.plot(t, values[:, i], color=color, linestyle=linestyle, label=label)
        ax.set_ylabel(ylabel.format(names[i]))
        if i < len(axs) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")
        ax.set_xlim(t[0], t[-1])


def save_figure(fig, out_dir, stem):
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)


def make_plots(out_dir, data):
    est_t0 = data["est_t0"]
    common_t = data["common_t"]
    t_common = common_t - est_t0
    t_est = data["est_t"] - est_t0
    t_gt = data["gt_t"] - est_t0

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.plot(data["est_full_aligned_p"][:, 0], data["est_full_aligned_p"][:, 1], color="0.72", label="Est. full")
    ax.plot(data["est_common_aligned_p"][:, 0], data["est_common_aligned_p"][:, 1], "r--", label="Est. overlap")
    ax.plot(data["gt_p"][:, 0], data["gt_p"][:, 1], "b-", label="Ground truth")
    ax.set_xlabel("Position x (m)")
    ax.set_ylabel("Position y (m)")
    ax.set_title("Aligned IMU Trajectory (XY)")
    ax.axis("equal")
    ax.legend(loc="best")
    save_figure(fig, out_dir, "trajectory_xy")

    fig = plt.figure(figsize=(6.4, 5.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(
        data["est_common_aligned_p"][:, 0],
        data["est_common_aligned_p"][:, 1],
        data["est_common_aligned_p"][:, 2],
        "r--",
        label="Est. overlap",
    )
    ax.plot(data["gt_p"][:, 0], data["gt_p"][:, 1], data["gt_p"][:, 2], "b-", label="Ground truth")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("Aligned IMU Trajectory (3D)")
    ax.legend(loc="best")
    save_figure(fig, out_dir, "trajectory_3d")

    fig, axs = plt.subplots(3, 2, figsize=(8.2, 6.0), sharex="col")
    est_euler = wrap_euler(data["est_full_aligned_r"])
    gt_euler = wrap_euler(data["gt_full_r"])
    for i, lab in enumerate(["roll", "pitch", "yaw"]):
        axs[i, 0].plot(t_gt, gt_euler[:, i], "b-", label="Ground truth" if i == 0 else None)
        axs[i, 0].plot(t_est, est_euler[:, i], "r--", label="Est." if i == 0 else None)
        axs[i, 0].set_ylabel(f"{lab} (deg)")
        axs[i, 1].plot(t_gt, data["gt_full_p"][:, i], "b-")
        axs[i, 1].plot(t_est, data["est_full_aligned_p"][:, i], "r--")
        axs[i, 1].set_ylabel(f"pos {['x', 'y', 'z'][i]} (m)")
    axs[0, 0].set_title("IMU Attitude")
    axs[0, 1].set_title("IMU Position")
    axs[-1, 0].set_xlabel("Time (s)")
    axs[-1, 1].set_xlabel("Time (s)")
    axs[0, 0].legend(loc="best")
    save_figure(fig, out_dir, "trajectory_components")

    fig, axs = plt.subplots(4, 2, figsize=(8.2, 7.2), sharex="col")
    stack_plot(axs[:, 0], t_common, data["att_err_stack"], "{} err. (deg)", "m")
    stack_plot(axs[:, 1], t_common, data["pos_err_stack"], "{} err. (m)", "m")
    axs[0, 0].set_title("Attitude Error")
    axs[0, 1].set_title("Position Error")
    save_figure(fig, out_dir, "trajectory_error")

    fig, axs = plt.subplots(3, 2, figsize=(8.2, 6.0), sharex="col")
    for i, lab in enumerate(["x", "y", "z"]):
        axs[i, 0].plot(t_common, data["gt_gravity_body"][:, i], "b-", label="Ground truth" if i == 0 else None)
        axs[i, 0].plot(t_common, data["est_gravity_body"][:, i], "r--", label="Est." if i == 0 else None)
        axs[i, 0].set_ylabel(f"gravity {lab} (m/s/s)")
        axs[i, 1].plot(t_common, data["gt_body_vel"][:, i], "b-")
        axs[i, 1].plot(t_common, data["est_body_vel"][:, i], "r--")
        axs[i, 1].set_ylabel(f"velocity {lab} (m/s)")
    axs[0, 0].set_title("Gravity Direction")
    axs[0, 1].set_title("Body-Fixed Velocity")
    axs[-1, 0].set_xlabel("Time (s)")
    axs[-1, 1].set_xlabel("Time (s)")
    axs[0, 0].legend(loc="best")
    save_figure(fig, out_dir, "gravity_and_velocity")

    fig, axs = plt.subplots(3, 2, figsize=(8.2, 6.0), sharex=True)
    bias_t = data["bias_t"] - est_t0
    for i, lab in enumerate(["x", "y", "z"]):
        axs[i, 0].plot(bias_t, data["bias_gyr"][:, i], "r--")
        axs[i, 0].set_ylabel(f"gyr b. {lab} (rad/s)")
        axs[i, 1].plot(bias_t, data["bias_acc"][:, i], "r--")
        axs[i, 1].set_ylabel(f"acc b. {lab} (m/s/s)")
    axs[0, 0].set_title("Gyroscope Bias")
    axs[0, 1].set_title("Accelerometer Bias")
    axs[-1, 0].set_xlabel("Time (s)")
    axs[-1, 1].set_xlabel("Time (s)")
    save_figure(fig, out_dir, "biases")

    fig, axs = plt.subplots(2, 2, figsize=(8.2, 5.4), sharex="col")
    feat_t = data["feature_t"] - est_t0
    lm_t = data["landmark_t"] - est_t0
    axs[0, 0].plot(feat_t, data["feature_count"], "g-")
    axs[0, 0].set_ylabel("features (#)")
    axs[1, 0].plot(feat_t, data["feature_age"], "g-")
    axs[1, 0].set_ylabel("mean age (frames)")
    axs[1, 0].set_xlabel("Time (s)")
    axs[0, 1].plot(lm_t, data["landmark_count"], "c-")
    axs[0, 1].set_ylabel("landmarks (#)")
    axs[1, 1].plot(lm_t, data["landmark_range"], "c-")
    axs[1, 1].set_ylabel("median range (m)")
    axs[1, 1].set_xlabel("Time (s)")
    axs[0, 0].set_title("Tracked Features")
    axs[0, 1].set_title("Estimated Landmarks")
    save_figure(fig, out_dir, "features_and_landmarks")

    fig, axs = plt.subplots(3, 2, figsize=(8.2, 6.0), sharex=True)
    cam_t = data["camera_t"] - est_t0
    cam_euler = wrap_euler(data["camera_r"])
    for i, lab in enumerate(["x", "y", "z"]):
        axs[i, 0].plot(cam_t, cam_euler[:, i], "r--")
        axs[i, 0].set_ylabel(f"{['roll', 'pitch', 'yaw'][i]} (deg)")
        axs[i, 1].plot(cam_t, data["camera_p"][:, i], "r--")
        axs[i, 1].set_ylabel(f"offset {lab} (m)")
    axs[0, 0].set_title("Camera Offset Attitude")
    axs[0, 1].set_title("Camera Offset Position")
    axs[-1, 0].set_xlabel("Time (s)")
    axs[-1, 1].set_xlabel("Time (s)")
    save_figure(fig, out_dir, "camera_offset")


def write_summary(out_dir, summary):
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    lines = [
        "# EqVIO Evaluation Summary",
        "",
        f"- Output: `{summary['output_dir']}`",
        f"- Dataset: `{summary['dataset_dir']}`",
        f"- Estimated frames: {summary['estimated_frames']}",
        f"- Evaluation samples: {summary['evaluation_samples']}",
        f"- Evaluation overlap: {summary['overlap_duration_s']:.3f} s",
        f"- Ground-truth path length: {summary['trajectory_length_m']:.3f} m",
        f"- Sim(3) alignment scale: {summary['alignment_scale']:.6f}",
        "",
        "## Main Metrics",
        "",
        "| Metric | RMSE | Mean | Median | Max |",
        "|---|---:|---:|---:|---:|",
        "| Position error (m) | {rmse:.4f} | {mean:.4f} | {median:.4f} | {max:.4f} |".format(
            **summary["position_error_m"]
        ),
        "| Attitude error (deg) | {rmse:.4f} | {mean:.4f} | {median:.4f} | {max:.4f} |".format(
            **summary["attitude_error_deg"]
        ),
        "| Body velocity error (m/s) | {rmse:.4f} | {mean:.4f} | {median:.4f} | {max:.4f} |".format(
            **summary["body_velocity_error_mps"]
        ),
        "",
    ]
    with open(out_dir / "summary.md", "w") as f:
        f.write("\n".join(lines))
        f.write("\n")


def evaluate(output_dir, dataset_dir, groundtruth_file=None, groundtruth_format="uzh"):
    output_dir = Path(output_dir)
    dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    est_t, est_p, est_r, est_body_vel = read_est_imu(output_dir / "IMUState.csv")
    if groundtruth_file is None:
        groundtruth_file = dataset_dir / "groundtruth.txt"
        groundtruth_format = "uzh"
    else:
        groundtruth_file = Path(groundtruth_file)
    gt_t, gt_p_full, gt_r_full, gt_world_vel_full = read_groundtruth(groundtruth_file, groundtruth_format)

    common_start = max(est_t[0], gt_t[0])
    common_end = min(est_t[-1], gt_t[-1])
    common_mask = (est_t >= common_start) & (est_t <= common_end)
    common_t = est_t[common_mask]
    if common_t.size < 3:
        raise RuntimeError("Estimated trajectory and ground truth do not overlap enough for evaluation.")

    gt_common_p, gt_common_r, gt_common_world_vel = interpolate_truth(
        gt_t, gt_p_full, gt_r_full, gt_world_vel_full, common_t
    )
    scale, align_r, align_t = umeyama_alignment(est_p[common_mask], gt_common_p, with_scale=True)
    est_common_aligned_p, est_common_aligned_r = apply_sim3(
        est_p[common_mask], est_r[common_mask], scale, align_r, align_t
    )
    est_full_aligned_p, est_full_aligned_r = apply_sim3(est_p, est_r, scale, align_r, align_t)

    pos_err_vec = gt_common_p - est_common_aligned_p
    pos_err_norm = np.linalg.norm(pos_err_vec, axis=1)
    rot_err = gt_common_r * est_common_aligned_r.inv()
    att_err_vec = np.rad2deg(rot_err.as_rotvec())
    att_err_norm = np.linalg.norm(att_err_vec, axis=1)

    gt_body_vel = gt_common_r.inv().apply(gt_common_world_vel)
    est_body_vel_common = scale * est_body_vel[common_mask]
    vel_err_norm = np.linalg.norm(gt_body_vel - est_body_vel_common, axis=1)

    gt_gravity_body = gt_common_r.inv().apply(np.tile(G_WORLD, (common_t.size, 1)))
    est_gravity_body = est_common_aligned_r.inv().apply(np.tile(G_WORLD, (common_t.size, 1)))

    bias_t, bias_values = read_state_csv(output_dir / "bias.csv", slice(1, 7))
    camera_t, camera_values = read_state_csv(output_dir / "camera.csv", slice(1, 8))
    camera_p = camera_values[:, 0:3]
    camera_q = normalize_quaternions(camera_values[:, 3:7])
    camera_r = Rotation.from_quat(camera_q[:, [1, 2, 3, 0]])

    feature_t, feature_count, feature_age = read_feature_stats(output_dir / "features.csv")
    landmark_t, landmark_count, landmark_range = read_landmark_stats(output_dir / "points.csv")

    traj_len = float(np.sum(np.linalg.norm(np.diff(gt_common_p, axis=0), axis=1)))
    summary = {
        "output_dir": str(output_dir),
        "dataset_dir": str(dataset_dir) if dataset_dir is not None else "",
        "groundtruth_file": str(groundtruth_file),
        "groundtruth_format": groundtruth_format,
        "estimated_frames": int(est_t.size),
        "evaluation_samples": int(common_t.size),
        "estimated_time_start": float(est_t[0]),
        "estimated_time_end": float(est_t[-1]),
        "groundtruth_time_start": float(gt_t[0]),
        "groundtruth_time_end": float(gt_t[-1]),
        "overlap_time_start": float(common_t[0]),
        "overlap_time_end": float(common_t[-1]),
        "overlap_duration_s": float(common_t[-1] - common_t[0]),
        "trajectory_length_m": traj_len,
        "alignment_scale": float(scale),
        "position_error_m": stats(pos_err_norm),
        "attitude_error_deg": stats(att_err_norm),
        "body_velocity_error_mps": stats(vel_err_norm),
        "feature_count": stats(feature_count),
        "feature_age_frames": stats(feature_age),
        "landmark_count": stats(landmark_count),
    }

    plot_data = {
        "est_t0": est_t[0],
        "est_t": est_t,
        "gt_t": gt_t,
        "common_t": common_t,
        "est_full_aligned_p": est_full_aligned_p,
        "est_full_aligned_r": est_full_aligned_r,
        "est_common_aligned_p": est_common_aligned_p,
        "est_common_aligned_r": est_common_aligned_r,
        "gt_full_p": gt_p_full,
        "gt_full_r": gt_r_full,
        "gt_p": gt_common_p,
        "gt_r": gt_common_r,
        "pos_err_stack": np.column_stack([pos_err_vec, pos_err_norm]),
        "att_err_stack": np.column_stack([att_err_vec, att_err_norm]),
        "gt_body_vel": gt_body_vel,
        "est_body_vel": est_body_vel_common,
        "gt_gravity_body": gt_gravity_body,
        "est_gravity_body": est_gravity_body,
        "bias_t": bias_t,
        "bias_gyr": bias_values[:, 0:3],
        "bias_acc": bias_values[:, 3:6],
        "camera_t": camera_t,
        "camera_p": camera_p,
        "camera_r": camera_r,
        "feature_t": feature_t,
        "feature_count": feature_count,
        "feature_age": feature_age,
        "landmark_t": landmark_t,
        "landmark_count": landmark_count,
        "landmark_range": landmark_range,
    }
    make_plots(analysis_dir, plot_data)
    write_summary(analysis_dir, summary)
    return analysis_dir, summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate an EqVIO output directory against ground truth.")
    parser.add_argument("output_dir", help="Directory containing IMUState.csv, camera.csv, bias.csv, features.csv, points.csv.")
    parser.add_argument(
        "--dataset",
        default="data/uzh/indoor_forward_9_snapdragon_with_gt",
        help="Dataset directory containing groundtruth.txt. Used by the default UZH-FPV flow.",
    )
    parser.add_argument(
        "--groundtruth",
        default=None,
        help="Ground-truth file. Overrides --dataset/groundtruth.txt.",
    )
    parser.add_argument(
        "--groundtruth-format",
        choices=["uzh", "xw", "euroc-asl"],
        default="uzh",
        help="Ground-truth format: uzh=space CSV time tx ty tz qx qy qz qw; xw=CSV time px py pz qw qx qy qz; euroc-asl=EuRoC mav0/state_groundtruth_estimate0/data.csv.",
    )
    args = parser.parse_args()

    configure_plots()
    analysis_dir, summary = evaluate(args.output_dir, args.dataset, args.groundtruth, args.groundtruth_format)
    print(f"Saved analysis to {analysis_dir}")
    print(f"Position RMSE: {summary['position_error_m']['rmse']:.4f} m")
    print(f"Attitude RMSE: {summary['attitude_error_deg']['rmse']:.4f} deg")
    print(f"Velocity RMSE: {summary['body_velocity_error_mps']['rmse']:.4f} m/s")
    print(f"Scale: {summary['alignment_scale']:.6f}")


if __name__ == "__main__":
    main()
