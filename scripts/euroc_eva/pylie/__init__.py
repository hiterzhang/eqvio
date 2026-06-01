import bisect
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class R3:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=float).reshape(3)

    @classmethod
    def from_list(cls, row):
        return cls([float(x) for x in row[:3]])

    def as_vector(self):
        return self.value.copy()


class SO3:
    def __init__(self, rotation=None):
        if rotation is None:
            self.rotation = Rotation.identity()
        elif isinstance(rotation, SO3):
            self.rotation = rotation.rotation
        elif isinstance(rotation, Rotation):
            self.rotation = rotation
        else:
            q = np.asarray(rotation, dtype=float).reshape(4)
            self.rotation = Rotation.from_quat([q[1], q[2], q[3], q[0]])

    @classmethod
    def identity(cls):
        return cls(Rotation.identity())

    @classmethod
    def from_wxyz(cls, q):
        return cls(q)

    def inv(self):
        return SO3(self.rotation.inv())

    def log(self):
        return self.rotation.as_rotvec()

    def as_euler(self):
        return self.rotation.as_euler("xyz", degrees=True)

    def __mul__(self, other):
        if isinstance(other, SO3):
            return SO3(self.rotation * other.rotation)
        arr = np.asarray(other, dtype=float)
        shape = arr.shape
        rotated = self.rotation.apply(arr.reshape(3))
        return rotated.reshape(shape)


class SE3:
    def __init__(self, rotation=None, translation=None):
        self._R = SO3.identity() if rotation is None else SO3(rotation)
        self._x = R3(np.zeros(3) if translation is None else translation)

    @classmethod
    def from_list(cls, row, fmt="xw"):
        values = [float(x) for x in row[:7]]
        x = values[:3]
        q = values[3:7]
        if fmt == "xw":
            q_wxyz = q
        elif fmt == "xq":
            q_wxyz = [q[3], q[0], q[1], q[2]]
        else:
            raise ValueError("Unsupported pose format: {}".format(fmt))
        return cls(SO3.from_wxyz(q_wxyz), x)

    def x(self):
        return self._x

    def R(self):
        return self._R

    def transformed(self, rotation, translation, scale=1.0):
        rotation = SO3(rotation)
        x = scale * (rotation * self._x.as_vector()) + np.asarray(translation, dtype=float).reshape(3)
        R = rotation * self._R
        return SE3(R, x)


@dataclass
class _Scale:
    value: float

    def as_float(self):
        return float(self.value)


class SIM3:
    def __init__(self, rotation=None, translation=None, scale=1.0):
        self.rotation = SO3.identity() if rotation is None else SO3(rotation)
        self.translation = np.zeros(3) if translation is None else np.asarray(translation, dtype=float).reshape(3)
        self.scale = float(scale)

    @classmethod
    def identity(cls):
        return cls()

    def s(self):
        return _Scale(self.scale)

    def transform_pose(self, pose):
        return pose.transformed(self.rotation, self.translation, self.scale)


class Trajectory:
    def __init__(self, elements, stamps):
        order = np.argsort(np.asarray(stamps, dtype=float))
        self._times = [float(stamps[i]) for i in order]
        self._elements = [elements[i] for i in order]

    def __len__(self):
        return len(self._elements)

    def get_times(self):
        return list(self._times)

    def get_elements(self):
        return list(self._elements)

    def begin_time(self):
        return self._times[0]

    def end_time(self):
        return self._times[-1]

    def truncate(self, start, stop):
        keep = [(t, e) for t, e in zip(self._times, self._elements) if start <= t <= stop]
        self._times = [t for t, _ in keep]
        self._elements = [e for _, e in keep]

    def __getitem__(self, key):
        if isinstance(key, (list, tuple, np.ndarray)):
            return Trajectory([self._interpolate(float(t)) for t in key], [float(t) for t in key])
        return self._elements[key]

    def _interpolate(self, time):
        if time <= self._times[0]:
            return self._elements[0]
        if time >= self._times[-1]:
            return self._elements[-1]

        idx = bisect.bisect_left(self._times, time)
        t0, t1 = self._times[idx - 1], self._times[idx]
        e0, e1 = self._elements[idx - 1], self._elements[idx]
        alpha = (time - t0) / (t1 - t0)

        if isinstance(e0, R3):
            return R3((1.0 - alpha) * e0.as_vector() + alpha * e1.as_vector())

        if isinstance(e0, SE3):
            x = (1.0 - alpha) * e0.x().as_vector() + alpha * e1.x().as_vector()
            slerp = Slerp([t0, t1], Rotation.concatenate([e0.R().rotation, e1.R().rotation]))
            return SE3(SO3(slerp([time])[0]), x)

        raise TypeError("Unsupported trajectory element type: {}".format(type(e0).__name__))

    def get_velocity(self, time):
        if len(self._times) < 2:
            return np.zeros(6)

        idx = bisect.bisect_left(self._times, time)
        i0 = max(0, min(idx - 1, len(self._times) - 2))
        i1 = i0 + 1
        dt = self._times[i1] - self._times[i0]
        if dt <= 0:
            return np.zeros(6)

        p0 = self._elements[i0].x().as_vector()
        p1 = self._elements[i1].x().as_vector()
        linear_world = (p1 - p0) / dt
        linear = self._interpolate(time).R().inv() * linear_world
        return np.hstack((np.zeros(3), linear))


def _umeyama(source, target):
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    n = source.shape[0]

    src_mean = source.mean(axis=0)
    tgt_mean = target.mean(axis=0)
    src_centered = source - src_mean
    tgt_centered = target - tgt_mean

    covariance = (tgt_centered.T @ src_centered) / n
    U, singular_values, Vt = np.linalg.svd(covariance)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[-1, -1] = -1.0

    R = U @ S @ Vt
    src_var = np.mean(np.sum(src_centered * src_centered, axis=1))
    scale = np.trace(np.diag(singular_values) @ S) / src_var if src_var > 0 else 1.0
    t = tgt_mean - scale * (R @ src_mean)
    return SO3(Rotation.from_matrix(R)), t, scale


def align_trajectory(est_trajectory, true_trajectory, ret_params=False):
    times = est_trajectory.get_times()
    source = np.vstack([pose.x().as_vector() for pose in est_trajectory.get_elements()])
    target = np.vstack([pose.x().as_vector() for pose in true_trajectory[times].get_elements()])
    R, t, scale = _umeyama(source, target)
    alignment = SIM3(R, t, scale)
    aligned = Trajectory([alignment.transform_pose(pose) for pose in est_trajectory.get_elements()], times)
    if ret_params:
        return aligned, alignment
    return aligned


analysis = SimpleNamespace(align_trajectory=align_trajectory)

__all__ = ["R3", "SO3", "SE3", "SIM3", "Trajectory", "analysis"]
