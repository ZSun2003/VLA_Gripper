import math

import numpy as np


def quaternion_log(quaternion):
    quaternion = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        raise ValueError("四元数不能为零")
    quaternion = quaternion / norm
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    vector = quaternion[1:]
    vector_norm = np.linalg.norm(vector)
    if vector_norm < 1e-10:
        return np.zeros(3)
    angle = 2.0 * math.atan2(vector_norm, quaternion[0])
    return angle * vector / vector_norm


class VectorDynamics:
    def __init__(self, alpha=0.25):
        self.alpha = float(alpha)
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("滤波系数必须在 (0, 1] 内")
        self.time = None
        self.value = None
        self.velocity = None
        self.acceleration = np.zeros(0)

    def update(self, timestamp, value, measured_velocity=None):
        value = np.asarray(value, dtype=float)
        if self.time is None:
            self.time = float(timestamp)
            self.value = value.copy()
            self.velocity = np.zeros_like(value) if measured_velocity is None else np.asarray(measured_velocity, dtype=float).copy()
            self.acceleration = np.zeros_like(value)
            return self.velocity.copy(), self.acceleration.copy()
        dt = float(timestamp) - self.time
        if dt <= 1e-6:
            return self.velocity.copy(), self.acceleration.copy()
        if measured_velocity is None:
            raw_velocity = (value - self.value) / dt
        else:
            raw_velocity = np.asarray(measured_velocity, dtype=float)
        raw_acceleration = (raw_velocity - self.velocity) / dt
        self.velocity = (1.0 - self.alpha) * self.velocity + self.alpha * raw_velocity
        self.acceleration = (1.0 - self.alpha) * self.acceleration + self.alpha * raw_acceleration
        self.time = float(timestamp)
        self.value = value.copy()
        return self.velocity.copy(), self.acceleration.copy()


class AngularDynamics:
    def __init__(self, alpha=0.25):
        self.alpha = float(alpha)
        self.time = None
        self.quaternion = None
        self.velocity = np.zeros(3)
        self.acceleration = np.zeros(3)

    def update(self, timestamp, quaternion):
        quaternion = np.asarray(quaternion, dtype=float)
        quaternion = quaternion / np.linalg.norm(quaternion)
        if self.time is None:
            self.time = float(timestamp)
            self.quaternion = quaternion.copy()
            return self.velocity.copy(), self.acceleration.copy()
        dt = float(timestamp) - self.time
        if dt <= 1e-6:
            return self.velocity.copy(), self.acceleration.copy()
        previous = self.quaternion
        relative = np.concatenate((
            [quaternion[0] * previous[0] + quaternion[1:] @ previous[1:]],
            previous[0] * quaternion[1:] - quaternion[0] * previous[1:] - np.cross(quaternion[1:], previous[1:]),
        ))
        raw_velocity = quaternion_log(relative) / dt
        raw_acceleration = (raw_velocity - self.velocity) / dt
        self.velocity = (1.0 - self.alpha) * self.velocity + self.alpha * raw_velocity
        self.acceleration = (1.0 - self.alpha) * self.acceleration + self.alpha * raw_acceleration
        self.time = float(timestamp)
        self.quaternion = quaternion.copy()
        return self.velocity.copy(), self.acceleration.copy()


class PhysicalStateEstimator:
    def __init__(self, alpha=0.25):
        self.joint_dynamics = VectorDynamics(alpha)
        self.tcp_position = VectorDynamics(alpha)
        self.tcp_rotation = AngularDynamics(alpha)

    def joints(self, timestamp, positions, velocities=None):
        return self.joint_dynamics.update(timestamp, positions, velocities)

    def tcp(self, timestamp, position, quaternion):
        linear_velocity, linear_acceleration = self.tcp_position.update(timestamp, position)
        angular_velocity, angular_acceleration = self.tcp_rotation.update(timestamp, quaternion)
        return linear_velocity, angular_velocity, linear_acceleration, angular_acceleration
