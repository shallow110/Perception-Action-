












import math

import torch
from torch import nn


DT = 0.01
CALIBRATION_CYCLES = 500
PHASE_OBSERVER_STATE_DIM = 28


def _skew(vector):

    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [
            zero, -z, y,
            z, zero, -x,
            -y, x, zero,
        ],
        dim=-1,
    ).reshape(*vector.shape[:-1], 3, 3)


def _so3_exp(rotation_vector):

    theta2 = rotation_vector.square().sum(dim=-1, keepdim=True)
    theta = theta2.clamp_min(1.0e-12).sqrt()
    small = theta2 < 1.0e-8
    a = torch.where(
        small,
        1.0 - theta2 / 6.0 + theta2.square() / 120.0,
        torch.sin(theta) / theta,
    )
    b = torch.where(
        small,
        0.5 - theta2 / 24.0 + theta2.square() / 720.0,
        (1.0 - torch.cos(theta)) / theta2.clamp_min(1.0e-12),
    )
    cross = _skew(rotation_vector)
    eye = torch.eye(3, dtype=rotation_vector.dtype, device=rotation_vector.device)
    eye = eye.reshape(*([1] * (rotation_vector.ndim - 1)), 3, 3)
    return eye + a.unsqueeze(-1) * cross + b.unsqueeze(-1) * torch.matmul(cross, cross)


def _initial_rotation(reference):

    velocity = reference[..., 3:6]
    elevation = torch.atan2(
        velocity[..., 1], velocity[..., 0].clamp_min(1.0e-6)
    )
    horizontal = (velocity[..., 0].square() + velocity[..., 1].square()).sqrt()
    crossrange = torch.atan2(velocity[..., 2], horizontal.clamp_min(1.0e-6))
    ce, se = torch.cos(elevation), torch.sin(elevation)
    cc, sc = torch.cos(crossrange), torch.sin(crossrange)
    zero, one = torch.zeros_like(ce), torch.ones_like(ce)

    return torch.stack(
        [
            cc * ce, -se, -sc * ce,
            cc * se, ce, -sc * se,
            sc, zero, cc,
        ],
        dim=-1,
    ).reshape(*reference.shape[:-1], 3, 3)


class CausalPhaseObserver(nn.Module):


    def __init__(self, calibration_cycles=CALIBRATION_CYCLES):
        super().__init__()
        self.calibration_cycles = int(calibration_cycles)

        self.bias_residual_head = nn.Sequential(
            nn.Linear(15, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, 3),
        )
        with torch.no_grad():
            nn.init.zeros_(self.bias_residual_head[-1].weight)
            nn.init.zeros_(self.bias_residual_head[-1].bias)

    def initial_state(self, reference):
        batch = reference.shape[0]
        state = reference.new_zeros(batch, PHASE_OBSERVER_STATE_DIM)
        state[:, 0:9] = _initial_rotation(reference).reshape(batch, 9)
        state[:, 21:24] = reference[:, 3:6] / 1000.0
        return state

    @staticmethod
    def phase_from_state(state):
        rotation = state[:, 0:9].reshape(-1, 3, 3)
        sine = rotation[:, 2, 1]
        cosine = rotation[:, 2, 2]
        phase = torch.stack([sine, cosine], dim=-1)
        return phase / phase.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)

    def forward_step(self, imu, nominal_gyro, mission, reference, state=None):







        if state is None:
            state = self.initial_state(reference)
        rotation = state[:, 0:9].reshape(-1, 3, 3)
        previous_measured = state[:, 9:12]
        previous_nominal = state[:, 12:15]
        residual_sum = state[:, 15:18]
        residual_square_sum = state[:, 18:21]
        launch_velocity = state[:, 21:24]
        calibrated_bias = state[:, 24:27]
        count = state[:, 27:28]

        measured_gyro = imu[:, :3]
        residual = measured_gyro - nominal_gyro
        collecting = count < float(self.calibration_cycles)
        updated_sum = torch.where(collecting, residual_sum + residual, residual_sum)
        updated_square = torch.where(
            collecting, residual_square_sum + residual.square(), residual_square_sum
        )
        updated_count = torch.where(collecting, count + 1.0, count)
        denominator = updated_count.clamp_min(1.0)
        residual_mean = updated_sum / denominator
        residual_std = (
            updated_square / denominator - residual_mean.square()
        ).clamp_min(0.0).sqrt()
        calibration_features = torch.cat(
            [
                residual_mean / 0.02,
                residual_std / 0.20,
                mission,
                launch_velocity,
            ],
            dim=-1,
        )
        learned_correction = 0.005 * torch.tanh(
            self.bias_residual_head(calibration_features)
        )
        candidate_bias = residual_mean + learned_correction
        calibration_finished = collecting & (
            updated_count >= float(self.calibration_cycles)
        )
        next_bias = torch.where(
            calibration_finished.expand_as(calibrated_bias),
            candidate_bias,
            calibrated_bias,
        )

        initialized = count > 0.0
        use_measured = count >= float(self.calibration_cycles)
        previous_corrected = previous_measured - next_bias
        current_corrected = measured_gyro - next_bias
        nominal_midpoint = 0.5 * (previous_nominal + nominal_gyro)
        measured_midpoint = 0.5 * (previous_corrected + current_corrected)
        angular_rate = torch.where(
            use_measured.expand_as(nominal_midpoint),
            measured_midpoint,
            nominal_midpoint,
        )
        angular_rate = torch.where(
            initialized.expand_as(angular_rate),
            angular_rate,
            torch.zeros_like(angular_rate),
        )
        next_rotation = torch.matmul(rotation, _so3_exp(float(DT) * angular_rate))


        gram = torch.matmul(next_rotation.transpose(-1, -2), next_rotation)
        eye = torch.eye(3, dtype=next_rotation.dtype, device=next_rotation.device)
        next_rotation = 0.5 * torch.matmul(
            next_rotation, 3.0 * eye.unsqueeze(0) - gram
        )

        next_state = torch.cat(
            [
                next_rotation.reshape(-1, 9),
                measured_gyro,
                nominal_gyro,
                updated_sum,
                updated_square,
                launch_velocity,
                next_bias,
                updated_count,
            ],
            dim=-1,
        )
        phase = self.phase_from_state(next_state)
        return next_state, phase, next_bias

