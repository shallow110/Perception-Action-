








import numpy as np
import torch
from scipy.signal import lfilter


IMU_MEMORY_SCALE = np.asarray([1200.0, 20.0, 20.0, 40.0, 40.0, 40.0], dtype=np.float32)
REFERENCE_MEMORY_SCALE = np.asarray(
    [30000.0, 10000.0, 3000.0, 1000.0, 1000.0, 1000.0], dtype=np.float32
)
EMA_TAU_S = (0.2, 1.0, 5.0, 20.0)
DT = 0.01
SUMMARY_DIM = 76
SUMMARY_STATE_DIM = 48


def _roll_demodulate_numpy(imu, phase):
    output = np.asarray(imu, dtype=np.float32).copy()
    sine, cosine = phase[:, 0], phase[:, 1]
    output[:, 1] = cosine * imu[:, 1] - sine * imu[:, 2]
    output[:, 2] = sine * imu[:, 1] + cosine * imu[:, 2]
    output[:, 4] = cosine * imu[:, 4] - sine * imu[:, 5]
    output[:, 5] = sine * imu[:, 4] + cosine * imu[:, 5]
    return output


def causal_summary_sequence(
    imu, phase_estimate, mission, reference, previous_control, previous_action
):

    imu = np.asarray(imu, dtype=np.float32)
    phase_estimate = np.asarray(phase_estimate, dtype=np.float32)
    phase_norm = np.linalg.norm(phase_estimate, axis=-1, keepdims=True).clip(1e-6)
    phase_estimate = phase_estimate / phase_norm
    axis = _roll_demodulate_numpy(imu, phase_estimate) / IMU_MEMORY_SCALE
    raw = imu / IMU_MEMORY_SCALE
    count = np.arange(1, len(imu) + 1, dtype=np.float32)[:, None]
    mean = np.cumsum(axis, axis=0, dtype=np.float64).astype(np.float32) / count
    second = np.cumsum(axis * axis, axis=0, dtype=np.float64).astype(np.float32) / count
    std = np.sqrt(np.maximum(second - mean * mean, 0.0)).astype(np.float32)
    raw_mean = np.cumsum(raw, axis=0, dtype=np.float64).astype(np.float32) / count
    emas = []
    for tau in EMA_TAU_S:
        alpha = DT / float(tau)
        initial = ((1.0 - alpha) * axis[0])[None]
        filtered, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], axis, axis=0, zi=initial)
        emas.append(filtered.astype(np.float32))
    previous_action = np.asarray(previous_action, dtype=np.float32).reshape(-1, 1)
    duty = np.cumsum(previous_action, axis=0, dtype=np.float64).astype(np.float32) / count
    alpha = DT / 2.0
    recent, _ = lfilter(
        [alpha], [1.0, -(1.0 - alpha)], previous_action, axis=0,
        zi=((1.0 - alpha) * previous_action[0])[None],
    )
    control = np.asarray(previous_control, dtype=np.float32).copy()
    control[:, 2] /= 35.0
    initial_velocity = np.repeat(
        (np.asarray(reference[0, 3:6], dtype=np.float32) / 1000.0)[None], len(imu), axis=0
    )
    result = np.concatenate(
        [
            axis, mean, std, raw_mean, *emas, axis - emas[-1],
            np.asarray(mission, dtype=np.float32),
            np.asarray(reference, dtype=np.float32) / REFERENCE_MEMORY_SCALE,
            control, phase_estimate, duty, recent.astype(np.float32), initial_velocity,
        ],
        axis=-1,
    )
    if result.shape[1] != SUMMARY_DIM or not np.isfinite(result).all():
        raise FloatingPointError("invalid causal inertial summary")
    return result.astype(np.float32)


def initial_summary_state(batch_size, device, dtype):
    return torch.zeros(int(batch_size), SUMMARY_STATE_DIM, device=device, dtype=dtype)


def update_summary_state(
    state, imu, phase_estimate, mission, reference, previous_control, previous_action
):

    if state is None:
        state = initial_summary_state(imu.shape[0], imu.device, imu.dtype)
    phase = phase_estimate / phase_estimate.norm(
        dim=-1, keepdim=True
    ).clamp_min(1e-6)
    sine, cosine = phase[:, 0], phase[:, 1]
    axis = imu.clone()
    axis[:, 1] = cosine * imu[:, 1] - sine * imu[:, 2]
    axis[:, 2] = sine * imu[:, 1] + cosine * imu[:, 2]
    axis[:, 4] = cosine * imu[:, 4] - sine * imu[:, 5]
    axis[:, 5] = sine * imu[:, 4] + cosine * imu[:, 5]
    scale = axis.new_tensor(IMU_MEMORY_SCALE)
    axis = axis / scale
    raw = imu / scale
    old_count = state[:, 0:1]
    count = old_count + 1.0
    sum_axis = state[:, 1:7] + axis
    sum_square = state[:, 7:13] + axis.square()
    sum_raw = state[:, 13:19] + raw
    mean = sum_axis / count
    std = (sum_square / count - mean.square()).clamp_min(0.0).sqrt()
    raw_mean = sum_raw / count
    previous_emas = state[:, 19:43].reshape(-1, len(EMA_TAU_S), 6)
    updated_emas = []
    first = old_count <= 0.0
    for index, tau in enumerate(EMA_TAU_S):
        alpha = DT / float(tau)
        updated = (1.0 - alpha) * previous_emas[:, index] + alpha * axis
        updated = torch.where(first, axis, updated)
        updated_emas.append(updated)
    emas = torch.stack(updated_emas, dim=1)
    previous_action = previous_action.reshape(-1, 1).to(imu)
    duty_sum = state[:, 43:44] + previous_action
    duty = duty_sum / count
    recent = (1.0 - DT / 2.0) * state[:, 44:45] + (DT / 2.0) * previous_action
    recent = torch.where(first, previous_action, recent)
    normalized_reference = reference / reference.new_tensor(REFERENCE_MEMORY_SCALE)
    initial_velocity = torch.where(
        first.expand(-1, 3), normalized_reference[:, 3:6], state[:, 45:48]
    )
    control = previous_control.clone()
    control[:, 2] = control[:, 2] / 35.0
    feature = torch.cat(
        [
            axis, mean, std, raw_mean, emas.reshape(-1, 24), axis - emas[:, -1],
            mission, normalized_reference, control, phase, duty, recent, initial_velocity,
        ],
        dim=-1,
    )
    next_state = torch.cat(
        [count, sum_axis, sum_square, sum_raw, emas.reshape(-1, 24),
         duty_sum, recent, initial_velocity],
        dim=-1,
    )
    return next_state, feature
