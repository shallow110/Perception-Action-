import argparse
from pathlib import Path

import numpy as np
import torch

from .model import CONTEXT_DIM, IMU_SCALE_VALUES, SUMMARY_DIM, load_checkpoint


INPUT_KEYS = ("imu_window", "imu_summary", "task_context", "previous_control")


IMU_HZ = 50
IMU_DT_S = 1 / IMU_HZ
DECISION_STEPS = 5
HISTORY_SAMPLES = IMU_HZ
WINDOW_TOKENS = 20
EMA_TIMES_S = np.array([0.12, 0.35, 1.0, 3.0, 8.0])

TOKEN_WEIGHTS = np.array([[0.4, 0.4, 0.2, 0., 0.], [0., 0., 0.2, 0.4, 0.4]])


def prepare_imu_inputs(imu, imu_time_s=None):
    signal = np.asarray(imu, dtype=np.float64)
    if signal.ndim != 3 or signal.shape[-1] != 6 or not np.isfinite(signal).all():
        raise ValueError("expected finite IMU with shape [samples, batch, 6]")
    samples, batch, channels = signal.shape
    if samples == 0 or batch == 0 or samples % DECISION_STEPS:
        raise ValueError("IMU must contain complete 0.1 s decision intervals and at least one episode")
    if imu_time_s is not None:
        clock = np.asarray(imu_time_s, dtype=np.float64)
        if clock.shape != (samples,) or not np.allclose(
            clock, (np.arange(samples) + 0.5) * IMU_DT_S, rtol=0., atol=2e-6
        ):
            raise ValueError("imu_time_s must contain the 50 Hz interval midpoints starting at 0.01 s")

    signal = signal / IMU_SCALE_VALUES
    padded = np.pad(signal, ((HISTORY_SAMPLES, 0), (0, 0), (0, 0)))
    steps = samples // DECISION_STEPS + 1
    windows = np.zeros((batch, steps, WINDOW_TOKENS, channels), dtype=np.float32)
    summaries = np.zeros((batch, steps, SUMMARY_DIM), dtype=np.float32)
    mean = np.zeros((batch, channels))
    m2 = np.zeros_like(mean)
    ema = np.zeros((len(EMA_TIMES_S), batch, channels))
    weight = -np.expm1(-IMU_DT_S / EMA_TIMES_S)[:, None, None]

    for count, value in enumerate(signal, 1):
        delta = value - mean
        mean += delta / count
        m2 += delta * (value - mean)
        if count == 1:
            ema[:] = value
        else:
            ema += weight * (value - ema)
        if count % DECISION_STEPS == 0:
            step = count // DECISION_STEPS
            history = padded[count:count + HISTORY_SAMPLES].reshape(-1, 5, batch, channels)
            tokens = np.einsum("ks,gsbc->bgkc", TOKEN_WEIGHTS, history)
            windows[:, step] = tokens.reshape(batch, WINDOW_TOKENS, channels)
            stdev = np.sqrt(np.maximum(0, m2 / count))
            summaries[:, step] = np.column_stack((value, mean, stdev, *ema, ema[0] - ema[-1]))

    return windows, summaries


def run(inputs, checkpoint):
    valid_decisions = None
    if "imu" in inputs and "imu_window" not in inputs:
        imu = np.asarray(inputs["imu"])
        if "episode_samples" in inputs and imu.ndim == 3:
            samples, batch = imu.shape[:2]
            lengths = np.asarray(inputs["episode_samples"])
            if (lengths.shape != (batch,) or lengths.dtype.kind not in "iu"
                    or np.any(lengths < 1) or np.any(lengths > samples)):
                raise ValueError("invalid episode_samples")
            valid_samples = np.arange(samples)[:, None] < lengths
            imu = np.where(valid_samples[..., None], imu, 0)
            valid_decisions = np.arange(samples // DECISION_STEPS + 1) <= lengths[:, None] // DECISION_STEPS
        window, summary = prepare_imu_inputs(imu, inputs.get("imu_time_s"))
        inputs = {"imu_window": window, "imu_summary": summary,
                  "task_context": inputs["task_context"], "previous_control": inputs["previous_control"]}
        decisions = window.shape[:2]
        if (inputs["task_context"].shape != (*decisions, CONTEXT_DIM)
                or inputs["previous_control"].shape != (*decisions, 4)):
            raise ValueError("task context and previous control must align with the 0.1 s decision clock")
        if valid_decisions is not None:
            for key in ("task_context", "previous_control"):
                values = inputs[key]
                if not np.isfinite(values[valid_decisions]).all():
                    raise ValueError(f"invalid {key} within an episode")
                inputs[key] = np.where(valid_decisions[..., None], values, 0)
    model, _ = load_checkpoint(checkpoint)
    tensors = [torch.from_numpy(np.asarray(inputs[key], dtype=np.float32)) for key in INPUT_KEYS]
    with torch.inference_mode():
        output = model(*tensors)
    result = {"action": output["action"].numpy(), "belief": output["belief_mean"].numpy()}
    if valid_decisions is not None:
        for values in result.values():
            values[~valid_decisions] = np.nan
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/uav_policy.pt")
    parser.add_argument("--output", default="outputs/uav_predictions.npz")
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as archive:
        keys = INPUT_KEYS if "imu_window" in archive else ("imu", *INPUT_KEYS[2:])
        inputs = {key: archive[key] for key in keys}
        if "imu_window" not in archive:
            inputs.update((key, archive[key]) for key in ("imu_time_s", "episode_samples") if key in archive)
    result = run(inputs, args.checkpoint)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **result)
    print(destination.resolve())


if __name__ == "__main__":
    main()
