import argparse
from pathlib import Path

import numpy as np
import torch

from .model import Method3GraphGNC


def load_controller(checkpoint, device):
    payload = torch.load(checkpoint, map_location=device)
    if "model" in payload:
        model_state = payload["model"]
        hidden = int(payload.get("hidden", 64))
        ensemble = int(payload.get("ensemble", 3))
        calibration = int(payload.get("phase_calibration_cycles", 500))
        threshold = float(payload.get("decision_threshold", 0.5))
    else:
        model_state = payload["policy"]
        hidden = int(payload.get("hidden", 64))
        ensemble = int(payload.get("ensemble", 3))
        calibration = 500
        threshold = 0.5
    model = Method3GraphGNC(hidden, ensemble, threshold, calibration).to(device)
    if "model" in payload:
        model.load_state_dict(model_state, strict=True)
    else:
        missing = model.policy.load_state_dict(model_state, strict=False)
        if missing.unexpected_keys or missing.missing_keys:
            raise RuntimeError(str(missing))
    model.eval()
    return model


@torch.no_grad()
def run_sequence(model, payload, device, default_replan_period=50):
    imu = np.asarray(payload["imu"], dtype=np.float32).reshape(-1, 6)
    nominal_gyro = np.asarray(payload["nominal_gyro"], dtype=np.float32).reshape(-1, 3)
    mission = np.asarray(payload["mission"], dtype=np.float32).reshape(-1, 6)
    reference = np.asarray(payload["reference"], dtype=np.float32).reshape(-1, 6)
    lengths = {len(imu), len(nominal_gyro), len(mission), len(reference)}
    if len(lengths) != 1:
        raise ValueError("imu, nominal_gyro, mission and reference must have equal length")
    if "replan_due" in payload:
        replan = np.asarray(payload["replan_due"]).reshape(-1).astype(bool)
        if len(replan) != len(imu):
            raise ValueError("replan_due has an invalid length")
    else:
        replan = np.arange(len(imu)) % max(int(default_replan_period), 1) == 0
    held_mode = None
    summary_state = None
    guidance_hidden = None
    phase_state = None
    phase_correction = None
    previous_action = torch.zeros(1, device=device)
    actions, modes, phases, biases, uncertainties = [], [], [], [], []
    for index in range(len(imu)):
        tensors = (
            torch.as_tensor(imu[index:index + 1], device=device),
            torch.as_tensor(nominal_gyro[index:index + 1], device=device),
            torch.as_tensor(mission[index:index + 1], device=device),
            torch.as_tensor(reference[index:index + 1], device=device),
        )
        output = model.step(
            *tensors,
            held_mode=held_mode,
            replan_due=bool(replan[index]),
            summary_state=summary_state,
            previous_action=previous_action,
            guidance_hidden=guidance_hidden,
            phase_state=phase_state,
            phase_correction=phase_correction,
        )
        held_mode = output["control_state"]
        summary_state = output["summary_state"]
        guidance_hidden = output.get("guidance_hidden")
        phase_state = output["phase_state"]
        phase_correction = output["phase_correction"]
        previous_action = output["action"].detach()
        actions.append(float(output["action"].item()))
        modes.append(int(output["selected_mode"].item()))
        phases.append(output["estimated_phase"][0].cpu().numpy())
        biases.append(output["estimated_gyro_bias"][0].cpu().numpy())
        uncertainties.append(float(output["belief_uncertainty"].item()))
    return {
        "action": np.asarray(actions, dtype=np.float32),
        "selected_mode": np.asarray(modes, dtype=np.int64),
        "estimated_phase": np.asarray(phases, dtype=np.float32),
        "estimated_gyro_bias": np.asarray(biases, dtype=np.float32),
        "belief_uncertainty": np.asarray(uncertainties, dtype=np.float32),
        "replan_due": replan.astype(np.int8),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", default="main_high_dynamic/checkpoints/model.pt")
    parser.add_argument("--output", default="outputs/main_high_dynamic_predictions.npz")
    parser.add_argument("--replan-period", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    model = load_controller(args.checkpoint, device)
    with np.load(args.input, allow_pickle=False) as payload:
        result = run_sequence(model, payload, device, args.replan_period)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **result)
    print(destination)


if __name__ == "__main__":
    main()
