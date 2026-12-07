import argparse

import torch

from .model import Method3GraphGNC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    model = Method3GraphGNC().eval()
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(payload["model"], strict=True)
    imu = torch.zeros(1, 6)
    nominal_gyro = torch.zeros(1, 3)
    mission = torch.zeros(1, 6)
    reference = torch.tensor([[1000.0, 100.0, 0.0, 800.0, 100.0, 0.0]])
    state = {}
    for index in range(args.steps):
        state = model.step(
            imu, nominal_gyro, mission, reference,
            held_mode=state.get("control_state"),
            replan_due=index % 4 == 0,
            summary_state=state.get("summary_state"),
            previous_action=state.get("action", torch.zeros(1)),
            guidance_hidden=state.get("guidance_hidden"),
            phase_state=state.get("phase_state"),
            phase_correction=state.get("phase_correction"),
        )
    print({"steps": args.steps, "action": state["action"].tolist()})


if __name__ == "__main__":
    main()
