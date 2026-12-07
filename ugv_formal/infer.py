import argparse
from pathlib import Path

import numpy as np
import torch

from .model import load_checkpoint


INPUT_KEYS = ("summary", "task", "previous")


def run(inputs, checkpoint):
    model, _ = load_checkpoint(checkpoint)
    tensors = [torch.from_numpy(np.asarray(inputs[key], dtype=np.float32)) for key in INPUT_KEYS]
    with torch.inference_mode():
        output = model(*tensors)
    return {
        "logits": output["logits"].numpy(),
        "action_index": output["logits"].argmax(dim=-1).numpy(),
        "belief": output["belief"].mean(dim=0).numpy(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/ugv_policy.pt")
    parser.add_argument("--output", default="outputs/ugv_predictions.npz")
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as archive:
        inputs = {key: archive[key] for key in INPUT_KEYS}
    result = run(inputs, args.checkpoint)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **result)
    print(destination.resolve())


if __name__ == "__main__":
    main()
