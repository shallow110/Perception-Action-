# Inertial Perception–Action Open-Source Release

This package provides the three methods described in the manuscript: the
high-dynamic flight method, the formal multirotor method and the formal
ground-vehicle method. The methods use six-axis inertial sequences, causal
temporal summaries, task context and executed-control history to produce
actions through learned belief–graph policies.

## Package contents

- `uav_formal/`: direct continuous policy, model-input schema and inference
  entry point.
- `ugv_formal/`: direct discrete policy, model-input schema and inference
  entry point.
- `main_high_dynamic/`: causal inertial front end, sequential belief graph
  controller, inference entry point and final neural-network checkpoints.
- `common/graph.py`: shared gated directed message-passing layer.
- `data/`: synchronized inertial sequences and state truth.
  `DATASET_SCHEMA.md` defines every array and channel.
- `checkpoints/`: network weights for the formal multirotor and ground-vehicle methods.
- `tools/verify_release.py`: SHA-256 and dataset-schema verification.
- `requirements.txt`: Python dependencies.

## Installation

Run from this directory:

```powershell
python -m pip install -r requirements.txt
python tools/verify_release.py
```

## Run the multirotor network

```powershell
python -m uav_formal.infer `
  --inputs path/to/uav_model_inputs.npz `
  --checkpoint checkpoints/uav_policy.pt `
  --output outputs/uav_predictions.npz
```

The multirotor policy consumes aligned inertial windows, an inertial summary,
runtime task context and executed-control history. Its output is a
four-dimensional normalized continuous action. See
`uav_formal/INFERENCE_SCHEMA.md` for the model-input archive.

## Run the ground-vehicle network

```powershell
python -m ugv_formal.infer `
  --inputs path/to/ugv_model_inputs.npz `
  --checkpoint checkpoints/ugv_policy.pt `
  --output outputs/ugv_predictions.npz
```

The ground-vehicle policy consumes a 93-channel inertial summary, runtime task
context and the previous normalized steering command. Its belief ensemble and
directed graph produce the discrete steering distribution. See
`ugv_formal/INFERENCE_SCHEMA.md` for the model-input archive.

## Run the high-dynamic flight method

```powershell
python -m main_high_dynamic.smoke_test --checkpoint main_high_dynamic/checkpoints/model.pt
python -m main_high_dynamic.infer `
  --input path/to/inference_input.npz `
  --checkpoint main_high_dynamic/checkpoints/model.pt `
  --output outputs/main_high_dynamic_predictions.npz
```

The high-dynamic method consumes causal six-axis IMU and its aligned runtime
clock/task inputs. It returns a binary action, a phase-window index, the causal
phase estimate, gyro-bias estimate and belief uncertainty.

