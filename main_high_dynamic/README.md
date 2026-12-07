# Main High-Dynamic Flight Method

This directory contains the deployable neural controller for the high-dynamic flight experiment. The method combines a causal six-axis inertial summary, an SO(3) phase observer, a sequential probabilistic belief ensemble, a directed graph layer and uncertainty-aware window selection.

## Components

- `model.py`: stateful 100 Hz controller and 0.5 s decision-rate interface.
- `phase_observer.py`: causal gyro-bias calibration and SO(3) phase propagation.
- `causal_summary.py`: causal multi-scale inertial memory.
- `sequential_belief_policy.py`: recurrent probabilistic belief graph policy.
- `graph_layer.py`: gated directed message passing.
- `control_spec.py`: phase-window action vocabulary and reference scales.
- `infer.py`: deployment inference from an aligned model-input `.npz` file.
- `checkpoints/model.pt`: complete checkpoint containing the controller and its internal observer/policy parameters.

## Installation

From `open_source_release`:

```powershell
python -m pip install -r requirements.txt
```

## Run a smoke test

```powershell
python -m main_high_dynamic.smoke_test --checkpoint main_high_dynamic/checkpoints/model.pt
```

## Run inference

The input archive contains four aligned arrays with one row per 100 Hz sample:

- `imu`: `[N, 6]` six-axis inertial measurements.
- `nominal_gyro`: `[N, 3]` aligned angular-rate auxiliary array.
- `mission`: `[N, 6]` aligned runtime task-context array.
- `reference`: `[N, 6]` aligned auxiliary navigation array consumed by the checkpoint.

An optional `replan_due` array of shape `[N]` controls the decision instants. Without it, the runner replans every 50 samples.

```powershell
python -m main_high_dynamic.infer `
  --input path/to/inference_input.npz `
  --checkpoint main_high_dynamic/checkpoints/model.pt `
  --output outputs/main_high_dynamic_predictions.npz
```

The output contains the binary action, selected window index, estimated phase, estimated gyro bias, belief uncertainty and the replan mask.

The release does not include upstream construction modules. The trained
checkpoint retains the four-array runtime interface above; exact replay
therefore requires those aligned model inputs, while no external path-definition
file is distributed here.

