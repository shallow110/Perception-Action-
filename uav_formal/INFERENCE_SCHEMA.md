# Multirotor model-input archive

`uav_formal.infer` accepts either raw 50 Hz IMU or precomputed model inputs.
Both archives require `task_context` and `previous_control`.

| Key | Shape | Meaning |
|---|---|---|
| `imu` | `[N, B, 6]` | raw six-axis IMU in m/s² and rad/s |
| `imu_time_s` | `[N]` | optional 50 Hz sample midpoints, from 0.01 s |
| `imu_window` | `[B, T, S, 6]` | precomputed normalized six-axis windows |
| `imu_summary` | `[B, T, 54]` | precomputed inertial summaries |
| `task_context` | `[B, T, 30]` | runtime task context |
| `previous_control` | `[B, T, 4]` | normalized executed-control history |

For raw IMU, provide `imu` with `T = N / 5 + 1`. Samples use a fixed
50 Hz clock. The first decision is at 0 s and subsequent decisions are
0.1 s apart. Provide `task_context` and `previous_control` on the same
decision clock.

For precomputed inputs, supply `imu_window` and `imu_summary`.

Run the network with:

```powershell
python -m uav_formal.infer `
  --inputs path/to/uav_model_inputs.npz `
  --checkpoint checkpoints/uav_policy.pt `
  --output outputs/uav_predictions.npz
```
