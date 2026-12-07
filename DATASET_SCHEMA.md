# Dataset schema

Each `*.npz` file in `data/` contains one platform split. In `imu` and
`truth`, the first axis is time and the second axis is the episode index.
`samples` is the maximum number of IMU samples in that split.

## Shared arrays

| Array | Shape | Unit | Meaning |
|---|---|---|---|
| `imu` | `(samples, episodes, 6)` | m s^-2, rad s^-1 | Six-axis inertial sequence. The first three channels are specific force and the last three are angular rate. All six channels use six decimal places. |
| `truth` | `(samples + 1, episodes, state_dim)` | platform-dependent | Synchronized state truth at the state clock. |
| `episode_samples` | `(episodes,)` | samples | Valid IMU sample count for each episode. |

For episode `i`, let `n = episode_samples[i]`. Use `imu[:n, i]` and
`truth[:n + 1, i]`. The remaining rows of a shorter episode contain `NaN`
padding.

Each episode starts at relative time zero. Using `dt_s` from the sidecar,
the state clock is `np.arange(n + 1) * dt_s` and the IMU clock is
`(np.arange(n) + 0.5) * dt_s`.

## UAV truth channels

`truth[..., :]` is ordered as position xyz, velocity xyz, quaternion wxyz and
yaw. The UAV sampling interval is 0.02 s (50 Hz). IMU timestamps are the
midpoints of consecutive state timestamps. The policy makes one decision
every five IMU samples (0.1 s).

## UGV truth channels

`truth[..., :]` is ordered as position xy, velocity xy, yaw and yaw rate. The
UGV sampling interval is 0.02 s and the policy decision interval is 5 inertial
samples.

## Split inventory

The train and validation files are indexed in `data/dataset_index.json`. Each
sidecar JSON file records channel names, sampling interval and episode count.
