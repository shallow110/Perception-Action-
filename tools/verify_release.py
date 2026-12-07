import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def verify_arrays(archive, item, schema_version):
    samples, episodes, dt = item["samples"], item["episodes"], item["dt_s"]
    keys = set(archive.files)
    shapes = {"imu": (samples, episodes, len(item["imu_channels"])),
              "truth": (samples + 1, episodes, len(item["truth_channels"]))}
    has_clock = schema_version == "1.0" or bool(keys & {"time_s", "imu_time_s"})
    if has_clock:
        shapes.update(time_s=(samples + 1,), imu_time_s=(samples,))
    if schema_version != "1.0":
        shapes["episode_samples"] = (episodes,)
    has_context = item["platform"] == "uav" and bool(keys & {"task_context", "previous_control"})
    if has_context:
        steps = samples // item["decision_steps"] + 1
        shapes.update(task_context=(episodes, steps, 30), previous_control=(episodes, steps, 4))
    if keys != set(shapes):
        raise ValueError("unexpected array names")
    for key, shape in shapes.items():
        if archive[key].shape != shape:
            raise ValueError(f"unexpected shape for {key}")

    imu, truth = archive["imu"], archive["truth"]
    if has_clock:
        if not np.allclose(archive["time_s"], np.arange(samples + 1) * dt, rtol=0., atol=2e-6):
            raise ValueError("invalid state clock")
        if not np.allclose(archive["imu_time_s"], (np.arange(samples) + 0.5) * dt, rtol=0., atol=2e-6):
            raise ValueError("invalid IMU clock")
    if schema_version == "1.0":
        if not np.isfinite(imu).all() or not np.isfinite(truth).all():
            raise ValueError("nonfinite IMU or truth samples")
        if has_context and any(not np.isfinite(archive[key]).all() for key in ("task_context", "previous_control")):
            raise ValueError("invalid task context or control history")
        return

    lengths = archive["episode_samples"]
    if lengths.dtype.kind not in "iu" or np.any(lengths < 1) or int(lengths.max()) != samples:
        raise ValueError("invalid episode_samples")
    for name, values, mask in (
        ("imu", imu, np.arange(samples)[:, None] < lengths),
        ("truth", truth, np.arange(samples + 1)[:, None] <= lengths),
    ):
        if not np.isfinite(values[mask]).all() or not np.isnan(values[~mask]).all():
            raise ValueError(f"invalid {name} values or padding")
    imu_values = imu[np.arange(samples)[:, None] < lengths]
    if not np.array_equal(imu_values, np.round(imu_values, item["imu_decimal_places"])):
        raise ValueError("IMU precision differs from metadata")
    if has_context:
        valid = np.arange(steps) <= lengths[:, None] // item["decision_steps"]
        for key in ("task_context", "previous_control"):
            values = archive[key]
            if not np.isfinite(values[valid]).all() or not np.isnan(values[~valid]).all():
                raise ValueError(f"invalid {key} values or padding")


def main():
    root = Path(__file__).resolve().parents[1]
    data_root = root / "data"
    index_path = data_root / "dataset_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    schema_version = index["schema_version"]
    if schema_version not in {"1.0", "2.0"}:
        raise RuntimeError(f"unsupported dataset schema: {schema_version}")
    release_files = [index_path]
    for item in index["datasets"]:
        path = data_root / item["path"]
        metadata = data_root / item["metadata"]
        release_files.extend((path, metadata))
        sidecar = json.loads(metadata.read_text(encoding="utf-8"))
        expected = {key: value for key, value in item.items() if key not in {"path", "metadata", "sha256"}}
        if sidecar != expected:
            raise RuntimeError(f"metadata mismatch: {metadata.name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise RuntimeError(f"hash mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as archive:
            try:
                verify_arrays(archive, item, schema_version)
            except ValueError as exc:
                raise RuntimeError(f"{path.name}: {exc}") from exc
    zip_path = root / "data.zip"
    if zip_path.is_file():
        with ZipFile(zip_path) as archive:
            for path in release_files:
                if archive.read(path.relative_to(root).as_posix()) != path.read_bytes():
                    raise RuntimeError(f"data.zip mismatch: {path.name}")
    print(f"verified {len(index['datasets'])} datasets")


if __name__ == "__main__":
    main()
