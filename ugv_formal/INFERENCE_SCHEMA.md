# Ground-vehicle model-input archive

`ugv_formal.infer` reads an `.npz` archive containing the tensors consumed by
the released network:

| Key | Shape | Meaning |
|---|---|---|
| `summary` | `[B, T, 93]` | aligned six-axis inertial summary |
| `task` | `[B, T, 3]` | runtime task context |
| `previous` | `[B, T, 1]` | executed-control history |

Run the network with:

```powershell
python -m ugv_formal.infer `
  --inputs path/to/ugv_model_inputs.npz `
  --checkpoint checkpoints/ugv_policy.pt `
  --output outputs/ugv_predictions.npz
```
