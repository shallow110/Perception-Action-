

import math

import torch
from torch import nn

from .causal_summary import update_summary_state
from .control_spec import REFERENCE_SCALE, structured_window_codebook
from .phase_observer import CALIBRATION_CYCLES, CausalPhaseObserver
from .sequential_belief_policy import SequentialBeliefGraphPolicy


class Method3GraphGNC(nn.Module):


    input_keys = (
        "imu", "nominal_gyro", "mission", "reference", "previous_control",
        "causal_inertial_memory", "phase_observer_memory", "phase_correction_memory",
    )

    def __init__(
        self, hidden=64, ensemble=3, decision_threshold=0.5,
        phase_calibration_cycles=CALIBRATION_CYCLES,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.ensemble = int(ensemble)
        codebook = structured_window_codebook()
        self.register_buffer("window_codebook", codebook)
        self.register_buffer("decision_threshold", torch.tensor(float(decision_threshold)))
        self.phase_observer = CausalPhaseObserver(phase_calibration_cycles)
        self.policy = SequentialBeliefGraphPolicy(
            hidden=self.hidden, ensemble=self.ensemble, mode_count=len(codebook)
        )

    def set_decision_threshold(self, value):
        self.decision_threshold.fill_(float(value))

    @property
    def sequential_belief_policy(self):
        return self.policy

    @staticmethod
    def _window_action(window, phase):
        phase = phase / phase.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return (
            (window[..., 2] > 0.0)
            & ((phase * window[..., :2]).sum(dim=-1)
               >= torch.cos(torch.deg2rad(window[..., 2])))
        ).to(phase.dtype)

    @staticmethod
    def _correct_phase(observer_phase, correction):
        observer_phase = observer_phase / observer_phase.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        correction = correction / correction.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        return torch.stack(
            [
                observer_phase[..., 0] * correction[..., 1]
                + observer_phase[..., 1] * correction[..., 0],
                observer_phase[..., 1] * correction[..., 1]
                - observer_phase[..., 0] * correction[..., 0],
            ],
            dim=-1,
        )

    @torch.no_grad()
    def step(
        self, imu, nominal_gyro, mission, reference, hidden=None,
        held_mode=None, replan_due=True, summary_state=None, previous_action=None,
        guidance_hidden=None, phase_state=None, phase_correction=None,
        feedback_mode=None, feedback_previous_action=None,
    ):
        if imu.ndim == 3:
            imu = imu[:, -1]
            nominal_gyro = nominal_gyro[:, -1]
            mission = mission[:, -1]
            reference = reference[:, -1]
        batch = imu.shape[0]
        if held_mode is None:
            input_mode = torch.zeros(batch, dtype=torch.long, device=imu.device)
        else:
            input_mode = held_mode.to(device=imu.device, dtype=torch.long).reshape(-1)
        if feedback_mode is None:
            feedback_input_mode = input_mode
        else:
            feedback_input_mode = feedback_mode.to(
                device=imu.device, dtype=torch.long
            ).reshape(-1)
        previous_control = self.window_codebook.index_select(
            0, feedback_input_mode
        ).to(imu)
        if previous_action is None:
            previous_action = imu.new_zeros(batch)
        if feedback_previous_action is None:
            feedback_previous_action = previous_action
        else:
            feedback_previous_action = feedback_previous_action.to(imu).reshape(-1)
        phase_state, observer_phase, estimated_gyro_bias = self.phase_observer.forward_step(
            imu, nominal_gyro, mission, reference, phase_state,
        )
        summary_state, causal_summary = update_summary_state(
            summary_state, imu, observer_phase, mission, reference,
            previous_control, feedback_previous_action,
        )
        if phase_correction is None:
            phase_correction = torch.stack(
                [imu.new_zeros(batch), imu.new_ones(batch)], dim=-1
            )
        corrected_phase = self._correct_phase(observer_phase, phase_correction)
        if torch.is_tensor(replan_due):
            replan_mask = replan_due.to(device=imu.device, dtype=torch.bool).reshape(-1)
            do_replan = bool(replan_mask.any())
        else:
            replan_mask = torch.full(
                (batch,), bool(replan_due), dtype=torch.bool, device=imu.device
            )
            do_replan = bool(replan_due)
        if not do_replan:
            window = self.window_codebook.index_select(0, input_mode).to(imu)
            action = self._window_action(window, corrected_phase)
            zero = action.new_zeros(batch)
            return {
                "action": action, "base_action": action,
                "selected_mode": input_mode, "proposed_mode": input_mode,
                "prior_proposed_mode": input_mode, "risk_neutral_mode": input_mode,
                "selected_window": window, "control_state": input_mode,
                "summary_state": summary_state, "hidden": hidden,
                "guidance_hidden": guidance_hidden,
                "phase_state": phase_state,
                "phase_correction": phase_correction,
                "observer_phase": observer_phase,
                "estimated_phase": corrected_phase,
                "estimated_gyro_bias": estimated_gyro_bias,
                "replanned": replan_mask,
                "epistemic": zero, "aleatoric": zero,
                "belief_uncertainty": zero, "uncertainty_adjustment": zero,
                "uncertainty_changed_mode": replan_mask.new_zeros(batch),
            }

        normalized_reference = reference / REFERENCE_SCALE.to(reference)
        normalized_control = previous_control.clone()
        normalized_control[..., 2] /= 35.0



        if guidance_hidden is None:
            guidance_hidden = imu.new_zeros(1, batch, 2 * self.hidden)
        output = self.policy(
            causal_summary.unsqueeze(1), mission.unsqueeze(1),
            normalized_reference.unsqueeze(1), normalized_control.unsqueeze(1),
            observer_phase.unsqueeze(1), guidance_hidden,
        )
        proposed_correction = output["phase_residual"][:, -1]
        phase_correction = torch.where(
            replan_mask.unsqueeze(-1), proposed_correction, phase_correction
        )
        corrected_phase = self._correct_phase(observer_phase, phase_correction)
        member_logits = output["member_logits"][:, :, -1]
        mean_logits = output["mean_logits"][:, -1]
        fused_logits = output["fused_logits"][:, -1]
        prior_proposed_mode = fused_logits.argmax(dim=-1)
        proposed_mode = prior_proposed_mode
        risk_neutral_mode = mean_logits.argmax(dim=-1)
        next_mode = torch.where(replan_mask, proposed_mode, input_mode)
        window = self.window_codebook.index_select(0, next_mode).to(imu)
        action = self._window_action(window, corrected_phase)
        neutral_window = self.window_codebook.index_select(0, risk_neutral_mode).to(imu)
        neutral_action = self._window_action(neutral_window, corrected_phase)

        phase = corrected_phase
        half = torch.deg2rad(self.window_codebook[:, 2].to(phase))
        active_gate = (
            (torch.einsum("bd,md->bm", phase, self.window_codebook[:, :2].to(phase))
             >= torch.cos(half).view(1, -1))
            & (half.view(1, -1) > 0.0)
        ).to(phase.dtype)
        member_probability = torch.softmax(member_logits, dim=-1)
        member_active = torch.einsum("ebm,bm->eb", member_probability, active_gate)
        epistemic = member_active.var(dim=0, unbiased=False)
        mean_probability = torch.softmax(mean_logits, dim=-1)
        aleatoric = -(
            mean_probability * torch.log(mean_probability.clamp_min(1e-7))
        ).sum(dim=-1) / math.log(float(mean_probability.shape[-1]))
        belief_uncertainty = (
            output["belief_epistemic_variance"][:, -1].mean(dim=-1)
            + output["belief_aleatoric_variance"][:, -1].mean(dim=-1)
        )
        adjustment = output["uncertainty_adjustment"][:, -1]
        adjustment_scalar = adjustment.square().mean(dim=-1).sqrt()
        return {
            "action": action, "base_action": neutral_action,
            "selected_mode": next_mode, "proposed_mode": proposed_mode,
            "prior_proposed_mode": prior_proposed_mode,
            "risk_neutral_mode": risk_neutral_mode,
            "selected_window": window, "control_state": next_mode,
            "summary_state": summary_state, "hidden": hidden,
            "guidance_hidden": output["hidden"], "replanned": replan_mask,
            "phase_state": phase_state,
            "phase_correction": phase_correction,
            "observer_phase": observer_phase,
            "estimated_phase": corrected_phase,
            "estimated_gyro_bias": estimated_gyro_bias,
            "epistemic": epistemic, "aleatoric": aleatoric,
            "belief_uncertainty": belief_uncertainty,
            "uncertainty_adjustment": adjustment_scalar,
            "uncertainty_changed_mode": proposed_mode != risk_neutral_mode,
            "decision_belief_mean": output["belief_mean"][:, -1],
            "decision_belief_sigma": output["belief_total_sigma"][:, -1],
        }
