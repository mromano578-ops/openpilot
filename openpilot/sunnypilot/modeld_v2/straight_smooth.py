"""
Straight Smoothing: takes the edge off steering wobble on straight, steady highway driving.

A first-order low-pass on the model's desired curvature, blended in only while the model is not
planning (or currently asking for) lateral acceleration. The blend weight drops to zero instantly when the
model's own predicted path (next ~1.5 s) or the current command asks for a curve, and rises back slowly,
so curves are not delayed. Off at low speed. Strength 0 returns the input unchanged.
"""
import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan

T_IDXS = np.array(ModelConstants.T_IDXS)
MAX_TAU = 0.45        # s, time constant at 100% strength (~0.35 Hz cutoff)
LOOKAHEAD_T = 1.5     # s, how far ahead of the model plan to look for a curve
DEMAND_FULL = 0.8     # m/s^2, lateral acceleration at which smoothing is fully released
SLOW_TAU = 1.0        # s, filter for the steady part of the current command
REGAIN_TAU = 1.0      # s, how slowly smoothing is brought back after a curve
SPEED_RANGE = (17.0, 22.0)  # m/s, smoothing fades in between these speeds (~38-49 mph)


class StraightSmoother:
  def __init__(self):
    self.y = None   # low-passed curvature, always tracking so blending in/out never jumps
    self.slow = None  # slowly filtered curvature, the steady part of the current command
    self.w = 0.0    # blend weight 0..1

  def reset(self) -> None:
    self.y = None
    self.slow = None
    self.w = 0.0

  def update(self, model_output: dict[str, np.ndarray], v_ego: float, curvature: float, strength: float,
             active: bool = True) -> float:
    # a smoothing nicety must never take steering down: any problem means pass the model's curvature through untouched
    try:
      return self._update(model_output, v_ego, curvature, strength, active)
    except Exception:
      self.reset()
      return curvature

  def _update(self, model_output: dict[str, np.ndarray], v_ego: float, curvature: float, strength: float,
              active: bool) -> float:
    if strength <= 0.0 or not np.isfinite(curvature):
      self.reset()
      return curvature
    if self.y is None:
      self.y = self.slow = curvature
    tau = MAX_TAU * min(strength, 1.0)
    self.y += (curvature - self.y) * DT_MDL / (tau + DT_MDL)

    self.slow += (curvature - self.slow) * DT_MDL / (SLOW_TAU + DT_MDL)
    # net curve the model plans over the next LOOKAHEAD_T: averaging cancels the wobble, keeps real curves
    yaw_rate = model_output['plan'][0, :, Plan.ORIENTATION_RATE][:, 2]
    if yaw_rate.shape[0] != T_IDXS.shape[0]:  # a model with a different plan layout: leave it alone
      self.reset()
      return curvature
    ahead = T_IDXS <= LOOKAHEAD_T
    demand = max(abs(self.slow) * v_ego ** 2, abs(float(np.mean(yaw_rate[ahead]))) * v_ego)
    w = float(np.clip(1.0 - demand / DEMAND_FULL, 0.0, 1.0))
    if not active:
      w = 0.0
    self.w = w if w < self.w else self.w + (w - self.w) * DT_MDL / (REGAIN_TAU + DT_MDL)
    w_eff = self.w * float(np.clip((v_ego - SPEED_RANGE[0]) / (SPEED_RANGE[1] - SPEED_RANGE[0]), 0.0, 1.0))
    return curvature + w_eff * (self.y - curvature)
