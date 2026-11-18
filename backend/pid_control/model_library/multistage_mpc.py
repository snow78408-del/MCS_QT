"""Actual do-mpc/CasADi branching MPC with a learned static Bayesian model.

Offline research only. Parameters can branch for two stages; controls sharing
an information node are constrained by do-mpc's nonanticipativity equations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from ...pump_hardware.invariants import STRICT_Q1_Q2_GAP_UL_MIN
from ...vision.plug_geometry import DEFAULT_END_CORRECTION_WIDTHS, effective_area_px2
from .change_detection import BayesianChangeDetector
from .learning_policy import state_learning_weights
from .neural_prior import GaussianBelief, NeuralPrior
from .offline_control import DOMAIN, ORIGIN, MeasuredWindow, probe_pool
from .online_learning import ResidualCUSUM
from .physical_features import PhysicalContext
from .research_tasks import anchor_for_context


@dataclass(frozen=True)
class TreeSettings:
    horizon: int = 8
    robust_horizon: int = 2
    maximum_iterations: int = 120
    tau_s: float = 35.
    delivery_tau_s: float = 15.
    detector: str = "bocpd"
    parameter_learning: bool = True
    reset_on_change: bool = True

    def __post_init__(self) -> None:
        if (type(self.horizon) is not int or not 3 <= self.horizon <= 12
                or type(self.robust_horizon) is not int or not 0 <= self.robust_horizon <= 2
                or type(self.maximum_iterations) is not int or not 10 <= self.maximum_iterations <= 500
                or self.detector not in {"bocpd", "cusum", "none"}
                or not all(math.isfinite(v) and v > 0 for v in (self.tau_s, self.delivery_tau_s))
                or type(self.parameter_learning) is not bool or type(self.reset_on_change) is not bool):
            raise ValueError("bounded offline scenario tree required")


def symbolic_features(prior: NeuralPrior, context: PhysicalContext, flow):
    import casadi as ca
    baseline = context.encode(ORIGIN, include_physics=prior.payload["include_physics"])
    if context.continuous_channel not in (None, 1):
        raise ValueError("neural feature convention requires continuous phase at channel1")
    values = [ca.DM(v) for v in baseline]
    values[0], values[1] = ca.log(flow[0] / ORIGIN[0]), ca.log(flow[1] / ORIGIN[1])
    for index in (7, 8):
        if baseline[index + 10]:
            values[index] += values[0] / 5.
    vector = ca.vertcat(*values)
    def network(x):
        return ca.tanh(ca.DM(prior.w2) @ ca.tanh(ca.DM(prior.w1) @ x + ca.DM(prior.b1)) + ca.DM(prior.b2))
    return network(vector) - network(ca.DM(baseline))


class MultistageMPC:
    def __init__(self, prior: NeuralPrior, context: PhysicalContext, *, baseline_um: float = 75.,
                 belief: GaussianBelief | None = None, settings: TreeSettings | None = None,
                 future_target: tuple[float, float] | None = None) -> None:
        import casadi as ca
        import do_mpc
        self.settings = settings or TreeSettings()
        if not math.isfinite(baseline_um) or baseline_um <= 0:
            raise ValueError("positive measured baseline required")
        if future_target is not None and (len(future_target) != 2 or not all(math.isfinite(v) and v > 0 for v in future_target)):
            raise ValueError("finite declared future target required")
        self.prior, self.context = prior, context
        self.belief = belief or prior.belief()
        if len(self.belief.mean) != len(prior.mean):
            raise ValueError("posterior does not match neural feature dimension")
        self.anchor = anchor_for_context(context)
        self.baseline, self.future_target = baseline_um, future_target
        self.current = np.asarray(ORIGIN, float)
        self.state = np.r_[0., ORIGIN, ORIGIN, ORIGIN, 0.]
        self.feature_state = np.zeros_like(prior.mean)
        self.bias = self.transient = 0.
        self.last_observation_end = 60.
        self._committed_at = None
        self.observation_valid = True
        self.last_state_allocation = dict(bias=0., transient=0.)
        self.events: list[dict] = []
        self.segments: list[dict] = []
        self.detector = BayesianChangeDetector() if self.settings.detector == "bocpd" else ResidualCUSUM()
        self._target, self._now = baseline_um, 60.
        self._last_transition = None
        model = do_mpc.model.Model("discrete")
        x = model.set_variable("_x", "state", (8, 1))
        u = model.set_variable("_u", "flow", (2, 1))
        p = model.set_variable("_p", "latent", (len(prior.mean) + 2, 1))
        target = model.set_variable("_tvp", "target")
        bias = model.set_variable("_tvp", "bias")
        delivered = x[1:3] + (1 - math.exp(-10. / self.settings.delivery_tau_s)) * (x[3:5] - x[1:3])
        phi = symbolic_features(prior, context, delivered)
        a = ca.exp(-10. / p[-2])
        next_z = a * x[0] + (1 - a) * ca.dot(phi, p[:-2])
        change = ca.sumsqr((u - x[5:7]) / 6.)
        restart_jump = p[-1] * (1 - ca.exp(-change / .05))
        next_restart = math.exp(-10. / 40.) * (x[7] + restart_jump)
        next_x = ca.vertcat(next_z, delivered, x[5:7], u, next_restart)
        area = effective_area_px2(self.anchor.depth_um, self.anchor.width_um)
        cap = DEFAULT_END_CORRECTION_WIDTHS * self.anchor.width_um
        length = self.anchor.length_px * self.anchor.axial_um_per_px
        def diameter(z):
            filled = length * ca.exp(z) - cap
            return (6 * area * ca.fmax(filled, 1e-6) / math.pi) ** (1. / 3.)
        output = .5 * (diameter(x[0]) + diameter(next_z) + x[7] + restart_jump + next_restart)
        output += baseline_um - 75. + bias
        model.set_rhs("state", next_x)
        model.set_expression("period_mean_um", output)
        model.set_expression("cost", ca.fmax(ca.fabs(output - target) - .5, 0.) ** 2)
        terminal_output = diameter(x[0]) + x[7] + baseline_um - 75. + bias
        model.set_expression("terminal_cost", ca.fmax(ca.fabs(terminal_output - target) - .5, 0.) ** 2)
        self._next = ca.Function("offline_neural_transition", [x, u, p, bias], [next_x, output, phi, restart_jump])
        model.setup()
        mpc = do_mpc.controller.MPC(model)
        mpc.settings.n_horizon = self.settings.horizon
        mpc.settings.n_robust = self.settings.robust_horizon
        mpc.settings.open_loop = False
        mpc.settings.t_step = 10.
        mpc.settings.store_full_solution = True
        mpc.settings.nlpsol_opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes",
                                    "ipopt.max_iter": self.settings.maximum_iterations, "ipopt.tol": 1e-6}
        mpc.set_objective(mterm=model.aux["terminal_cost"], lterm=model.aux["cost"])
        mpc.set_rterm(flow=.1 / 36.)
        mpc.bounds["lower", "_u", "flow"] = np.array([50., 20.])
        mpc.bounds["upper", "_u", "flow"] = np.array([70., 25.])
        self._z_lower = max(-.4, math.log((cap + 1e-3) / length) + 1e-3)
        mpc.bounds["lower", "_x", "state"] = np.r_[self._z_lower, 50., 20., 50., 20., 50., 20., -10.]
        mpc.bounds["upper", "_x", "state"] = np.r_[.4, 70., 25., 70., 25., 70., 25., 10.]
        mpc.set_nl_cons("step_upper", u - x[5:7], ub=np.ones((2, 1)) * 6.)
        mpc.set_nl_cons("step_lower", x[5:7] - u, ub=np.ones((2, 1)) * 6.)
        mpc.set_nl_cons("flow_gap", u[1] - u[0] + STRICT_Q1_Q2_GAP_UL_MIN, ub=0.)
        mpc.set_nl_cons("total", ca.sum1(u), ub=95.)
        template = mpc.get_tvp_template()
        def tvp_fun(_):
            for i in range(self.settings.horizon + 1):
                goal = (self.future_target[1] if self.future_target is not None
                        and self._now + i * 10 >= self.future_target[0] else self._target)
                template["_tvp", i, "target"] = goal
                template["_tvp", i, "bias"] = self.bias + self.transient * math.exp(-i * 10 / 60.)
            return template
        mpc.set_tvp_fun(tvp_fun)
        combinations = 3 if self.settings.robust_horizon else 1
        p_template = mpc.get_p_template(combinations)
        def p_fun(_):
            for i, values in enumerate(self.parameter_scenarios()):
                p_template["_p", i] = values
            return p_template
        mpc.set_p_fun(p_fun)
        mpc.setup()
        mpc.x0, mpc.u0 = self.state, self.current
        mpc.set_initial_guess()
        self.mpc = mpc

    def parameter_scenarios(self) -> list[np.ndarray]:
        mean, covariance = self.belief.mean, self.belief.covariance
        nominal = np.r_[mean, self.settings.tau_s, -.2]
        if not self.settings.robust_horizon:
            return [nominal]
        phi = np.asarray([self.prior.at(self.context, q) for q in probe_pool()])
        variances = np.einsum("ni,ij,nj->n", phi, covariance, phi)
        x = phi[int(np.argmax(variances))]
        direction = covariance @ x / math.sqrt(max(float(x @ covariance @ x), 1e-12))
        # Only the declared selected scenarios are robustified; this truncation
        # is reported and is not a confidence ellipsoid or full covariance cover.
        spread = float(np.max(abs(phi @ direction)))
        if spread > .15:
            direction *= .15 / spread
        return [nominal, np.r_[mean + direction, self.settings.tau_s * .7, -.5],
                np.r_[mean - direction, self.settings.tau_s * 1.4, .5]]

    def propose(self, now: float, target_um: float) -> dict:
        if now != self.last_observation_end or not math.isfinite(target_um) or target_um <= 0:
            raise ValueError("decision must follow latest completed observation")
        if not self.observation_valid:
            return dict(flow=self.current.tolist(), held_for_missing=True, solve_ms=0., solver_success=True)
        self._target, self._now = target_um, now
        started = time.perf_counter()
        try:
            raw = np.asarray(self.mpc.make_step(self.state[:, None])).reshape(2)
        except RuntimeError as error:
            # Native NLP errors remain visible in the research record. No
            # purported successful solution or latent plant truth is substituted.
            elapsed = (time.perf_counter() - started) * 1000
            self.events.append(dict(at_s=now, kind="solver_failure_hold", status=str(error)))
            return dict(flow=self.current.tolist(), held_for_missing=False, solve_ms=elapsed,
                        solver_success=False, solver_status=str(error), leaf_scenarios=0,
                        root_action_spread=None, scenario_actions=[], robust_horizon=self.settings.robust_horizon)
        elapsed = (time.perf_counter() - started) * 1000
        success = bool(self.mpc.solver_stats["success"])
        status = str(self.mpc.solver_stats.get("return_status", "unknown"))
        if not success or not np.isfinite(raw).all():
            self.events.append(dict(at_s=now, kind="solver_failure_hold", status=status))
            flow = self.current.copy()
        else:
            flow = np.round(DOMAIN.next_step(self.current, raw), 1)
            if not DOMAIN.contains(flow) or np.max(abs(flow - self.current)) > 6. + 1e-8:
                raise ValueError("encoded tree action violates declared constraints")
        actions = np.asarray(self.mpc.data.prediction(("_u", "flow")))
        root_spread = float(np.max(np.ptp(actions[:, 0, :], axis=-1)))
        if root_spread > 1e-5:
            raise ValueError("scenario tree violated first-action nonanticipativity")
        return dict(flow=flow.tolist(), unencoded_flow=raw.tolist(), held_for_missing=False, solve_ms=elapsed,
                    solver_success=success, solver_status=status, root_action_spread=root_spread,
                    scenario_actions=actions.tolist(), leaf_scenarios=actions.shape[-1],
                    robust_horizon=self.settings.robust_horizon, uncertainty_coverage_calibrated=False)

    def commit(self, stamp_s: float, flow) -> None:
        q = np.asarray(flow, float)
        if (stamp_s != self.last_observation_end or self._committed_at == stamp_s or not DOMAIN.contains(q)
                or np.max(abs(q - self.current)) > 6. + 1e-8):
            raise ValueError("fresh bounded encoded tree commit required")
        next_x, predicted, phi, jump = self._next(self.state, q, self.parameter_scenarios()[0], 0.)
        a = math.exp(-10. / self.settings.tau_s)
        next_features = a * self.feature_state + (1 - a) * np.asarray(phi).ravel()
        period_features = (self.feature_state + next_features) / 2
        self._last_transition = dict(state=np.asarray(next_x).ravel(), prediction=float(predicted),
                                     feature=period_features, next_feature=next_features,
                                     restart=float((self.state[7] + float(jump) + float(next_x[7])) / 2))
        self.current, self._committed_at = q.copy(), stamp_s

    def observe(self, observation: MeasuredWindow) -> None:
        if (not isinstance(observation, MeasuredWindow) or observation.start_s != self.last_observation_end
                or observation.end_s - observation.start_s != 10. or self._last_transition is None):
            raise ValueError("one committed contiguous measured window required")
        transition = self._last_transition
        self.state = transition["state"]
        self.feature_state = transition["next_feature"]
        self._last_transition = None
        self.last_observation_end = observation.end_s
        self.observation_valid = observation.mean_um is not None
        decay = math.exp(-10. / 60.)
        if observation.mean_um is None:
            self.transient *= decay
            self.last_state_allocation = dict(bias=0., transient=0., reason="measurement_unavailable")
            self.detector.observe(0., 1., missing=True)
            return
        innovation = observation.mean_um - transition["prediction"] - self.bias - self.transient
        steady_phi = self.prior.at(self.context, self.current)
        static_log = float(steady_phi @ self.belief.mean)
        unfinished = abs(static_log - self.state[0]) * 30.
        _, variance = self.belief.predict(transition["feature"])
        scale = math.sqrt(.25 ** 2 + 30. ** 2 * float(variance) + unfinished ** 2)
        alarm = self.detector.observe(innovation, scale) if self.settings.detector != "none" else False
        if alarm:
            self.events.append(dict(at_s=observation.end_s, kind="unexplained_response_change", detector=self.settings.detector))
            if self.settings.reset_on_change:
                self.segments.append(dict(end_s=observation.end_s, posterior=self.belief.evidence))
                self.belief = self.prior.belief()
        allocation = state_learning_weights(unfinished, .25)
        self.last_state_allocation = allocation
        clipped = float(np.clip(innovation, -1., 1.))
        self.bias = float(np.clip(self.bias + .25 * allocation["bias"] * clipped, -5., 5.))
        self.transient = float(np.clip(self.transient * decay + .25 * allocation["transient"] * clipped, -5., 5.))
        corrected = observation.mean_um - transition["restart"] - self.bias - self.transient - self.baseline + 75.
        if self.settings.parameter_learning and not alarm and 40. < corrected < 110.:
            label = math.log(self.anchor.length_for_target(corrected) / self.anchor.length_px)
            self.belief.observe(transition["feature"], label, weight=1. / 6.)

    @property
    def evidence(self) -> dict:
        return dict(posterior=self.belief.evidence, changes=self.events, segments=self.segments,
                    detector=self.settings.detector, physical_context=self.context.fingerprint,
                    prior=self.prior.fingerprint, control_authorized=False)
