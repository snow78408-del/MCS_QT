"""Independent synthetic plant and bounded, move-blocked scenario MPC experiments.

No hardware adapter is imported. Geometry and dynamics here are benchmark
assumptions, not a calibration of the user's chip or actual delivery chain.
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import asdict, dataclass
import math
import time

import numpy as np

from ...optimization.wide_range import FlowDomain
from ...vision.plug_geometry import effective_area_px2, DEFAULT_END_CORRECTION_WIDTHS
from ..historical_adapter import MeasurementAnchor, flow_features
from .online_learning import CoefficientPosterior, LearningSettings, RegularizedScale, ResidualCUSUM
from .change_detection import BayesianChangeDetector


ORIGIN = (60., 22.)
DOMAIN = FlowDomain(50., 70., 20., 25., 95., 6.)


def synthetic_anchor(diameter_um: float = 75.0, flows=ORIGIN) -> MeasurementAnchor:
    prototype = MeasurementAnchor(*flows, 100., 1.5, 50., 50., "synthetic-offline-v1", "declared simulation geometry")
    return MeasurementAnchor(*flows, prototype.length_for_target(diameter_um), 1.5, 50., 50.,
                             prototype.measurement_domain, prototype.source)


def diameters_from_log_length(values, anchor: MeasurementAnchor) -> np.ndarray:
    values = np.asarray(values, float)
    if not np.isfinite(values).all() or np.any(abs(values) > 20):
        raise ValueError("finite bounded synthetic log-length prediction required")
    length = anchor.length_px * anchor.axial_um_per_px * np.exp(values)
    filled = length - DEFAULT_END_CORRECTION_WIDTHS * anchor.width_um
    if np.any(filled <= 0):
        raise ValueError("synthetic forecast has insufficient filled volume")
    return np.cbrt(6 * effective_area_px2(anchor.depth_um, anchor.width_um) * filled / np.pi)


@dataclass(frozen=True)
class Surrogate:
    coefficients: tuple[float, ...]
    tau_s: float
    delay_s: float
    restart_um: float
    restart_tau_s: float = 40.

    def __post_init__(self) -> None:
        if (len(self.coefficients) != 5 or not all(math.isfinite(v) for v in self.coefficients)
                or not math.isfinite(self.tau_s) or self.tau_s <= 0
                or not math.isfinite(self.delay_s) or self.delay_s < 0
                or not math.isfinite(self.restart_um) or not math.isfinite(self.restart_tau_s)
                or self.restart_tau_s <= 0):
            raise ValueError("finite synthetic coefficients and admissible time constants required")


def initial_surrogates() -> list[Surrogate]:
    return [Surrogate((-.45, .15, .03, .02, -.02), 18., 0., -.8),
            Surrogate((-.5, .25, .04, .05, -.03), 35., 10., 0.),
            Surrogate((-.6, .1, .01, -.02, .02), 65., 20., .5)]


@dataclass(frozen=True)
class SimulationCase:
    name: str
    split: str
    tau_first_s: tuple[float, float] = (8., 14.)
    tau_second_s: tuple[float, float] = (18., 28.)
    transport_delay_s: float = 10.
    q1_gain: float = -.12
    q2_gain: float = .45
    curvature: float = .004
    hysteresis_um: float = 0.
    restart_um: float = -.5
    restart_tau_s: float = 35.
    drift_um_per_s: float = 0.
    switch_at_s: float | None = None
    switched_q2_gain: float = .45
    missing_period_ends_s: tuple[int, ...] = ()
    restart_rebound_um: float = 0.
    restart_rebound_tau_s: float = 70.
    reference_diameter_um: float = 75.
    nonlinear_shape_um: float = 0.

    def __post_init__(self) -> None:
        positive = (*self.tau_first_s, *self.tau_second_s, self.restart_tau_s,self.restart_rebound_tau_s,
                    self.reference_diameter_um)
        other = (self.transport_delay_s, self.q1_gain, self.q2_gain, self.curvature,
                 self.hysteresis_um, self.restart_um, self.drift_um_per_s, self.switched_q2_gain,self.restart_rebound_um,
                 self.nonlinear_shape_um)
        if (not self.name or self.split not in {"development", "verification"}
                or len(self.tau_first_s) != 2 or len(self.tau_second_s) != 2
                or not all(math.isfinite(v) and v > 0 for v in positive)
                or not all(math.isfinite(v) for v in other) or not 0 <= self.transport_delay_s <= 60
                or any(type(t) is not int or t <= 0 or t % 10 for t in self.missing_period_ends_s)
                or self.switch_at_s is not None and (not math.isfinite(self.switch_at_s) or self.switch_at_s < 0)):
            raise ValueError("finite declared synthetic world required")


def declared_cases() -> list[SimulationCase]:
    return [SimulationCase("two_lag", "development"),
            SimulationCase("slow_delivery", "development", tau_second_s=(45., 60.), transport_delay_s=20.),
            SimulationCase("persistent_drift", "development", drift_um_per_s=.006),
            SimulationCase("hysteresis", "verification", hysteresis_um=.8, curvature=.01),
            SimulationCase("positive_restart", "verification", restart_um=1.2, restart_tau_s=55.),
            SimulationCase("response_switch_dropout", "verification", switch_at_s=180., switched_q2_gain=-.25,
                           missing_period_ends_s=(140, 150))]


@dataclass(frozen=True)
class MeasuredWindow:
    start_s: float
    end_s: float
    mean_um: float | None

    def __post_init__(self) -> None:
        if (not math.isfinite(self.start_s) or not math.isfinite(self.end_s) or self.start_s >= self.end_s
                or self.mean_um is not None and (not math.isfinite(self.mean_um) or self.mean_um <= 0)):
            raise ValueError("ordered finite measured window required")


@dataclass(frozen=True)
class SyntheticObservation:
    start_s: float
    end_s: float
    mean_um: float | None
    true_mean_um: float
    last_true_um: float
    last_measured_um: float | None
    commanded_volume_ul: tuple[float, float]

    def controller_view(self) -> MeasuredWindow:
        return MeasuredWindow(self.start_s, self.end_s, self.mean_um)


class TwoLagPlant:
    """Actuator cascade, nonlinear breakup, hysteresis, restart and measurement layers.

    The plant never calls the surrogate's basis or step-response equations.
    Integration uses a virtual one-second clock and exact lag substeps.
    """

    def __init__(self, case: SimulationCase, seed: int, domain: FlowDomain = DOMAIN,
                 *, noise_seed: int | None = None, initial_flow=ORIGIN) -> None:
        self._case = copy.deepcopy(case)
        parameters = np.random.default_rng(seed)
        self._lag_scale = parameters.uniform(.9, 1.1, size=2)
        self._gain_scale = parameters.uniform(.9, 1.1, size=2)
        self._rng = np.random.default_rng(seed + 100000 if noise_seed is None else noise_seed)
        self.domain = domain
        self.time_s = 0.
        if not domain.contains(initial_flow):
            raise ValueError("initial synthetic flow must lie in the declared domain")
        self.command = np.asarray(initial_flow, float).copy()
        self._first = self.command.copy()
        self._second = self.command.copy()
        self._hysteresis = math.tanh((self.command[0] - ORIGIN[0]) / 3.)
        self._commands = deque([(0., self.command.copy())])
        self._restarts: deque[float] = deque()
        self._last_true = self._equilibrium(self.command, 0., self._hysteresis)

    def commit(self, flow) -> None:
        flow = np.asarray(flow, float)
        if (not self.domain.contains(flow) or np.max(abs(flow - self.command)) > self.domain.max_step + 1e-8
                or len(self._commands) >= 128):
            raise ValueError("synthetic command violates declared flow/step/history bounds")
        if np.max(abs(flow - self.command)) > 1e-8:
            self._commands.append((self.time_s, flow.copy()))
            self._restarts.append(self.time_s)
            self.command = flow.copy()

    def _equilibrium(self, flow, at_s: float, hysteresis: float) -> float:
        # Raw-flow polynomial and a memory state deliberately differ from the
        # predictor's log ratio/total basis and single response time constant.
        x, y = np.asarray(flow) - ORIGIN
        case = self._case
        gain2 = (case.switched_q2_gain if case.switch_at_s is not None and at_s >= case.switch_at_s else case.q2_gain)
        return float(case.reference_diameter_um + self._gain_scale[0] * case.q1_gain * x + self._gain_scale[1] * gain2 * y
                     + case.curvature * x * x - .018 * x * y + case.hysteresis_um * hysteresis
                     + case.nonlinear_shape_um * math.sin(x / 5.) * math.cos(y / 2.)
                     + case.drift_um_per_s * max(at_s - 120., 0.))

    def scoring_equilibrium(self, flow) -> float:
        """Oracle used ONLY after acquisition for scoring static learning curves."""
        return self._equilibrium(flow, 0., 0.)

    def advance(self, duration_s: int = 10) -> SyntheticObservation:
        if type(duration_s) is not int or not 1 <= duration_s <= 300:
            raise ValueError("bounded positive whole-second virtual duration required")
        start = self.time_s
        true, measured = [], []
        for _ in range(duration_s):
            end = self.time_s + 1.
            delayed = end - self._case.transport_delay_s
            while len(self._commands) > 1 and self._commands[1][0] <= delayed:
                self._commands.popleft()
            request = self._commands[0][1]
            first_decay = np.exp(-1. / (np.asarray(self._case.tau_first_s) * self._lag_scale))
            second_decay = np.exp(-1. / (np.asarray(self._case.tau_second_s) * self._lag_scale))
            self._first = request + (self._first - request) * first_decay
            self._second = self._first + (self._second - self._first) * second_decay
            self._hysteresis += (math.tanh((self._second[0] - ORIGIN[0]) / 3.) - self._hysteresis) * (1 - math.exp(-1 / 45.))
            while self._restarts and end - self._restarts[0] > 600:
                self._restarts.popleft()
            pulse = sum(self._case.restart_um * math.exp(-(end - t) / self._case.restart_tau_s)
                +self._case.restart_rebound_um*math.exp(-(end-t)/self._case.restart_rebound_tau_s)
                for t in self._restarts)
            value = self._equilibrium(self._second, end, self._hysteresis) + pulse
            if not math.isfinite(value) or value <= 0:
                raise ValueError("invalid synthetic plant output")
            true.append(value)
            measured.append(value + .08 * math.sin(end / 7.) + float(self._rng.normal(0., .08)))
            self.time_s = end
        self._last_true = true[-1]
        missing = int(self.time_s) in self._case.missing_period_ends_s
        return SyntheticObservation(start, self.time_s, None if missing else float(np.mean(measured)),
                                    float(np.mean(true)), true[-1], None if missing else measured[-1],
                                    tuple(self.command * duration_s / 60.))


def probe_pool(domain: FlowDomain = DOMAIN) -> np.ndarray:
    return np.asarray([(a, b) for a in (54., 57., 60., 63., 66.) for b in (20., 21., 22., 23.5, 25.)
                       if domain.contains((a, b)) and 1e-8 < max(abs(a - ORIGIN[0]), abs(b - ORIGIN[1])) <= domain.max_step])


def select_probe(bank: list[Surrogate], posteriors: list[CoefficientPosterior], used: list,
                 strategy: str, domain: FlowDomain = DOMAIN) -> tuple[float, float]:
    if strategy not in {"information", "space_filling"} or not bank or len(bank) != len(posteriors):
        raise ValueError("compatible model bank and declared probe strategy required")
    pool = [q for q in probe_pool(domain) if not any(np.allclose(q, u, rtol=0., atol=1e-8) for u in used)]
    if not pool:
        raise ValueError("synthetic probe pool exhausted")
    reference = flow_features(ORIGIN, True)
    scores = []
    for q in pool:
        x = flow_features(q, True) - reference
        means, information = [], []
        for posterior in posteriors:
            mean, variance = posterior.forecast(x)
            means.append(float(mean))
            information.append(math.log1p(float(variance) / posterior.settings.observation_std_log ** 2))
        if strategy == "information":
            # Declared proxy cost: 120s probe + 60s baseline/reset allowance.
            cost = 1. + (120 * float(np.sum(q)) + 60 * sum(ORIGIN)) / (180 * sum(ORIGIN))
            score = (float(np.mean(information)) + float(np.var(means))) / cost
        else:
            previous = [ORIGIN, *used]
            score = min(float(np.linalg.norm(domain.normalize(q) - domain.normalize(u))) for u in previous)
        scores.append(score)
    return tuple(float(v) for v in pool[int(np.argmax(scores))])


def collect_probes(case: SimulationCase, seed: int, *, count: int = 8, strategy: str = "information",
                   settings: LearningSettings | None = None) -> list[dict]:
    if type(count) is not int or not 0 <= count <= 8:
        raise ValueError("at most eight declared synthetic probes required")
    bank = initial_surrogates()
    posteriors = [CoefficientPosterior(m.coefficients, settings) for m in bank]
    used, curves = [], []
    for index in range(count):
        node = select_probe(bank, posteriors, used, strategy)
        curve = simulate_probe(case, seed, index, node)
        curves.append(curve)
        used.append(node)
        update_posteriors(bank, posteriors, [curve])
    return curves


def simulate_probe(case: SimulationCase, seed: int, index: int, node, *, noise_seed: int | None = None) -> dict:
    if (type(index) is not int or not 0 <= index < 8 or not DOMAIN.contains(node)
            or np.max(abs(np.asarray(node) - ORIGIN)) > DOMAIN.max_step + 1e-8):
        raise ValueError("bounded synthetic diagnostic node required")
    noise = seed + 1000 + index if noise_seed is None else noise_seed
    plant = TwoLagPlant(case, seed, noise_seed=noise)
    plant.commit(node)
    anchor = synthetic_anchor()
    times = (10, 30, 60, 120)
    values, previous = [], 0
    for elapsed in times:
        observation = plant.advance(elapsed - previous)
        values.append(None if observation.last_measured_um is None else math.log(
            anchor.length_for_target(observation.last_measured_um) / anchor.length_px))
        previous = elapsed
    return dict(q_after=list(node), times_s=list(times), log_lengths=values,
                source_kind="synthetic_only", source_id=f"{case.name}/{seed}/{noise}/{index}",
                reset_assumption="fresh origin before each independent probe",
                declared_cost_ul=float((120 * sum(node) + 60 * sum(ORIGIN)) / 60.))


def update_posteriors(bank: list[Surrogate], posteriors: list[CoefficientPosterior], curves: list[dict]) -> None:
    for curve in curves:
        delta = flow_features(curve["q_after"], True) - flow_features(ORIGIN, True)
        for model, posterior in zip(bank, posteriors):
            for elapsed, observed in zip(curve["times_s"], curve["log_lengths"]):
                if observed is None:
                    continue
                k = -math.expm1(-max(elapsed - model.delay_s, 0.) / model.tau_s)
                posterior.observe(k * delta, observed, curve_slots=len(curve["times_s"]))


def calibrated_bank(curves: list[dict], method: str, settings: LearningSettings | None = None) -> tuple[list[Surrogate], list[CoefficientPosterior]]:
    """Freeze one calibration method; posterior evidence belongs only to Bayesian mode."""
    if method not in {"none", "scalar", "bayesian"}:
        raise ValueError("declared synthetic calibration method required")
    bank = initial_surrogates()
    posteriors = [CoefficientPosterior(m.coefficients, settings) for m in bank]
    if method == "bayesian":
        update_posteriors(bank, posteriors, curves)
    if method == "bayesian":
        coefs = [p.mean for p in posteriors]
    elif method == "scalar":
        coefs = []
        for model in bank:
            scale = RegularizedScale((settings or LearningSettings()).scalar_regularization)
            for curve in curves:
                delta = flow_features(curve["q_after"], True) - flow_features(ORIGIN, True)
                for elapsed, observed in zip(curve["times_s"], curve["log_lengths"]):
                    if observed is None:
                        continue
                    k = -math.expm1(-max(elapsed - model.delay_s, 0.) / model.tau_s)
                    scale.observe(float(k * delta @ model.coefficients), observed)
            coefs.append(np.asarray(model.coefficients) * scale.scale)
    else:
        coefs = [m.coefficients for m in bank]
    result = [Surrogate(tuple(c), m.tau_s, m.delay_s, m.restart_um, m.restart_tau_s) for m, c in zip(bank, coefs)]
    return result, posteriors


class ScenarioMPC:
    """Move-blocked MPC: enumerate a common first move, then hold for the horizon.

    All compared modes use the same optimizer/candidates and committed history.
    This is an offline research baseline, not the production controller.
    """

    def __init__(self, bank: list[Surrogate], *, mode: str, baseline_um: float = 75.,
                 regime_aware: bool = False, domain: FlowDomain = DOMAIN, horizon: int = 8,
                 learning_gates: bool = False, change_detector: str = "cusum") -> None:
        if (not bank or mode not in {"single", "expected", "worst"} or not math.isfinite(baseline_um)
                or baseline_um <= 0 or type(horizon) is not int or not 2 <= horizon <= 20
                or type(regime_aware) is not bool or type(learning_gates) is not bool
                or change_detector not in {"cusum", "bocpd"} or not domain.contains(ORIGIN)):
            raise ValueError("bounded synthetic MPC configuration required")
        self.bank = copy.deepcopy(bank)
        self.mode = mode
        self.regime_aware = regime_aware
        self.learning_gates = learning_gates
        self.change_detector = change_detector
        self.domain = domain
        self.horizon = horizon
        self.anchor = synthetic_anchor()
        self.baseline = baseline_um
        self.current = np.asarray(ORIGIN, float)
        self.history = [(60., self.current.copy())]
        self.bias = np.zeros(len(bank))
        self.transient = np.zeros(len(bank))
        self.transient_tau_s = max(60., max(m.tau_s for m in bank))
        self.last_state_allocation = dict(bias=1., transient=0.)
        self.weights = np.full(len(bank), 1. / len(bank))
        self.detector = BayesianChangeDetector() if change_detector == "bocpd" else ResidualCUSUM()
        self.events: list[dict] = []
        self.last_observation_end = 60.
        self.observation_valid = True
        self._committed_at: float | None = None

    def _predictions(self, now: float, candidates: np.ndarray, *, observation: bool = False) -> np.ndarray:
        # Three-point quadrature of the same output definition as period means.
        nodes, weights = np.polynomial.legendre.leggauss(3)
        ends = np.array([now]) if observation else now + 10. * np.arange(1, self.horizon + 1)
        samples = ends[:, None] - 5. + 5. * nodes
        result = []
        reference = flow_features(ORIGIN, True)
        current_features = flow_features(self.current, True)
        candidate_delta = np.asarray([flow_features(q, True) - current_features for q in candidates])
        for model in self.bank:
            log_free = np.zeros_like(samples)
            restart = np.zeros_like(samples)
            for before, after in zip(self.history, self.history[1:]):
                stamp, q = after
                age = samples - stamp
                k = -np.expm1(-np.maximum(age - model.delay_s, 0.) / model.tau_s)
                delta = flow_features(q, True) - flow_features(before[1], True)
                log_free += float(delta @ model.coefficients) * k
                restart += np.where(age >= 0, model.restart_um * np.exp(-np.maximum(age, 0.) / model.restart_tau_s), 0.)
            # Baseline features cancel exactly; retain an explicit check so a
            # future change cannot accidentally introduce an absolute offset.
            if not np.allclose(flow_features(self.history[0][1], True), reference):
                raise ValueError("synthetic baseline history changed")
            if observation:
                values = diameters_from_log_length(log_free, self.anchor)[None, :, :] + restart
                values = np.repeat(values, len(candidates), axis=0)
            else:
                age = samples - now
                k = -np.expm1(-np.maximum(age - model.delay_s, 0.) / model.tau_s)
                log_values = log_free[None, :, :] + (candidate_delta @ model.coefficients)[:, None, None] * k
                changed = np.max(abs(candidates - self.current), axis=1) > 1e-8
                prospective = changed[:, None, None] * model.restart_um * np.exp(-age / model.restart_tau_s)
                values = diameters_from_log_length(log_values, self.anchor) + restart[None, :, :] + prospective
            result.append(np.sum(values * weights, axis=-1) / 2 + self.baseline - 75.)
        return np.asarray(result)

    def propose(self, now: float, target_um: float) -> dict:
        if (not math.isfinite(now) or now != self.last_observation_end or not math.isfinite(target_um) or target_um <= 0):
            raise ValueError("decision must follow the latest completed synthetic window")
        if not self.observation_valid:
            return dict(flow=self.current.tolist(), held_for_missing=True, solve_ms=0., candidate_count=1)
        start = time.perf_counter()
        goals = [self.current, *[(a, b) for a in np.linspace(50, 70, 7) for b in np.linspace(20, 25, 5)
                                if self.domain.contains((a, b))]]
        candidates = np.unique(np.round([self.domain.next_step(self.current, q) for q in goals], 1), axis=0)
        candidates = np.asarray([q for q in candidates if self.domain.contains(q)
                                 and np.max(abs(q - self.current)) <= self.domain.max_step + 1e-8])
        if not len(candidates):
            raise ValueError("no feasible encoded synthetic MPC candidate")
        predictions = self._predictions(now, candidates) + self.bias[:, None, None]
        if self.learning_gates:
            starts = 10. * np.arange(self.horizon)
            factor = self.transient_tau_s / 10. * (np.exp(-starts / self.transient_tau_s)
                                                   - np.exp(-(starts + 10.) / self.transient_tau_s))
            predictions += self.transient[:, None, None] * factor[None, None, :]
        error = np.maximum(abs(predictions - target_um) - .5, 0.)
        costs = np.mean(error ** 2, axis=2)
        if self.mode == "single":
            cost = costs[len(self.bank) // 2]
        elif self.mode == "expected":
            cost = self.weights @ costs
        else:
            cost = np.max(costs, axis=0)
        cost += .1 * np.sum(((candidates - self.current) / self.domain.max_step) ** 2, axis=1)
        chosen = int(np.argmin(cost))
        return dict(flow=candidates[chosen].tolist(), predicted_scenarios_um=predictions[:, chosen].tolist(),
                    objective=float(cost[chosen]), solve_ms=(time.perf_counter() - start) * 1000,
                    candidate_count=len(candidates), held_for_missing=False)

    def commit(self, stamp_s: float, flow) -> None:
        flow = np.asarray(flow, float)
        if (stamp_s != self.last_observation_end or not self.domain.contains(flow)
                or np.max(abs(flow - self.current)) > self.domain.max_step + 1e-8
                or self._committed_at == stamp_s or len(self.history) >= 128):
            raise ValueError("invalid bounded synthetic commit")
        self._committed_at = stamp_s
        if np.max(abs(flow - self.current)) > 1e-8:
            self.history.append((stamp_s, flow.copy()))
            self.current = flow.copy()

    def observe(self, observation: MeasuredWindow) -> None:
        if (not isinstance(observation, MeasuredWindow) or observation.start_s != self.last_observation_end
                or observation.end_s - observation.start_s != 10.):
            raise ValueError("one fresh contiguous ten-second synthetic observation required")
        self.last_observation_end = observation.end_s
        self.observation_valid = observation.mean_um is not None
        if observation.mean_um is None:
            if self.learning_gates:
                self.transient *= math.exp(-10. / self.transient_tau_s)
                self.last_state_allocation = dict(bias=0., transient=0., reason="measurement_unavailable")
            self.detector.observe(0., 1., missing=True)
            return
        prediction = self._predictions(observation.end_s, self.current[None, :], observation=True)[:, 0, 0]
        innovations = observation.mean_um - prediction - self.bias
        normalization = math.sqrt(.25 ** 2 + float(np.var(prediction)))
        if self.learning_gates:
            decay = math.exp(-10. / self.transient_tau_s)
            innovations -= self.transient * self.transient_tau_s / 10. * (1. - decay)
            delta = flow_features(self.current, True) - flow_features(ORIGIN, True)
            steady = diameters_from_log_length([delta @ m.coefficients for m in self.bank], self.anchor) + self.baseline - 75.
            unfinished = float(np.max(abs(steady - prediction)))
            normalization = math.sqrt(normalization ** 2 + unfinished ** 2)
        alarm = self.detector.observe(float(self.weights @ innovations), normalization)
        if alarm:
            self.events.append(dict(at_s=observation.end_s, kind="unexplained_response_change", detector=self.change_detector))
        if self.learning_gates:
            from .learning_policy import state_learning_weights
            allocation = state_learning_weights(unfinished, .25)
            self.last_state_allocation = allocation
            clipped = np.clip(innovations, -1., 1.)
            self.bias += .25 * allocation["bias"] * clipped
            self.transient = self.transient * decay + .25 * allocation["transient"] * clipped
            self.transient = np.clip(self.transient, -5., 5.)
            if alarm and self.regime_aware:
                self.weights[:] = 1. / len(self.bank)
        elif alarm and self.regime_aware:
            self.weights[:] = 1. / len(self.bank)
            self.bias += np.clip(innovations, -.5, .5)
        else:
            self.bias += .25 * np.clip(innovations, -1., 1.)
        self.bias = np.clip(self.bias, -5., 5.)
        # Evidence weights are heuristic and deliberately not called calibrated
        # task probabilities. All models remain in worst-case optimization.
        log_weights = .98 * np.log(np.maximum(self.weights, 1e-12)) - .5 * np.minimum((innovations / .5) ** 2, 25.)
        values = np.exp(log_weights - log_weights.max())
        self.weights = .05 / len(values) + .95 * values / values.sum()


def simulate_controller(case: SimulationCase, seed: int, bank: list[Surrogate], *, mode: str,
                        regime_aware: bool = False, duration_s: int = 300, learning_gates: bool = False,
                        change_detector: str = "cusum", noise_seed: int | None = None,
                        target_pair: tuple[float, float] = (76.5, 74.5)) -> dict:
    if type(duration_s) is not int or duration_s < 180 or duration_s % 10:
        raise ValueError("synthetic run duration must be a ten-second multiple of at least180s")
    if len(target_pair) != 2 or not all(math.isfinite(v) and v > 0 for v in target_pair):
        raise ValueError("two positive synthetic task targets required")
    plant = TwoLagPlant(case, seed, noise_seed=noise_seed)
    baseline = [plant.advance() for _ in range(6)]
    controller = ScenarioMPC(bank, mode=mode, regime_aware=regime_aware,
                             baseline_um=float(np.mean([o.mean_um for o in baseline])), learning_gates=learning_gates,
                             change_detector=change_detector)
    rows, volume, actions = [], np.zeros(2), 0
    while plant.time_s < duration_s:
        now = plant.time_s
        target = target_pair[0] if now < 180. else target_pair[1]
        decision = controller.propose(now, target)
        before = controller.current.copy()
        controller.commit(now, decision["flow"])
        plant.commit(decision["flow"])
        actions += int(np.max(abs(before - controller.current)) > 1e-8)
        observation = plant.advance()
        controller.observe(observation.controller_view())
        volume += observation.commanded_volume_ul
        rows.append(dict(observation=asdict(observation), decision_at_s=now, target_um=target,
                         flow=decision["flow"], decision=decision, weights=controller.weights.tolist(),
                         observer_bias_um=controller.bias.tolist(), observer_transient_um=controller.transient.tolist(),
                         state_learning_weights=controller.last_state_allocation))
    # Exclude only the declared first sixty seconds after each target change
    # from the additional late metric; full-run metrics remain alongside it.
    errors = [r["observation"]["true_mean_um"] - r["target_um"] for r in rows]
    late = [e for e, r in zip(errors, rows) if 120 <= r["decision_at_s"] < 180 or r["decision_at_s"] >= 240]
    score = dict(mae_um=float(np.mean(abs(np.asarray(errors)))), rmse_um=float(np.sqrt(np.mean(np.asarray(errors) ** 2))),
                 late_mae_um=float(np.mean(abs(np.asarray(late)))), band_fraction=float(np.mean(abs(np.asarray(errors)) <= 1.)),
                 maximum_absolute_error_um=float(np.max(abs(np.asarray(errors)))), transactions=actions,
                 control_requested_volume_ul=volume.tolist(), baseline_requested_volume_ul=list(ORIGIN),
                 solve_p95_ms=float(np.quantile([r["decision"]["solve_ms"] for r in rows], .95)),
                 missing_windows=sum(r["observation"]["mean_um"] is None for r in rows),
                 change_events=len(controller.events), constraint_violations=int(sum(
                     not DOMAIN.contains(row["flow"]) or np.max(abs(np.asarray(row["flow"]) - previous)) > DOMAIN.max_step + 1e-8
                     for row, previous in zip(rows, [np.asarray(ORIGIN), *[np.asarray(r["flow"]) for r in rows[:-1]]]))))
    return dict(case=case.name, seed=seed, mode=mode, regime_aware=regime_aware, metrics=score,
                trace=rows, change_events=controller.events, learning_gates=learning_gates,
                change_detector=change_detector, synthetic_only=True, live_controller_evaluated=False)
