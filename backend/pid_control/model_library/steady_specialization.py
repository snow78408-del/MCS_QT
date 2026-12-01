"""Shared steady-response families, private specialization and offline MPC.

Constant-input captures identify a steady response, not a time constant. This
path deliberately preserves that distinction and never authorizes hardware.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
from collections import defaultdict
from functools import lru_cache
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from .models import digest, valid_flows
from .steady_local_structure import adjustment, fit_local_structure, recommend_structure_probe


@dataclass(frozen=True)
class SteadyNode:
    chip: str
    domain: str
    flow: tuple[float, float]
    mean_ratio: float
    standard_error: float
    source_sha256: tuple[str, ...]
    quality_scope: str

    def __post_init__(self) -> None:
        if (not self.chip or not self.domain or not valid_flows(self.flow)
                or not math.isfinite(self.mean_ratio) or self.mean_ratio <= 0
                or not math.isfinite(self.standard_error) or self.standard_error < 0
                or self.quality_scope not in ('reviewed_optical_candidate', 'unvalidated_optical_candidate', 'synthetic')
                or not self.source_sha256 or len(set(self.source_sha256)) != len(self.source_sha256)
                or any(len(s) != 64 or any(c not in '0123456789abcdef' for c in s) for s in self.source_sha256)):
            raise ValueError('Finite, source-bound private steady observations required')
        object.__setattr__(self, 'flow', tuple(self.flow))
        object.__setattr__(self, 'source_sha256', tuple(self.source_sha256))


def _verify_generation(payload: dict, schema: str) -> None:
    if (payload.get('schema') != schema or payload.get('generation') != digest(
            {k:v for k,v in payload.items() if k != 'generation'})):
        raise ValueError('Model generation or immutable payload differs')


def task_key(nodes: list[SteadyNode]):
    if not nodes or len({(n.chip,n.domain,n.quality_scope) for n in nodes})!=1:
        raise ValueError('One private chip, measurement domain and quality required')
    axes=[axis for axis in (0,1) if len({n.flow[1-axis] for n in nodes})==1
          and len({n.flow[axis] for n in nodes})>=2]
    if not axes and len({n.flow for n in nodes}) >= 2:
        flows = np.array(sorted({n.flow for n in nodes}))
        path = flows[-1] - flows[0]
        offsets = flows - flows[0]
        along = (offsets @ path) / (path @ path)
        if np.max(abs(offsets - along[:, None] * path)) <= 1e-6:
            return nodes[0].chip, 2, tuple(float(v) for v in np.r_[flows[0], flows[-1]])
    if len(axes)!=1:
        raise ValueError('Two distinct settings on one fixed-channel slice required')
    axis=axes[0]
    return nodes[0].chip,axis,nodes[0].flow[1-axis]


def input_values(model: dict):
    return model.get('input_values',model['q1'])


def ordered_records(model: dict):
    axis=model.get('control_axis',0)
    return sorted(model['training_records'],key=lambda r:tuple(r['flow']) if axis==2 else r['flow'][axis])


def flow_coordinate(model: dict,flow) -> float:
    axis=model.get('control_axis',0)
    if not valid_flows(flow):
        raise ValueError('Finite physical flow inside the private slice required')
    if axis==2:
        start,end=np.array(model['flow_path'],float)
        delta=end-start
        fraction=float((np.array(flow)-start)@delta/(delta@delta))
        if not -1e-8<=fraction<=1.+1e-8 or np.max(abs(start+fraction*delta-flow))>1e-6:
            raise ValueError('Current flow must belong to the private two-input segment')
        return float(np.clip(fraction,0.,1.)*input_values(model)[-1])
    fixed=model.get('fixed_flow',[None,model['q2']])
    if not math.isclose(flow[1-axis],fixed[1-axis],rel_tol=0.,abs_tol=1e-6):
        raise ValueError('Current physical flow must belong to this private fixed-channel slice')
    return float(flow[axis])


def _arrays(nodes: list[SteadyNode]):
    _,axis,_=task_key(nodes)
    if len({n.flow if axis==2 else n.flow[axis] for n in nodes}) != len(nodes):
        raise ValueError('Distinct private input settings required')
    ordered = sorted(nodes,key=lambda n:n.flow if axis==2 else n.flow[axis])
    hashes = [s for n in ordered for s in n.source_sha256]
    if len(set(hashes)) != len(hashes):
        raise ValueError('An original cannot support multiple steady nodes')
    flows = np.array([n.flow for n in ordered])
    if axis == 2:
        path = flows[-1] - flows[0]
        q = ((flows - flows[0]) @ path) / (path @ path) * np.max(abs(path))
    else:
        q = flows[:, axis]
    return ordered, q, np.log([n.mean_ratio for n in ordered])


def _framework_arrays(nodes: list[SteadyNode]):
    """Aggregate repeated settings for fitting; retain original records in lineage."""
    task_key(nodes)
    grouped = defaultdict(list)
    for node in nodes:
        grouped[node.flow].append(node)
    combined = []
    for flow, group in grouped.items():
        weights = np.array([len(n.source_sha256) for n in group],float)
        weights /= weights.sum()
        combined.append(SteadyNode(group[0].chip,group[0].domain,flow,
            float(weights@np.array([n.mean_ratio for n in group])),max(n.standard_error for n in group),
            tuple(s for n in group for s in n.source_sha256),group[0].quality_scope))
    return _arrays(combined)


def _kernel(x, z, scale):
    return np.exp(-.5*((np.asarray(x)[:, None]-np.asarray(z)[None, :])/scale)**2)


def _fit(x, y, scale, ridge):
    trend = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    residual = y-np.column_stack([np.ones(len(x)), x])@trend
    alpha = np.linalg.solve(_kernel(x, x, scale)+ridge*np.eye(len(x)), residual)
    return trend, alpha


@lru_cache(maxsize=128)
def _shape_curve(q: tuple[float, ...], values: tuple[float, ...]):
    return PchipInterpolator(q, values, extrapolate=False)


def train_framework(tasks: list[list[SteadyNode]], *, parent: dict | None = None,
                    reserved_sources: tuple[str, ...] = ()) -> dict:
    """Learn family smoothness from within-chip holdouts; no shared actuator."""
    if not tasks or len({(t[0].domain, t[0].quality_scope) for t in tasks if t}) != 1:
        raise ValueError('Separate measurement domains and quality cohorts required')
    prepared = [_framework_arrays(t) for t in tasks]
    # The crossing node of oil and water sweeps can belong to both task
    # structures. Store that immutable observation once in the shared corpus.
    records = list({digest(asdict(n)):asdict(n) for task in tasks for n in task}.values())
    if len({task_key(t[0]) for t in prepared}) != len(prepared):
        raise ValueError('Unique chip and fixed-channel tasks per framework generation required')
    hashes = [s for r in records for s in r['source_sha256']]
    if len(set(hashes)) != len(hashes) or set(hashes) & set(reserved_sources):
        raise ValueError('Duplicate or reserved validation originals cannot train the framework')
    if parent is not None:
        _verify_generation(parent,'shared-steady-framework-v1')
        previous = {digest(r): r for r in parent['training_records']}
        if not set(previous) <= {digest(r) for r in records}:
            raise ValueError('Evolution must retain unchanged parent training records')
        if parent['measurement_domain'] != tasks[0][0].domain or parent['quality_scope'] != tasks[0][0].quality_scope:
            raise ValueError('Evolution cannot merge optical definitions or quality cohorts')
        if set(hashes) & set(parent['reserved_sources']):
            raise ValueError('Parent validation sources remain protected')
    scores = []
    for scale in (.12, .25, .5, 1.):
        chip_errors = defaultdict(list)
        for ordered, q, y in prepared:
            x = (q-q.min())/(q.max()-q.min())
            errors = []
            for i in range(1, len(x)-1):
                mask = np.arange(len(x)) != i
                trend, alpha = _fit(x[mask], y[mask], scale, .02)
                prediction = trend@[1., x[i]]+(_kernel([x[i]], x[mask], scale)@alpha)[0]
                errors.append(float((prediction-y[i])**2))
            if errors:
                chip_errors[ordered[0].chip].append(float(np.mean(errors)))
        scores.append(dict(scale=scale,chip_equal_mse=float(np.mean([np.mean(e) for e in chip_errors.values()]))
                           if chip_errors else None,scored_chips=len(chip_errors)))
    available=[r for r in scores if r['chip_equal_mse'] is not None]
    result = dict(schema='shared-steady-framework-v1', measurement_domain=tasks[0][0].domain,
        steady_family='shape_preserving_private_nodes',
        quality_scope=tasks[0][0].quality_scope,
        kernel_scale=min(available,key=lambda r:r['chip_equal_mse'])['scale'] if available else .5,
        ridge=.02, selection='equal-chip leave-one-interior-setting-out for covariance scale; not external validation',
        selection_scores=scores, training_records=records, training_chips=sorted({t[0].chip for t in tasks}),
        training_tasks=[[digest(asdict(n)) for n in task] for task in tasks],
        reserved_sources=sorted(set(reserved_sources) | set(parent['reserved_sources'] if parent else ())),
        parent_generation=parent['generation'] if parent else None, control_authorized=False)
    result['generation'] = digest(result)
    return result


def specialize(framework: dict, nodes: list[SteadyNode], *, use_local_structure: bool = False) -> dict:
    _verify_generation(framework,'shared-steady-framework-v1')
    if use_local_structure and framework.get('steady_family') != 'shape_preserving_private_nodes':
        raise ValueError('Local structure transfer requires the shape-preserving steady framework')
    ordered, q, y = _arrays(nodes)
    _,axis,fixed=task_key(nodes)
    if (framework.get('schema') != 'shared-steady-framework-v1'
            or framework['measurement_domain'] != ordered[0].domain
            or framework['quality_scope'] != ordered[0].quality_scope
            or set(s for n in nodes for s in n.source_sha256) & set(framework['reserved_sources'])):
        raise ValueError('Compatible private measurements outside reserved validation required')
    x = (q-q.min())/(q.max()-q.min())
    trend, alpha = _fit(x, y, framework['kernel_scale'], framework['ridge'])
    noise = max(float(np.median([n.standard_error*math.sqrt(len(n.source_sha256))/n.mean_ratio for n in nodes])), .005)
    result = dict(schema='private-steady-specialization-v1', chip=ordered[0].chip,
        measurement_domain=ordered[0].domain, quality_scope=ordered[0].quality_scope,
        framework_generation=framework['generation'], q1=sorted({n.flow[0] for n in nodes}),
        q2=float(fixed) if axis==0 else None,control_axis=axis,input_values=q.tolist(),
        fixed_flow=[None,float(fixed)] if axis==0 else [float(fixed),None] if axis==1 else [None,None],
        flow_path=[list(ordered[0].flow),list(ordered[-1].flow)] if axis==2 else None,
        shape_evidence='two_node_linear_only' if len(q)==2 else 'multiple_private_nodes',
        steady_family=framework.get('steady_family','rbf'),
        trend=trend.tolist(), alpha=alpha.tolist(), kernel_scale=framework['kernel_scale'],
        ridge=framework['ridge'], noise_log=noise, training_records=[asdict(n) for n in ordered],
        dynamics_status='unidentified_time_constant_prior', live_control_ready=False,
        control_authorized=False)
    if use_local_structure:
        result['local_structure'] = fit_local_structure(ordered, q, y, framework, axis)
        if result['local_structure']['status'] == 'applied':
            result['shape_evidence'] = 'historically_validated_local_shape_with_private_anchors'
    result['generation'] = digest(result)
    return result


def predict(model: dict, q1: float) -> tuple[float, float]:
    if model.get('schema') != 'private-steady-specialization-v1':
        raise ValueError('A differentiated private model is required')
    q = np.array(input_values(model))
    if not math.isfinite(q1) or not q.min() <= q1 <= q.max():
        raise ValueError('Prediction outside the private input hull refused')
    x = (q-q.min())/(q.max()-q.min())
    z = (q1-q.min())/(q.max()-q.min())
    k = _kernel([z], x, model['kernel_scale'])[0]
    log_y = np.array(model['trend'])@[1.,z]+k@np.array(model['alpha'])
    if model.get('steady_family') == 'shape_preserving_private_nodes':
        records = ordered_records(model)
        log_y = float(_shape_curve(tuple(q),tuple(math.log(r['mean_ratio']) for r in records))(q1))
    if (local := model.get('local_structure')) and local['status'] == 'applied':
        offset, _ = adjustment(local, q1)
        log_y += offset
    variance = max(0.,1.-k@np.linalg.solve(_kernel(x,x,model['kernel_scale'])+model['ridge']*np.eye(len(x)),k))
    return float(np.exp(log_y)), float(math.sqrt(model['noise_log']**2+.01*variance))


class OfflineSteadyMPC:
    """Steady initialization, receding-horizon planning and measured offset feedback.

    The time-constant ensemble is an explicit simulation assumption. Plans do
    not enter the hardware bridge or replace its independent validation gates.
    """
    @staticmethod
    def default_offline_parameters(step_s: float = 5.) -> dict:
        """Align the validated delay search to the caller's feedback cycle."""
        if not math.isfinite(step_s) or step_s<=0:
            raise ValueError('Finite positive feedback cycle required')
        delays=sorted({0.,*(math.ceil(delay/step_s)*step_s for delay in (10.,20.)
            if math.ceil(delay/step_s)*step_s<=120.)})
        return dict(response_delays_s=tuple(delays),review_outliers=True)

    def __init__(self, model: dict, *, time_constants_s=(7., 25., 60.), step_s=5., maximum_step=4.,
                 q1_bounds=None, input_bounds=None, adaptive=True,
                 response_delays_s=(0.,), review_outliers=True, disturbance_std_log=0.,
                 allow_target_exploration=False):
        _verify_generation(model,'private-steady-specialization-v1')
        support=input_values(model)
        predict(model,support[0])
        if (not time_constants_s or any(not math.isfinite(t) or t <= 0 for t in time_constants_s)
                or not math.isfinite(step_s) or step_s <= 0
                or not math.isfinite(maximum_step) or maximum_step <= 0):
            raise ValueError('Finite positive planning assumptions required')
        self._model, self.time_constants_s = copy.deepcopy(model), tuple(time_constants_s)
        if type(allow_target_exploration) is not bool:
            raise ValueError('Explicit boolean target exploration option required')
        self.allow_target_exploration=allow_target_exploration
        self.response_delays_s=tuple(response_delays_s)
        if (not self.response_delays_s or len(set(self.response_delays_s))!=len(self.response_delays_s)
                or any(not math.isfinite(d) or not 0<=d<=120
                    or not math.isclose(d/step_s,round(d/step_s),abs_tol=1e-8) for d in self.response_delays_s)):
            raise ValueError('Finite bounded cycle-aligned response delays required')
        if not adaptive and any(self.response_delays_s):
            raise ValueError('Delayed response scenarios require the causal adaptive observer')
        self.step_s, self.maximum_step = step_s, maximum_step
        # Preserve the precision feedback's elapsed-time response when callers
        # change the planning interval. Five-second cycles use a 0.08 gain.
        self._precision_gain = -math.expm1(math.log1p(-.08)*step_s/5.)
        self.bias = 0.
        self.previous = None
        if q1_bounds is not None and (input_bounds is not None or model.get('control_axis',0)!=0):
            raise ValueError('Q1 bounds apply only to Q1 control; use input_bounds for either channel')
        requested=input_bounds if input_bounds is not None else q1_bounds
        bounds=(min(support),max(support)) if requested is None else requested
        if (len(bounds)!=2 or not all(math.isfinite(v) for v in bounds)
                or not min(support)<=bounds[0]<bounds[1]<=max(support)):
            raise ValueError('Planning bounds must stay inside the private input hull')
        self.maximum_step = min(maximum_step, .15*(bounds[1]-bounds[0]))
        self._grid = np.linspace(*bounds,161)
        self._steady_values = np.array([predict(model,float(q))[0] for q in self._grid])
        self._initial_values=self._steady_values.copy()
        from .online_steady import OnlineSteadyBelief
        self.online=OnlineSteadyBelief(self._model,self.time_constants_s,step_s,
            response_delays_s=self.response_delays_s,review_outliers=review_outliers,
            disturbance_std_log=disturbance_std_log) if adaptive else None
        self.response_time_s=max(self.time_constants_s)+max(self.response_delays_s)
        self.model_update_mode='causal_private_curve' if self.online is not None else 'private_curve_offset'
        # Retain this result field for callers of earlier private archives.
        self.shape_update_fallback=None
        self._recovery_target = None
        self._recovery_goal = None
        self._recovery_held_s = 0.
        self._recovery_eligible_s = 0.
        self._recovery_best_error = math.inf
        self._recovery_used = []
        self._recovery_history = []
        self._recovery_baselines = []
        self._recovery_status = 'not_needed'
        self._recovery_trigger = .01
        self._steady_observations = []
        self._stationary_tracking_evidence = None
        self._recovery_observations = []
        self._closest_observed_response = None
        self._trim_error=0.
        self._target=None

    @property
    def model(self) -> dict:
        return copy.deepcopy(self._model)

    def predict_steady_for_flow(self, flow) -> tuple[float, float]:
        """Return the frozen nominal length ratio and log-scale uncertainty."""
        return predict(self._model, flow_coordinate(self._model, flow))

    def recommend_calibration_probe(self, candidates, *, current_flow) -> dict:
        """Suggest a distinguishing measurement from the supplied eligible flows."""
        return recommend_structure_probe(self._model, candidates, current_flow=current_flow)

    def plan_for_flow(self,target: float,measured: float,current_flow,*,measurement_std_log: float | None = None) -> dict:
        return self.plan(target,measured,flow_coordinate(self._model,current_flow),measurement_std_log=measurement_std_log)

    def hold_for_flow(self, current_flow) -> dict:
        """Hold an acknowledged input for one cycle with unavailable vision."""
        current=flow_coordinate(self._model,current_flow)
        if not self._grid[0]<=current<=self._grid[-1]:
            raise ValueError('Current input outside the declared planning bounds')
        if self.online is not None:
            self.online.observe_missing(current)
        self.previous=None
        self._trim_error=0.
        self._recovery_held_s=0.
        self._recovery_eligible_s=0.
        self._stationary_tracking_evidence=None
        return dict(flow=list(current_flow),feedback_mode='hold_no_valid_measurement',
            measurement_available=False,online_identification=self.online.evidence if self.online else None,
            execute=False,live_control_ready=False)

    def plan_for_diameter(self,target_um: float,measured_um: float,current_flow,*,
                          width_um: float,depth_um: float,volume_correction: float=1.) -> dict:
        from ...vision.plug_geometry import plug_length_px_from_equivalent_diameter
        if any(not math.isfinite(v) or v<=0 for v in (target_um,measured_um,width_um,depth_um,volume_correction)):
            raise ValueError('Explicit positive diameter, channel geometry and volume correction required')
        target=plug_length_px_from_equivalent_diameter(target_um,depth_um,width_um,volume_correction)/width_um
        measured=plug_length_px_from_equivalent_diameter(measured_um,depth_um,width_um,volume_correction)/width_um
        result=self.plan_for_flow(target,measured,current_flow)
        result['diameter_conversion']=dict(target_um=target_um,measured_um=measured_um,
            width_um=width_um,depth_um=depth_um,volume_correction=volume_correction,
            target_length_width_ratio=target,physical_scale_independently_validated=False)
        return result

    def _flow(self,value):
        if self._model.get('control_axis',0)==2:
            start,end=np.array(self._model['flow_path'],float)
            return (start+(end-start)*value/input_values(self._model)[-1]).tolist()
        flow=list(self._model.get('fixed_flow',[None,self._model['q2']]))
        flow[self._model.get('control_axis',0)]=value
        if not valid_flows(flow):
            raise ValueError('Private plan violates physical flow invariants')
        return flow

    def _target_recovery_input(self, target: float, measured: float, current: float,
                               feasible: bool, *, observed_precision: bool = False) -> float | None:
        self._stationary_tracking_evidence = None
        if self._recovery_target != target:
            self._recovery_target = target
            self._recovery_goal = None
            self._recovery_held_s = self._recovery_eligible_s = 0.
            self._recovery_best_error = math.inf
            self._recovery_used = []
            self._recovery_history = []
            self._recovery_baselines = []
            self._recovery_observations = []
            self._closest_observed_response = None
            self._recovery_status = 'not_needed'
        if self.online is None or not self.online.active:
            if self._recovery_goal is not None:
                self._recovery_history[-1]['outcome'] = 'identification_unavailable'
                self._recovery_status = 'identification_unavailable'
            self._recovery_goal = None
            return None
        if self.online.last_status != 'updated_from_actual_input_and_next_measurement':
            if self._recovery_goal is not None:
                self._recovery_history[-1]['outcome'] = 'input_acknowledgement_mismatch'
            self._recovery_goal = None
            self._recovery_eligible_s = self._recovery_held_s = 0.
            self._recovery_best_error = math.inf
            self._recovery_status = 'awaiting_acknowledged_feedback'
            self._closest_observed_response = None
            return None
        error = abs(math.log(target / measured))
        self._recovery_trigger = max(.005,min(.01,2*getattr(self.online,'noise',.01)))
        if observed_precision:
            if self._recovery_goal is not None:
                self._recovery_history[-1]['outcome'] = 'precision_feedback_from_observed_gain'
            self._recovery_goal = None
            self._recovery_eligible_s = 0.
            self._recovery_best_error = error
            self._recovery_status = 'precision_feedback_from_observed_gain'
            return None
        stationary = getattr(self.online,'stationary_observation',None)
        if stationary is not None:
            self._recovery_observations = [row for row in self._recovery_observations
                if abs(row['input']-stationary['input'])>.001*(self._grid[-1]-self._grid[0])]
            self._recovery_observations.append(dict(stationary))
            self._recovery_observations = self._recovery_observations[-32:]
        if self._closest_observed_response is not None:
            reference=self._closest_observed_response
            at_reference=abs(current-reference['input'])<=.001*(self._grid[-1]-self._grid[0])
            changed=(at_reference and stationary is not None
                and abs(stationary['log_ratio']-reference['log_ratio'])>
                    max(.01,3*math.hypot(stationary['noise_log'],reference['noise_log'])))
            if changed:
                self._closest_observed_response = None
                self._recovery_used = []
                self._recovery_observations = [dict(stationary)]
                self._recovery_eligible_s = 0.
            else:
                self._recovery_status = 'closest_observed_response'
                return current+float(np.clip(reference['input']-current,-self.maximum_step,self.maximum_step))
        if self._recovery_goal is None and stationary is not None:
            stationary_error = abs(math.log(target)-stationary['log_ratio'])
            margin = 2*stationary['noise_log']/math.sqrt(stationary['samples'])
            if stationary_error+margin<math.log1p(.01):
                # A verified hold already meets this path's tracking tolerance.
                # Avoid leaving it for an unnecessary global identification tour.
                self._recovery_eligible_s = 0.
                self._recovery_best_error = stationary_error
                self._recovery_status = 'stationary_tracking_within_one_percent'
                self._stationary_tracking_evidence = dict(
                    observation=dict(stationary),error_log=stationary_error,
                    heuristic_noise_margin_log=margin,tolerance_log=math.log1p(.01),
                    uncertainty_calibrated=False)
                return None
        completed_probe = False
        if self._recovery_goal is not None:
            if abs(current - self._recovery_goal) < 1e-6:
                self._recovery_held_s += self.step_s
            hold_multiple = 4 if self._recovery_history[-1]['calibration_extremum'] else 3
            response_time = self.response_time_s
            held_observation=getattr(self.online,'held_observation',None)
            far_from_observed=(len(self._recovery_observations)>=3 and
                all(abs(row['log_ratio']-math.log(target))>math.log1p(.02) for row in self._recovery_observations))
            mean_settled=(held_observation is not None and not feasible
                and far_from_observed and self._recovery_extrema_observed())
            settled = ((getattr(self.online,'held_response_stationary',False) or mean_settled)
                and self._recovery_held_s >= response_time
                and not self._recovery_history[-1]['calibration_extremum'])
            close_extremum = (self._recovery_history[-1]['calibration_extremum']
                and self._recovery_held_s>0 and error<.01)
            if settled or close_extremum or self._recovery_held_s >= hold_multiple * response_time:
                if held_observation is not None and self._recovery_held_s>=response_time:
                    self._recovery_observations = [row for row in self._recovery_observations
                        if abs(row['input']-held_observation['input'])>.001*(self._grid[-1]-self._grid[0])]
                    self._recovery_observations.append(dict(held_observation))
                    self._recovery_observations=self._recovery_observations[-32:]
                self._recovery_used.append(self._recovery_goal)
                self._recovery_history[-1].update(
                    outcome='tracking_within_one_percent' if error < .01 else 'probe_hold_completed',
                    held_s=self._recovery_held_s,response_time_assumption_s=response_time)
                self._recovery_goal = None
                self._recovery_eligible_s = 0.
                self._recovery_best_error = math.inf
                self._recovery_status = 'probe_completed'
                completed_probe = True
                if feasible:
                    self._recovery_best_error = error
                    return None
        if (self._recovery_goal is None and not feasible and len(self._recovery_observations)>=3
                and self._recovery_extrema_observed()):
            best=min(self._recovery_observations,key=lambda row:abs(row['log_ratio']-math.log(target)))
            observed_error=abs(best['log_ratio']-math.log(target))
            if observed_error>math.log1p(.02) and error>observed_error+.01:
                self._closest_observed_response=copy.deepcopy(best)
                self._recovery_status='closest_observed_response'
                return current+float(np.clip(best['input']-current,-self.maximum_step,self.maximum_step))
        if (self._recovery_goal is None and not feasible and error<.01
                and self._recovery_history and self._recovery_history[-1]['calibration_extremum']
                and abs(current-self._recovery_history[-1]['goal'])<=self.maximum_step):
            self._recovery_eligible_s = 0.
            self._recovery_best_error = error
            return None
        if self._recovery_goal is None and error > self._recovery_trigger:
            # A still-improving transient can temporarily exclude the target.
            # Reserve additional excitation for sustained lack of progress.
            if completed_probe:
                self._recovery_eligible_s = self.response_time_s
            elif error < .9 * self._recovery_best_error:
                self._recovery_best_error = error
                self._recovery_eligible_s = 0.
            else:
                self._recovery_eligible_s += self.step_s
            if self._recovery_eligible_s >= self.response_time_s:
                self._choose_recovery_goal(target,measured,current)
                observed_levels=[row['log_ratio'] for row in self._recovery_observations]
                outside_observed=(observed_levels and
                    not min(observed_levels)<=math.log(target)<=max(observed_levels))
                if (self._recovery_goal is None and len(self._recovery_observations)>=2 and outside_observed
                        and self._recovery_extrema_observed()):
                    best=min(self._recovery_observations,key=lambda row:abs(row['log_ratio']-math.log(target)))
                    self._closest_observed_response = copy.deepcopy(best)
                    self._recovery_status = 'closest_observed_response'
                    return current+float(np.clip(best['input']-current,-self.maximum_step,self.maximum_step))
        elif self._recovery_goal is None:
            self._recovery_eligible_s = 0.
            self._recovery_best_error = math.inf
        if self._recovery_goal is None:
            return None
        # The selected node is inside the same private planning support. The
        # actual command takes one bounded step and is acknowledged next cycle.
        return current + float(np.clip(self._recovery_goal - current,
                                       -self.maximum_step, self.maximum_step))

    def _recovery_extrema_observed(self) -> bool:
        options=np.unique(np.clip(self.online.q,self._grid[0],self._grid[-1]))
        levels=[predict(self._model,float(q))[0] for q in options]
        extrema={float(options[np.argmin(levels)]),float(options[np.argmax(levels)])}
        tolerance=.001*(self._grid[-1]-self._grid[0])
        return all(any(abs(row['input']-q)<=tolerance for row in self._recovery_observations) for q in extrema)

    def _choose_recovery_goal(self, target: float, measured: float, current: float) -> None:
        options = np.unique(np.clip(self.online.q,self._grid[0],self._grid[-1]))
        levels = np.array([predict(self._model,float(q))[0] for q in options])
        anchors = [options[i] for i in (int(np.argmin(levels)),int(np.argmax(levels)))
            if abs(levels[i]/target - 1.) < .01]
        if not self._recovery_history:
            nearest = float(options[np.argmin(abs(options-current))])
            if (nearest not in anchors and abs(nearest-current)<=.01*(self._grid[-1]-self._grid[0])
                    and nearest not in self._recovery_used):
                self._recovery_used.append(nearest)
                self._recovery_baselines.append(dict(support_node=nearest,actual_input=current,measured=measured))
        confirmation = [q for q in anchors if q not in self._recovery_used]
        nearby = sorted(confirmation,key=lambda q:abs(q-current))[:1]
        if not nearby:
            for direction in (-1.,1.):
                candidates = [q for q in options if q not in self._recovery_used
                    and direction*(q-current)>1e-6]
                if candidates:
                    nearby.append(min(candidates,key=lambda q:abs(q-current)))
        ranked = []
        for q in nearby:
            mean,variance = self.online.steady_log_distribution(float(q))
            deviation = math.sqrt(variance)
            optimistic_error = max(0.,abs(math.log(target)-mean)-2*deviation)
            distance = abs(q-current)/(self._grid[-1]-self._grid[0])
            ranked.append((optimistic_error+.001*distance,float(q),deviation))
        self._recovery_status = 'private_probe_pool_exhausted'
        if ranked:
            _,self._recovery_goal,deviation = min(ranked)
            self._recovery_held_s = 0.
            self._recovery_status = 'bounded_uncertainty_probe'
            self._recovery_history.append(dict(
                calibration_extremum=self._recovery_goal in anchors,
                goal=self._recovery_goal,goal_flow=self._flow(self._recovery_goal),
                uncertainty_log=deviation,from_input=current,measured=measured,
                target=target,outcome='in_progress'))

    def _observed_local_gain(self, current: float) -> dict | None:
        observations = sorted(self._steady_observations,key=lambda row:row['input'])
        candidates = []
        for left,right in zip(observations,observations[1:]):
            gap = right['input']-left['input']
            change = right['log_ratio']-left['log_ratio']
            noise = math.sqrt(left['noise_log']**2/left['samples']+right['noise_log']**2/right['samples'])
            if (.02*(self._grid[-1]-self._grid[0]) <= gap <= .1*(self._grid[-1]-self._grid[0])
                    and left['input']-.25*gap <= current <= right['input']+.25*gap
                    and abs(change)>max(.003,3*noise)):
                distance = max(left['input']-current,current-right['input'],0.)
                candidates.append((distance,gap,change/gap,left,right))
        if not candidates:
            return None
        _,_,gain,left,right = min(candidates,key=lambda row:row[:2])
        return dict(log_size_per_input=gain,left=copy.deepcopy(left),right=copy.deepcopy(right),
            source='acknowledged stationary optical feedback',independently_validated=False)

    def _delayed_trajectory_costs(self, actions, goals, measured: float, target: float, horizon: int, weights):
        """Predict queued inputs before each candidate action can reach the plant."""
        history=self.online.acknowledged_input_history
        delays=self.online.scenario_delay_steps
        gains=1.-self.online.decay
        initial=(np.array([b.mean[0] for b in self.online.beliefs]) if self.online.active
            else np.full(len(delays),math.log(measured)))
        states=np.tile(initial,(len(actions),1))
        future=actions[:,None]+np.clip(goals[:,None]-actions[:,None],
            -self.maximum_step*np.arange(horizon),self.maximum_step*np.arange(horizon))
        costs=np.zeros(len(actions))
        first=None
        for step in range(horizon):
            effective=np.empty_like(states)
            for delay in np.unique(delays):
                mask=delays==delay
                effective[:,mask]=(history[-int(delay)+step] if step<delay
                    else future[:,step-int(delay),None])
            steady=np.interp(effective,self._grid,self._steady_values)
            states+=gains*(np.log(steady)+self.bias-states)
            if step==0:
                first=states@weights
            costs+=((step+1)/horizon)**2*((states-math.log(target))**2@weights)
        costs+=12*((states-math.log(target))**2@weights)
        return costs,first

    def _next_prediction(self, q: float, measured: float, weights, gains) -> float:
        if max(self.response_delays_s)==0.:
            value=float(np.interp(q,self._grid,self._steady_values))
            return float(weights@((1.-gains)*math.log(measured)+gains*(math.log(value)+self.bias)))
        history=self.online.acknowledged_input_history
        effective=[q if d==0 else history[-int(d)] for d in self.online.scenario_delay_steps]
        steady=np.interp(effective,self._grid,self._steady_values)
        initial=(np.array([b.mean[0] for b in self.online.beliefs]) if self.online.active
            else np.full(len(effective),math.log(measured)))
        return float(weights@(initial+gains*(np.log(steady)+self.bias-initial)))

    def plan(self, target: float, measured: float, current_q1: float, *, measurement_std_log: float | None = None) -> dict:
        if any(not math.isfinite(v) or v <= 0 for v in (target, measured)):
            raise ValueError('Positive target and valid measured size required')
        if measurement_std_log is not None and (self.online is None or isinstance(measurement_std_log,bool)
                or not math.isfinite(measurement_std_log) or not .003<=measurement_std_log<=.5):
            raise ValueError('Optical log standard deviation requires an adaptive observer and a value in [.003, .5]')
        predict(self._model, current_q1)
        if not self._grid[0]<=current_q1<=self._grid[-1]:
            raise ValueError('Current input outside the declared planning bounds')
        initial_feasible=bool(min(self._initial_values)<=target<=max(self._initial_values))
        if not initial_feasible and not self.allow_target_exploration:
            raise ValueError('Target outside the private predicted steady envelope')
        if self.online is not None:
            if measurement_std_log is None:
                self.online.observe(measured,current_q1)
            else:
                self.online.observe(measured,current_q1,measurement_std_log=measurement_std_log)
            observation = getattr(self.online,'stationary_observation',None)
            if observation is not None:
                self._steady_observations = [row for row in self._steady_observations
                    if abs(row['input']-observation['input'])>.001*(self._grid[-1]-self._grid[0])]
                self._steady_observations.append(dict(observation))
                self._steady_observations = self._steady_observations[-32:]
            if self.online.active:
                self._steady_values=self.online.curve(self._grid)
                self.bias=0.
        raw_measured=measured
        measurement_rejected=self.online is not None and getattr(self.online,'measurement_rejected',False)
        if self.online is not None and (self.online.active or measurement_rejected):
            measured=self.online.filtered_measurement
        if self.previous is not None and not measurement_rejected and not (self.online and self.online.active):
            # A measurement updates the one-step prediction residual, not a
            # steady mismatch during the plant's transient.
            residual = math.log(measured)-self.previous
            self.bias = float(np.clip(self.bias+.35*residual,-.3,.3))
        grid = self._grid
        values = self._steady_values*math.exp(self.bias)
        feasible = bool(min(values) <= target <= max(values))
        crossings = np.flatnonzero((values[:-1]-target)*(values[1:]-target)<=0.)
        roots = [float(grid[i]+(grid[i+1]-grid[i])*(target-values[i])/(values[i+1]-values[i]))
                 for i in crossings if abs(values[i+1]-values[i])>1e-12]
        if not roots:
            roots = [float(grid[np.argmin(abs(np.log(values/target)))])]
        # Nonmonotonic responses can have several roots. Preserve the local
        # operating branch instead of clipping a distant root into full steps.
        stable = min(roots,key=lambda q:abs(q-current_q1))
        choices = np.unique(np.clip([current_q1-self.maximum_step,current_q1,
            current_q1+self.maximum_step,*roots],max(grid[0],current_q1-self.maximum_step),
            min(grid[-1],current_q1+self.maximum_step)))
        gains = (1.-self.online.decay if max(self.response_delays_s)>0.
            else 1.-np.exp(-self.step_s/np.array(self.time_constants_s)))
        weights=self.online.weights if self.online and self.online.active else np.full(len(gains),1./len(gains))
        horizon = max(12,min(90 if max(self.response_delays_s)>0. else 60,
            math.ceil((4*max(self.time_constants_s)+max(self.response_delays_s))/self.step_s)))
        # Batch all first-action/root paths while retaining each scenario's
        # full time response and the original lexicographic tie-breaking.
        goals, actions = np.meshgrid(roots, choices, indexing='ij')
        goals, actions = goals.ravel(), actions.ravel()
        uncertainty = np.tile([predict(self._model,float(q))[1] for q in choices],len(roots))
        steady = np.interp(actions,grid,self._steady_values)
        if max(self.response_delays_s)>0.:
            costs,first_predictions=self._delayed_trajectory_costs(actions,goals,measured,target,horizon,weights)
        else:
            first_predictions = ((1.-gains)*math.log(measured)
                + gains*(np.log(steady[:,None])+self.bias))@weights
            trajectories = np.full((len(actions),len(gains)),math.log(measured))
            future_q = actions.copy()
            costs = np.zeros(len(actions))
            for step in range(horizon):
                future_steady = np.interp(future_q,grid,self._steady_values)
                trajectories += gains*(np.log(future_steady[:,None])+self.bias-trajectories)
                costs += ((step+1)/horizon)**2*((trajectories-math.log(target))**2@weights)
                future_q += np.clip(goals-future_q,-self.maximum_step,self.maximum_step)
            costs += 12*((trajectories-math.log(target))**2@weights)
        costs += 1e-7*(actions-current_q1)**2+.0001*uncertainty**2
        best = np.lexsort((goals,first_predictions,actions,costs))[0]
        q, self.previous, stable = float(actions[best]),float(first_predictions[best]),float(goals[best])
        error=math.log(target/measured)
        self._trim_error=error if self._target!=target else .3*error+.7*self._trim_error
        self._target=target
        local_slope=float(np.interp(current_q1,grid,np.gradient(np.log(self._steady_values),grid)))
        observed_gain = self._observed_local_gain(current_q1)
        if observed_gain is not None and observed_gain['log_size_per_input']*local_slope<=0.:
            observed_gain = None
        if observed_gain is not None:
            local_slope = observed_gain['log_size_per_input']
        feedback_mode='trajectory_mpc'
        local_root_limit=min(self.maximum_step,.1*(grid[-1]-grid[0]))
        root_moves_toward_target=(stable-current_q1)*local_slope*self._trim_error>=0.
        if (abs(error)<.03 and (observed_gain is not None
                or feasible and abs(stable-current_q1)<local_root_limit and root_moves_toward_target)
                and abs(local_slope)>.0001):
            trim=float(np.clip(self._precision_gain*self._trim_error/local_slope,-self.maximum_step*.5,self.maximum_step*.5))
            q=float(np.clip(current_q1+trim,grid[0],grid[-1]))
            self.previous=self._next_prediction(q,measured,weights,gains)
            feedback_mode='local_integral_precision_trim'
        recovery_input = None if measurement_rejected else self._target_recovery_input(target,measured,current_q1,feasible,
            observed_precision=observed_gain is not None and feedback_mode=='local_integral_precision_trim')
        if recovery_input is not None:
            q = recovery_input
            self.previous = self._next_prediction(q,measured,weights,gains)
            feedback_mode = 'bounded_uncertainty_probe'
            if self._closest_observed_response is not None:
                feedback_mode = 'closest_observed_response_hold'
        if (recovery_input is None and not feasible and abs(error)<.01
                and self._recovery_history and self._recovery_history[-1]['calibration_extremum']
                and abs(current_q1-self._recovery_history[-1]['goal'])<=self.maximum_step):
            # A settled observed extremum may already meet the tracking
            # tolerance while the exact target lies outside the updated map.
            q = current_q1
            self.previous = self._next_prediction(q,measured,weights,gains)
            feedback_mode = 'closest_supported_extremum_hold'
        if measurement_rejected:
            q=current_q1
            self.previous=self._next_prediction(q,measured,weights,gains)
            feedback_mode='measurement_review_hold'
        if self.online is not None:
            self.online.remember(raw_measured,q)
        axis=self._model.get('control_axis',0)
        return dict(flow=self._flow(q),stable_flow=self._flow(stable),controlled_channel=axis+1 if axis<2 else None,
            controlled_channels=[1,2] if axis==2 else [axis+1],
            feedback_log_offset=self.bias, private_generation=self._model['generation'],
            target_feasible_in_updated_estimate=feasible,
            target_feasible_in_initial_estimate=initial_feasible,
            target_exploration_enabled=self.allow_target_exploration,
            closest_predicted_relative_error=float(min(abs(values/target-1.))),
            online_identification=self.online.evidence if self.online is not None else None,
            model_update_mode=self.model_update_mode,shape_update_fallback=self.shape_update_fallback,
            target_recovery=dict(status=self._recovery_status, goal=self._recovery_goal,
                held_s=self._recovery_held_s, eligible_s=self._recovery_eligible_s,
                trigger_log_error=self._recovery_trigger,
                probes=copy.deepcopy(self._recovery_history),
                observed_baselines=copy.deepcopy(self._recovery_baselines),
                stationary_tracking=copy.deepcopy(self._stationary_tracking_evidence),
                closest_observed_response=copy.deepcopy(self._closest_observed_response),
                observed_responses=copy.deepcopy(self._recovery_observations),uncertainty_calibrated=False),
            feedback_mode=feedback_mode,
            observed_local_gain=observed_gain,
            precision_feedback_gain=self._precision_gain,
            maximum_input_step=self.maximum_step,
            measurement_review=self.online.measurement_review if self.online is not None
                and hasattr(self.online,'measurement_review') else None,
            response_delay_assumptions_s=list(self.response_delays_s),
            dynamics_assumption_s=list(self.time_constants_s), execute=False, live_control_ready=False)
