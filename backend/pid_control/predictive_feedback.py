"""Correlation-based delayed prediction with residual PI feedback compensation."""
from __future__ import annotations

import copy
from dataclasses import asdict,dataclass,fields,replace
from functools import lru_cache
import math
from typing import Sequence
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,NonlinearConstraint,OptimizeResult,minimize

from ..optimization.wide_range import FlowDomain
from .diameter_pid import DiameterPIDController
from .config import PIDConfig
from .historical_adapter import HistoricalResponseAdapter,MeasurementAnchor,flow_features
from .input_history import AppliedInput,CommittedInputHistory
from .models import PIDInput,PIDCommand
from .settled_response import _window
from .response_path import ObservedResponsePath
from .restart_response import RestartResidualModel
from .model_observer import ModelObserverSettings,OutputModelObserver
from .residual_learning import LearnedResidual,ResidualHistory
from .actuation import encoded_neighborhood,preview_encoded
from .action_gears import first_action_vertices,select_action_gear


@dataclass(frozen=True)
class ResidualFeedbackSettings:
    horizon: int = 8
    proportional: float = .25
    integral_per_second: float = .02
    innovation_smoothing: float = .5
    innovation_limit_um: float = 3.
    compensation_limit_um: float = 20.
    move_weight: float = .1
    restart_exclusion_s: float = 5.
    dispatch_time_prior_s: float = 5.
    learned_weight: float = .2
    learned_increment_limit_um: float = .5
    target_zone_fraction: float = .5
    minimum_prediction_horizon_s: float = 0.

    def __post_init__(self) -> None:
        values=(self.proportional,self.integral_per_second,self.innovation_smoothing,
            self.innovation_limit_um,self.compensation_limit_um,self.move_weight,self.restart_exclusion_s,
            self.dispatch_time_prior_s,self.learned_weight,self.learned_increment_limit_um,self.target_zone_fraction,
            self.minimum_prediction_horizon_s)
        if (type(self.horizon) is not int or not 2<=self.horizon<=20
                or not all(math.isfinite(v) and v>=0 for v in values)
                or not 0<self.innovation_smoothing<=1 or self.learned_weight>1 or self.target_zone_fraction>1 or min(self.innovation_limit_um,
                    self.compensation_limit_um,self.move_weight,self.learned_increment_limit_um)<=0):
            raise ValueError('finite bounded residual feedback settings required')

    @classmethod
    def from_profile(cls, payload: dict) -> ResidualFeedbackSettings:
        """Numeric-only experimental profile; never a formal model credential."""
        if (payload.get('schema')!='closed-loop-control-profile-v1'
                or payload.get('experimental_only') is not True
                or payload.get('physical_performance_validated') is not False):
            raise ValueError('unsupported experimental control profile')
        values=payload.get('settings')
        allowed={f.name for f in fields(cls)}
        if (not isinstance(values,dict) or set(values)!=allowed
                or any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in values.values())):
            raise ValueError('complete numeric control settings required')
        return cls(**values)


class PredictiveFeedbackController(DiameterPIDController):
    """MPC handles delayed commands; PI estimates the prediction discrepancy.

    The integral acts on measured-minus-predicted output after its existing
    estimate, not on repeated target errors before the pump has responded.
    All command timestamps come from successful transaction readbacks.
    """

    def __init__(self,config: PIDConfig,adapter: HistoricalResponseAdapter,anchor: MeasurementAnchor,
                 sample_period_s: float,*,experiment_id: str,model_source: str,
                 experimental_authorized: bool,feedback_settings: ResidualFeedbackSettings | None = None,
                 learned_residual: LearnedResidual | None = None,
                 tracking_settings: ResidualFeedbackSettings | None = None,
                 actuation_profiles=None,global_workpoint_search: bool = False,
                 response_path: ObservedResponsePath | None = None,use_mean_baseline: bool = False,
                 restart_model: RestartResidualModel | None = None,model_feedback: bool = False,
                 error_gears: bool | None = None,enforce_model_support: bool = False,
                 transaction_penalty_um2: float = 0.,target_relative_tolerance: float | None = None,
                 relative_zone_fraction: float = .8) -> None:
        if experimental_authorized is not True or not experiment_id or not model_source:
            raise ValueError('experimental authorization and model provenance required')
        if not math.isfinite(sample_period_s) or sample_period_s<=0:
            raise ValueError('positive control period required')
        super().__init__(config)
        self.adapter=copy.deepcopy(adapter);self.anchor=copy.deepcopy(anchor)
        self.domain=FlowDomain(config.q1_min,config.q1_max,config.q2_min,config.q2_max,
            config.total_flow_max,config.max_flow_change_per_cycle,config.min_q1_q2_gap)
        if type(enforce_model_support) is not bool:raise ValueError('explicit model-support policy required')
        self.enforce_model_support=enforce_model_support
        if isinstance(transaction_penalty_um2,bool) or not math.isfinite(transaction_penalty_um2) or transaction_penalty_um2<0:
            raise ValueError('finite nonnegative MPC transaction penalty required')
        self.transaction_penalty_um2=float(transaction_penalty_um2)
        if target_relative_tolerance is not None and (isinstance(target_relative_tolerance,bool)
                or not math.isfinite(target_relative_tolerance) or not 0<target_relative_tolerance<1):
            raise ValueError('positive finite relative target tolerance required')
        self.target_relative_tolerance=target_relative_tolerance
        if isinstance(relative_zone_fraction,bool) or not math.isfinite(relative_zone_fraction) or not 0<relative_zone_fraction<=1:
            raise ValueError('finite fraction of the relative operating band required')
        self.relative_zone_fraction=float(relative_zone_fraction)
        if enforce_model_support and not callable(getattr(self.adapter,'support_constraints',None)):
            raise ValueError('constrained private model support required')
        if not self._flow_allowed((anchor.q1,anchor.q2)):raise ValueError('baseline outside experiment/model domain')
        self.period=sample_period_s;self.settings=feedback_settings or ResidualFeedbackSettings()
        if target_relative_tolerance is not None:
            self.settings=replace(self.settings,target_zone_fraction=self.relative_zone_fraction)
            if tracking_settings is not None:tracking_settings=replace(tracking_settings,target_zone_fraction=self.relative_zone_fraction)
        self.approach_settings=self.settings;self.tracking_settings=tracking_settings
        self.profile_phase='approach';self._profile_target=None;self._zone_observations=0
        self.actuation_profiles=copy.deepcopy(actuation_profiles)
        self.response_path=copy.deepcopy(response_path)
        if restart_model is not None and not isinstance(restart_model,RestartResidualModel):
            raise ValueError('numeric restart residual model required')
        self.restart_model=copy.deepcopy(restart_model)
        if self.restart_model is None and response_path is not None and response_path.restart_amplitude_um:
            self.restart_model=RestartResidualModel(response_path.restart_amplitude_um,response_path.restart_tau_s)
        if type(model_feedback) is not bool:raise ValueError('explicit model-feedback policy required')
        if error_gears is not None and type(error_gears) is not bool:
            raise ValueError('explicit error-gear policy required')
        self.error_gears=model_feedback if error_gears is None else error_gears
        if model_feedback and learned_residual is not None:
            raise ValueError('model observer and learned residual require a jointly validated observer design')
        self.model_observer=(OutputModelObserver(ModelObserverSettings(transient_tau_s=max(
            self.adapter.tau,self.restart_model.recovery_tau_s if self.restart_model else 0.))) if model_feedback else None)
        if type(use_mean_baseline) is not bool:raise ValueError('explicit mean-baseline policy required')
        self.use_mean_baseline=use_mean_baseline
        self.path_correction=0.
        if response_path is not None:
            if not np.allclose(response_path.origin,[anchor.q1,anchor.q2],atol=1e-7,rtol=0.):
                raise ValueError('response path origin must match fresh anchor')
            old_change=(self._historical_static_diameter(np.asarray(response_path.origin)+response_path.offset)
                        -self._historical_static_diameter(response_path.origin))
            self.path_correction=response_path.diameter_change_um-old_change
        if type(global_workpoint_search) is not bool:raise ValueError('explicit workpoint-search flag required')
        self.global_workpoint_search=global_workpoint_search
        self._workpoint_grid=None;self.last_solve_starts=0;self.last_terminal_zone_feasible=False
        self.last_solver_errors=[];self.last_incumbent_used=False
        self.dispatch_duration_s=self.settings.dispatch_time_prior_s
        self.experiment_id=experiment_id;self.model_source=model_source
        self.history=CommittedInputHistory(128)
        self.baseline_output=None;self.integral_bias=0.;self.filtered_innovation=0.
        self.baseline_completed_at=None
        self.last_observation_end=None;self.last_plan=();self.last_feedback={};self._proposal=None
        self.last_response_guard={}
        self.last_restart_evaluation={}
        self.residual_history=ResidualHistory();self.learned_residual=copy.deepcopy(learned_residual)
        if learned_residual is not None and learned_residual.nominal_kind!='steady_diameter_fopdt':
            raise ValueError('residual training nominal must match the current steady-correlation diameter dynamics')

    def _flow_allowed(self,flows: Sequence[float]) -> bool:
        return self.domain.contains(flows) and (not self.enforce_model_support or self.adapter.supports(flows))

    def reset(self) -> None:
        super().reset()
        if hasattr(self,'history'):
            self.settings=self.approach_settings
            self.profile_phase='approach';self._profile_target=None;self._zone_observations=0
            self._workpoint_grid=None;self.last_solve_starts=0;self.last_terminal_zone_feasible=False
            self.last_solver_errors=[];self.last_incumbent_used=False
            self.history=CommittedInputHistory(128)
            self.baseline_output=None;self.integral_bias=0.;self.filtered_innovation=0.
            self.baseline_completed_at=None
            self.last_observation_end=None;self.last_plan=();self.last_feedback={};self._proposal=None
            self.last_response_guard={}
            self.last_restart_evaluation={}
            self.residual_history=ResidualHistory()
            self.dispatch_duration_s=self.settings.dispatch_time_prior_s
            if self.model_observer is not None:self.model_observer=OutputModelObserver(self.model_observer.settings)

    def initialize_baseline(self,window: dict,flows: Sequence[float]) -> None:
        if self.history.records:raise ValueError('predictive baseline already initialized')
        if not self._flow_allowed(flows):raise ValueError('baseline outside experiment/model domain')
        values,_=_window(window,flows,require_steady_cv=not self.use_mean_baseline)
        if not np.allclose(flows,[self.anchor.q1,self.anchor.q2],rtol=0.,atol=1e-6):
            raise ValueError('baseline flows do not match formula anchor')
        self.baseline_output=float(values.mean())
        self.baseline_completed_at=float(window['periods'][-1]['window_end'])
        self.history.commit(AppliedInput('baseline',window['periods'][0]['source_start'],*flows))

    def _historical_static_diameter(self,flows: Sequence[float]) -> float:
        delta=flow_features(flows,self.adapter.quadratic)-flow_features(
            (self.anchor.q1,self.anchor.q2),self.adapter.quadratic)
        length=self.anchor.length_px*math.exp(float(delta@self.adapter.coefficients))
        return self.anchor.diameter(length)

    def static_diameter(self,flows: Sequence[float]) -> float:
        value=self._historical_static_diameter(flows)
        if self.response_path is not None:
            value+=self.path_correction*float((np.asarray(flows)-self.response_path.origin)@self.response_path.axis)
        if not math.isfinite(value) or value<=0:raise ValueError('invalid conditional path prediction')
        return value

    def assess_target_scope(self,target_um: float,*,grid_size: int = 31) -> dict:
        """Describe this model's conditional range without granting hardware qualification."""
        from .target_scope import assess_target_scope
        return assess_target_scope(self,target_um,grid_size=grid_size)

    def static_gradient(self,flows: Sequence[float]) -> np.ndarray:
        q=np.asarray(flows,float);r,s=flow_features(q,False)
        c=np.pad(self.adapter.coefficients,(0,5-len(self.adapter.coefficients)))
        dr=c[0]+2*c[2]*r+c[3]*s;ds=c[1]+c[3]*r+2*c[4]*s
        d=self._historical_static_diameter(q)
        delta=flow_features(q,self.adapter.quadratic)-flow_features(
            (self.anchor.q1,self.anchor.q2),self.adapter.quadratic)
        length=self.anchor.length_px*self.anchor.axial_um_per_px*math.exp(float(delta@self.adapter.coefficients))
        factor=length/(3*(length-self.anchor.width_um/3))
        gradient=d*factor*(np.array([dr,-dr])+ds*q/q.sum())/q
        if self.response_path is not None:gradient+=self.path_correction*self.response_path.axis
        return gradient

    def _response(self,elapsed):
        return -np.expm1(-np.maximum(np.asarray(elapsed)-self.adapter.delay,0.)/self.adapter.tau)

    def _committed_restart_residual(self,times,*,bounded=True):
        times=np.asarray(times,float);values=np.zeros_like(times)
        if self.restart_model is not None:
            for record in list(self.history.records)[1:]:
                age=times-record.committed_at_s
                values+=self.restart_model.kernel(age)
            if bounded:values=np.clip(values,-self.restart_model.maximum_total_um,self.restart_model.maximum_total_um)
        return values

    def predict_at(self,times: np.ndarray) -> np.ndarray:
        times=np.asarray(times,float)
        if (self.baseline_output is None or not np.isfinite(times).all()
                or np.any(times<self.history.records[0].committed_at_s)):
            raise ValueError('prediction timestamps not covered by applied input history')
        values=np.full(times.shape,self.baseline_output)
        records=list(self.history.records)
        for before,after in zip(records,records[1:]):
            values+=(self.static_diameter((after.q1,after.q2))-self.static_diameter((before.q1,before.q2)))*self._response(times-after.committed_at_s)
        return values+self._committed_restart_residual(times)

    def predict_window(self,start: float,end: float) -> float:
        if not math.isfinite(start) or not math.isfinite(end) or end<=start:
            raise ValueError('ordered finite measurement window required')
        records=list(self.history.records)
        self.predict_at(np.array([start,end])) # coverage and numeric validation
        value=float(self.baseline_output)
        def integral(z):
            z=max(0.,z);return z+self.adapter.tau*math.expm1(-z/self.adapter.tau)
        for before,after in zip(records,records[1:]):
            shift=after.committed_at_s+self.adapter.delay
            mean=(integral(end-shift)-integral(start-shift))/(end-start)
            value+=(self.static_diameter((after.q1,after.q2))-self.static_diameter((before.q1,before.q2)))*mean
        if self.restart_model is not None and self.restart_model.active:
            # Integrate a bounded residual at its actual committed restart times.
            # Split at commits: no smoothing across an input discontinuity.
            value+=self.restart_model.window_mean(start,end,[r.committed_at_s for r in records[1:]])
        return value

    def predict_model_at(self,times) -> np.ndarray:
        """Augmented-model output; nominal predictions remain available for audit."""
        nominal=self.predict_at(times)
        return nominal if self.model_observer is None else nominal+self.model_observer.forecast_at(times)

    def predict_model_window(self,start: float,end: float) -> float:
        nominal=self.predict_window(start,end)
        return nominal if self.model_observer is None else nominal+self.model_observer.forecast_window(start,end)

    def _unsettled_output_scale(self,window_start: float) -> float:
        """Conditional scale from actual inputs still responding at window start.

        This is a model-based allocation prior, not an identified confidence
        bound. Future proposals never enter this feedback learning context.
        """
        scale=0.
        records=list(self.history.records)
        for before,after in zip(records,records[1:]):
            age=max(0.,window_start-after.committed_at_s)
            change=abs(self.static_diameter((after.q1,after.q2))-self.static_diameter((before.q1,before.q2)))
            scale+=change*math.exp(-max(age-self.adapter.delay,0.)/self.adapter.tau)
            if self.restart_model is not None:
                scale+=self.restart_model.envelope(age)
        return float(min(scale,20.))

    @property
    def evidence(self) -> dict:
        return dict(controller='correlation_mpc_residual_feedback',experiment_id=self.experiment_id,
            model_source=self.model_source,measurement_domain=self.anchor.measurement_domain,
            formula_coefficients=self.adapter.coefficients.tolist(),experimental_authorized=True,
            formal_mpc_qualified=False,delay_is_measured_device_response=False,
            tau_prior_s=self.adapter.tau,delay_prior_s=self.adapter.delay,
            tracking_objective='target_zone',
            transaction_penalty_um2=self.transaction_penalty_um2,
            target_relative_tolerance=self.target_relative_tolerance,
            planned_ratio_total=[dict(q1_over_q2=float(q[0]/q[1]),total_flow_ul_min=float(sum(q))) for q in self.last_plan],
            target_zone_half_width_um=self.config.diameter_deadband*self.settings.target_zone_fraction,
            acceptance_half_width_um=self.config.diameter_deadband,
            profile_phase=self.profile_phase,active_control_settings=asdict(self.settings),
            actuation_grid_previewed=self.actuation_profiles is not None,
            global_workpoint_search=self.global_workpoint_search,solver_initializations=self.last_solve_starts,
            terminal_zone_numerically_feasible=self.last_terminal_zone_feasible,
            solver_errors=list(self.last_solver_errors),feasible_incumbent_used=self.last_incumbent_used,
            historical_hull_limits_exploration=self.enforce_model_support,applied_commands=len(self.history.records)-1,
            model_library=getattr(self.adapter,'library_lineage',None),
            learned_residual_loaded=self.learned_residual is not None,
            learned_weight=self.settings.learned_weight,dispatch_time_prior_s=self.settings.dispatch_time_prior_s,
            dispatch_duration_used_s=self.dispatch_duration_s,
            planned_command_spacing_s=self.period+self.settings.restart_exclusion_s+self.dispatch_duration_s,
            integral_compensation_um=self.integral_bias,last_feedback=dict(self.last_feedback),
            response_guard=dict(self.last_response_guard),
            observed_response_path=asdict(self.response_path) if self.response_path else None,
            baseline_policy='valid_period_means' if self.use_mean_baseline else 'steady_cv',
            restart_model=asdict(self.restart_model) if self.restart_model else None,
            feedback_mode='model_observer' if self.model_observer else 'residual_pi',
            error_gears_enabled=self.error_gears,
            model_observer=self.model_observer.evidence if self.model_observer else None,
            forecast_statistic='period_mean' if self.restart_model else 'point',
            planned_restart_evaluation=dict(self.last_restart_evaluation))

    def _response_guard_reason(self,item,nominal,end,eligible):
        # A nonmonotone curve can initially move away from the target. Keep
        # discrepancy evidence, but never latch a direction-based action veto.
        self.last_response_guard=dict(active=False,reason='',diagnostic_only=True,
            observed_change_um=item.current_diameter_um-self.baseline_output,
            nominal_change_um=nominal-self.baseline_output,
            residual_um=item.current_diameter_um-nominal,feedback_eligible=eligible,
            requires_new_baseline=False,channel_gains_identified=False)
        return ''

    def _frozen(self,item,reason):
        return PIDCommand(item.current_q1,item.current_q2,0.,0.,True,False,reason,
            control_mode='PREDICTIVE_FEEDBACK',control_owner='CORRELATION_MPC_FEEDBACK',frame_id=item.frame_id)

    def _update_model_parameters(self,item,start: float,end: float,now: float) -> None:
        """Extension point after source/history validation and before MPC planning."""

    def propose_at(self,item: PIDInput,*,window_start: float,window_end: float,
                   decision_at: float) -> tuple[PredictiveFeedbackController,PIDCommand]:
        candidate=copy.deepcopy(self)
        return candidate,candidate._update_at(item,window_start,window_end,decision_at)

    def update_input(self,item: PIDInput) -> PIDCommand:
        return self._frozen(item,'predictive feedback requires an explicit measurement time window')

    def propose_input(self,item: PIDInput) -> tuple[PredictiveFeedbackController,PIDCommand]:
        candidate=copy.deepcopy(self)
        return candidate,candidate.update_input(item)

    def forecast_times(self) -> np.ndarray:
        """One time grid for MPC output and any learned forecast increment."""
        n=self.settings.horizon
        end=max(n*self.period,self.settings.minimum_prediction_horizon_s)
        if (self.global_workpoint_search and self.adapter.quadratic) or self.restart_model is not None:
            spacing=self.period+self.settings.restart_exclusion_s+self.dispatch_duration_s
            tau=max(self.adapter.tau,self.restart_model.recovery_tau_s if self.restart_model else 0.)
            end=max(end,self.dispatch_duration_s+(n-1)*spacing+self.adapter.delay+3*tau)
        return np.linspace(self.period,end,n)

    def commit_applied(self,transaction_id: str,completed_at: float,actual: Sequence[float]) -> None:
        if (self._proposal is None or completed_at<self._proposal['decision_at'] or not self._flow_allowed(actual)
                or (self.response_path is not None and not self.response_path.contains(actual))
                or np.max(abs(np.asarray(actual)-self._proposal['flows']))>.5
                or len(self.history.records)>=128):
            raise ValueError('invalid, unverified or out-of-order predictive transaction')
        self.history.commit(AppliedInput(str(transaction_id),completed_at,*actual))
        self.dispatch_duration_s=completed_at-self._proposal['decision_at']
        self._proposal=None

    def _update_at(self,item,start,end,now):
        reason=self._validate_input(item)
        mean_noise=item.measurement_mean_noise_um
        invalid_mean_noise=(mean_noise is not None and
            (isinstance(mean_noise,bool) or not isinstance(mean_noise,(int,float))
             or not math.isfinite(mean_noise) or mean_noise<=0))
        if (reason or not item.system_running or not math.isfinite(item.dt)
                or item.frame_id<=0 or (self._last_frame_id is not None and item.frame_id<=self._last_frame_id)
                or not all(math.isfinite(v) for v in (start,end,now,item.measurement_noise_est))
                or invalid_mean_noise or not start<end<=now or item.measurement_noise_est<0 or not self.history.records
                or len(self.history.records)>=128
                or (self.last_observation_end is not None and start<self.last_observation_end)):
            return self._frozen(item,reason or 'fresh timestamped observation required')
        flow=np.array([item.current_q1,item.current_q2],float);latest=self.history.records[-1]
        if not self._flow_allowed(flow) or not np.allclose(flow,[latest.q1,latest.q2],rtol=0.,atol=1e-6):
            return self._frozen(item,'current flows differ from verified command history')
        try:
            if self.target_relative_tolerance is not None:
                self.config.diameter_deadband=item.target_diameter_um*self.target_relative_tolerance
            before_parameter_update=self.predict_model_window(start,end)
            self._update_model_parameters(item,start,end,now)
            if self.tracking_settings is not None:
                if self._profile_target!=item.target_diameter_um:
                    self._profile_target=item.target_diameter_um;self._zone_observations=0
                    self.profile_phase='approach';self.settings=self.approach_settings
                if abs(item.current_diameter_um-item.target_diameter_um)<=self.config.diameter_deadband:
                    self._zone_observations+=1
                else:self._zone_observations=0
                if self._zone_observations>=3:
                    self.profile_phase='tracking';self.settings=self.tracking_settings
            nominal=self.predict_window(start,end)
            # Wave width changes observer authority continuously; it does not
            # reject valid mean measurements because droplets fluctuate.
            # Droplet CV describes the distribution, not uncertainty of its
            # period mean. Estimate unexplained mean noise from past prediction
            # residuals; never divide by duplicated camera-frame counts.
            previous=np.array([r[1] for r in self.residual_history.rows])
            noise=(max(.25,1.4826*float(np.median(abs(previous-np.median(previous)))))
                   if len(previous)>=3 else max(.25,min(1.,item.current_diameter_um*item.measurement_noise_est/100.)))
            if mean_noise is not None:noise=float(mean_noise)
            authority=1./(1.+noise*noise)
            eligible=len(self.history.records)==1 or start>=latest.committed_at_s+self.settings.restart_exclusion_s
            raw_residual=item.current_diameter_um-nominal
            recent=np.r_[previous[-2:],raw_residual] if eligible else np.asarray([raw_residual])
            control_residual=float(np.median(recent)) if self.global_workpoint_search else raw_residual
            innovation=control_residual-self.integral_bias
            filtered=(1-self.settings.innovation_smoothing)*self.filtered_innovation+self.settings.innovation_smoothing*np.clip(
                innovation,-self.settings.innovation_limit_um,self.settings.innovation_limit_um)
            eligible=len(self.history.records)==1 or start>=latest.committed_at_s+self.settings.restart_exclusion_s
            integral=self.integral_bias
            if eligible:
                dt=min(end-start,item.integration_dt if item.integration_dt is not None else end-start)
                integral=float(np.clip(integral+self.settings.integral_per_second*dt*authority*filtered,
                    -self.settings.compensation_limit_um,self.settings.compensation_limit_um))
            correction=integral+(self.settings.proportional*authority*filtered if eligible else 0.)
            residual_history=copy.deepcopy(self.residual_history)
            if eligible:residual_history.add(end,item.current_diameter_um-nominal)
            observer_before=self.model_observer
            observer=copy.deepcopy(observer_before)
            prior_model_mean=nominal
            if observer is not None:
                prior_model_mean=self.predict_model_window(start,end)
                if eligible:observer.observe(start,end,raw_residual,noise,
                    transient_uncertainty_um=self._unsettled_output_scale(start))
                # The estimator updates the prediction model. MPC alone
                # selects flows; do not add a second PI correction afterward.
                integral=0.;filtered=0.;correction=0.
                innovation=raw_residual-(prior_model_mean-nominal)
            learned=np.zeros(self.settings.horizon)
            if self.learned_residual is not None and len(residual_history.rows)>=3:
                for i,horizon in enumerate(self.forecast_times()):
                    # Training labels cover only these two forecast horizons.
                    # Do not repeat a 30s estimate across an 80s prediction.
                    if not any(math.isclose(horizon,h) for h in (10.,30.)):
                        continue
                    nominal_change=float(self.predict_at(np.array([now+horizon]))[0])-nominal
                    features=residual_history.features(nominal_change=nominal_change,horizon_s=horizon)
                    # The learned label is relative to the residual EMA, while
                    # the MPC already includes PI compensation. Align them
                    # before adding a bounded increment to avoid double bias.
                    forecast=residual_history.ema+float(self.learned_residual.predict_increment(features))
                    increment=forecast-correction
                    learned[i]=self.settings.learned_weight*np.clip(increment,
                        -self.settings.learned_increment_limit_um,self.settings.learned_increment_limit_um)
            self.model_observer=observer
            try:
                guard_reason=self._response_guard_reason(item,nominal,end,eligible)
                if guard_reason:
                    plan=tuple(tuple(flow) for _ in range(self.settings.horizon))
                    times=self.forecast_times()
                    prediction=self.predict_model_at(now+times)+correction+learned
                    command=PIDCommand(*map(float,flow),item.target_diameter_um-item.current_diameter_um,
                        0.,False,False,guard_reason,control_mode='PREDICTIVE_FEEDBACK',
                        control_owner='CORRELATION_MPC_FEEDBACK',frame_id=item.frame_id,
                        mpc_prediction_um=tuple(map(float,prediction)),mpc_horizon_s=float(times[-1]))
                    self.last_terminal_zone_feasible=False
                else:
                    command,plan,prediction=self._solve(item,flow,now,correction+learned)
            finally:
                self.model_observer=observer_before
            if command.freeze_feedback:return command
            self.model_observer=observer
            self.integral_bias=integral
            if eligible:self.filtered_innovation=float(filtered)
            self.last_observation_end=end;self._last_frame_id=item.frame_id;self.last_plan=plan
            self.residual_history=residual_history
            self.last_feedback=dict(nominal_window_mean_um=nominal,measured_window_mean_um=item.current_diameter_um,
                model_window_mean_before_current_feedback_um=before_parameter_update,
                residual_before_current_feedback_um=item.current_diameter_um-before_parameter_update,
                prediction_residual_um=item.current_diameter_um-nominal,control_residual_um=control_residual,
                residual_smoothing_periods=len(recent) if self.global_workpoint_search else 1,innovation_after_compensation_um=innovation,
                filtered_innovation_um=float(filtered),feedback_eligible=eligible,noise_authority=authority,
                residual_mean_noise_um=noise,droplet_cv_percent=item.measurement_noise_est,
                mean_noise_source='explicit_window_mean_um' if mean_noise is not None else 'legacy_cv_and_residuals',
                compensation_um=correction,pending_command_count=len(self.history.records)-1,
                learned_horizon_increment_um=learned.tolist(),
                prior_model_window_mean_um=prior_model_mean,
                feedback_mode='model_observer' if observer else 'residual_pi',
                model_horizon_correction_um=(observer.forecast_at(now+self.forecast_times()).tolist() if observer else None),
                historical_model_supported=self.adapter.supports(flow))
            self._proposal=None if guard_reason else dict(flows=np.array([command.q1,command.q2]),decision_at=now)
            command.mpc_model_residual_um=innovation;command.mpc_offset_um=correction
            command.p_term=correction-integral;command.i_term=integral
            if observer is not None:command.mpc_offset_um=float(observer.forecast_at(now))
            return command
        except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError) as exc:
            return self._frozen(item,f'predictive feedback numerical failure: {exc}')

    def _solve(self,item,flow,now,correction):
        self.last_restart_evaluation={}
        n=self.settings.horizon;step=self.domain.max_step
        command_spacing=self.period+self.settings.restart_exclusion_s+self.dispatch_duration_s
        times=self.forecast_times()
        restart=self.restart_model if self.restart_model is not None and self.restart_model.active else None
        dispatch_times=self.dispatch_duration_s+np.arange(n)*command_spacing
        evaluation_times=times
        averaging=np.eye(n)
        if self.restart_model is not None:
            # The feedback value is a period mean. Integrate the planned curve
            # over the same duration instead of comparing it with a point on
            # a restart peak. Split quadrature at every causal discontinuity.
            cuts=np.r_[dispatch_times,[r.committed_at_s-now for r in list(self.history.records)[1:]]]
            nodes,quadrature_weights=np.polynomial.legendre.leggauss(8)
            samples=[];rows=[];weights_by_row=[]
            for i,end in enumerate(times):
                start=end-self.period
                edges=np.r_[start,np.unique(cuts[(cuts>start)&(cuts<end)]),end]
                for a,b in zip(edges,edges[1:]):
                    samples.extend((a+b)/2+(b-a)*nodes/2)
                    rows.extend([i]*len(nodes));weights_by_row.extend((b-a)/(2*self.period)*quadrature_weights)
            evaluation_times=np.asarray(samples)
            averaging=np.zeros((n,len(samples)))
            averaging[rows,np.arange(len(samples))]=weights_by_row
        free=self.predict_model_at(now+evaluation_times)
        hold_prediction=averaging@free+correction
        gear=(select_action_gear(item.target_diameter_um-item.current_diameter_um,
            item.target_diameter_um-float(hold_prediction[-1]),step,self.config.diameter_deadband,
            self._unsettled_output_scale(now)>.1) if self.error_gears else None)
        first_limit=gear.maximum_step if gear else step
        past_restart=self._committed_restart_residual(now+evaluation_times,bounded=False)
        free_nominal=free-self._committed_restart_residual(now+evaluation_times)
        restart_kernel=(restart.kernel(evaluation_times[:,None]-self.dispatch_duration_s-
            np.arange(n)[None,:]*command_spacing) if restart else np.zeros((n,n)))
        response=self._response(evaluation_times[:,None]-self.dispatch_duration_s-np.arange(n)[None,:]*command_spacing)
        # Causality follows actual forecast/dispatch times, not matrix indices.
        # With a long prediction horizon, future commands can affect samples
        # above the diagonal; a triangular mask would remove real responses.
        weights=response.copy();weights[:,:-1]-=response[:,1:]
        nominal=self.static_diameter(flow)
        # Objective, Jacobian and scenario branches revisit identical flow
        # points within one solve. Keep this cache local to the frozen model
        # and anchor; a new observation or solve starts with an empty cache.
        @lru_cache(maxsize=256)
        def static_at(point):return self.static_diameter(point)
        @lru_cache(maxsize=256)
        def gradient_at(point):return self.static_gradient(point)
        cumulative=np.kron(np.tril(np.ones((n,n))),np.eye(2))
        gaps=np.kron(np.eye(n),[[1.,-1.]])@cumulative
        total=np.kron(np.eye(n),[[1.,1.]])@cumulative
        constraint=LinearConstraint(np.vstack((cumulative,gaps,total)),
            np.r_[np.tile(self.domain.lower-flow,n),
                  np.full(n,self.domain.minimum_gap-flow[0]+flow[1]),np.full(n,-np.inf)],
            np.r_[np.tile(self.domain.upper-flow,n),np.full(n,np.inf),
                  np.full(n,self.domain.total_max-flow.sum())])
        constraints=[constraint]
        if self.enforce_model_support:
            matrix,lower,upper=self.adapter.support_constraints()
            equal=np.isfinite(lower)&np.isfinite(upper)&(abs(lower-upper)<1e-10)
            for mask in (equal,~equal):
                if np.any(mask):
                    selected=matrix[mask]
                    constraints.append(LinearConstraint(np.kron(np.eye(n),selected)@cumulative,
                        np.tile(lower[mask]-selected@flow,n),np.tile(upper[mask]-selected@flow,n)))
        if self.response_path is not None:
            path=self.response_path
            normals=np.kron(np.eye(n),path.normal[None,:])@cumulative
            axes=np.kron(np.eye(n),path.axis[None,:])@cumulative
            offset=flow-np.asarray(path.origin)
            constraints.append(LinearConstraint(np.vstack((normals,axes)),
                np.r_[np.full(n,-path.tube_ul_min-offset@path.normal),np.full(n,path.coordinate_bounds[0]-offset@path.axis)],
                np.r_[np.full(n,path.tube_ul_min-offset@path.normal),np.full(n,path.coordinate_bounds[1]-offset@path.axis)]))
        bounds=np.full(2*n,step);bounds[:2]=first_limit
        def outputs(moves,exact_first=False,active_first=False,future_scale=1.):
            plan=flow+(cumulative@moves).reshape(n,2)
            effective=plan.copy()
            if exact_first and self.actuation_profiles is not None:
                effective[0]=preview_encoded(plan[0],self.actuation_profiles)
            values=np.array([static_at(tuple(q)) for q in effective])
            prediction=free+weights@values-response[:,0]*nominal
            if restart:
                increments=np.diff(np.vstack((flow,effective)),axis=0)
                activity,_=restart.activity(increments)
                if exact_first:activity[0]=float(np.max(abs(effective[0]-flow))>1e-8)
                elif active_first:activity[0]=1.
                prediction=free_nominal+weights@values-response[:,0]*nominal+np.clip(
                    past_restart+future_scale*restart_kernel@activity,-restart.maximum_total_um,restart.maximum_total_um)
            return averaging@prediction,plan
        def zone_error(prediction):
            error=prediction+correction-item.target_diameter_um
            # Leave an engineering margin inside the reported tolerance:
            # holding exactly at its edge would let small waves cross it.
            width=self.config.diameter_deadband*self.settings.target_zone_fraction
            return np.sign(error)*np.maximum(abs(error)-width,0.)
        def objective(moves,exact_first=False,active_first=False):
            scales=(0.,1.) if restart else (1.,)
            costs=[]
            for scale in scales:
                y,_=outputs(moves,exact_first,active_first,scale);error=zone_error(y);costs.append(float(error@error))
            # Do not reward widening the difference between disturbance
            # scenarios: only an improvement of the worse trajectory counts.
            error_cost=max(costs)
            # A small physical change still requires a complete pump transaction.
            # Charge saturated activity per planned move, with a smooth 0.1 uL/min
            # transition for optimization. Actual encoding is checked afterwards.
            activity=-np.expm1(-np.sum(moves.reshape(n,2)**2,axis=1)/.01)
            if exact_first or active_first:
                activity[0]=float(active_first or np.max(abs(moves[:2]))>1e-8)
            return float(error_cost+self.settings.move_weight*np.sum((moves/step)**2)
                         +self.transaction_penalty_um2*np.sum(activity))
        def jacobian(moves,active_first=False):
            y,plan=outputs(moves,active_first=active_first)
            gradients=np.array([gradient_at(tuple(q))@cumulative[2*i:2*i+2] for i,q in enumerate(plan)])
            nominal_jacobian=averaging@weights@gradients
            costs=[];derivatives=[]
            scales=(0.,1.) if restart else (1.,)
            activity_jacobian=None
            if restart:
                activity,derivative=restart.activity(moves.reshape(n,2))
                if active_first:activity[0]=1.;derivative[0]=0.
                activity_jacobian=np.zeros((n,2*n))
                for i in range(n):activity_jacobian[i,2*i:2*i+2]=derivative[i]
            for scale in scales:
                prediction,_=outputs(moves,active_first=active_first,future_scale=scale)
                error=zone_error(prediction);output_jacobian=nominal_jacobian.copy()
                if restart:
                    raw=past_restart+scale*restart_kernel@activity
                    mask=(abs(raw)<restart.maximum_total_um).astype(float)
                    output_jacobian+=averaging@(scale*mask[:,None]*(restart_kernel@activity_jacobian))
                costs.append(float(error@error));derivatives.append(2*output_jacobian.T@error)
            activity_gradient=(2*moves.reshape(n,2)/.01*np.exp(
                -np.sum(moves.reshape(n,2)**2,axis=1)[:,None]/.01)).ravel()
            if active_first:activity_gradient[:2]=0.
            return (derivatives[int(np.argmax(costs))]+2*self.settings.move_weight*moves/step**2
                    +self.transaction_penalty_um2*activity_gradient)
        initial=np.zeros(2*n)
        if len(self.last_plan)==n:
            shifted=np.vstack((self.last_plan[1:],self.last_plan[-1]))
            warm=np.diff(np.vstack((flow,shifted)),axis=0).ravel()
            if np.max(abs(warm))<=step and np.max(abs(warm[:2]))<=first_limit and all(self._flow_allowed(q) for q in shifted):
                initial=warm
        starts=[initial]
        if np.max(abs(initial))>1e-10:starts.append(np.zeros(2*n))
        if self.global_workpoint_search and self.adapter.quadratic:
            effective_target=item.target_diameter_um-float(np.asarray(correction).ravel()[-1])
            if self.model_observer is not None:effective_target-=self.model_observer.bias_um
            effective_target-=self.baseline_output-self.static_diameter((self.anchor.q1,self.anchor.q2))
            if self._workpoint_grid is None:
                pool=[np.array([a,b]) for a in np.linspace(self.domain.q1_min,self.domain.q1_max,25)
                      for b in np.linspace(self.domain.q2_min,self.domain.q2_max,25) if self._flow_allowed((a,b))]
                pool.extend(np.array([2*b,b]) for b in np.linspace(self.domain.q2_min,self.domain.q2_max,33)
                            if self._flow_allowed((2*b,b)))
                if self.response_path is not None:pool=self.response_path.candidates(self.domain)
                if self.enforce_model_support:
                    pool=[q for q in pool if self._flow_allowed(q)]
                    pool.extend(q for q in self.adapter.private_points if self._flow_allowed(q))
                    pool.append(flow.copy())
                self._workpoint_grid=(np.asarray(pool),np.array([self.static_diameter(q) for q in pool]))
            pool,values=self._workpoint_grid
            travel=np.max(abs(pool-flow),axis=1)/step
            order=np.argsort(abs(values-effective_target)+.005*travel)
            goals=[]
            for index in order:
                goal=pool[index]
                if all(np.linalg.norm(self.domain.normalize(goal)-self.domain.normalize(q))>.15 for q in goals):
                    goals.append(goal)
                    if len(goals)==3:break
            for goal in goals:
                path=[];q=flow
                for i in range(n):
                    delta=self.domain.next_step(q,goal)-q
                    if i==0 and np.max(abs(delta))>first_limit:delta*=first_limit/np.max(abs(delta))
                    q=q+delta;path.append(q)
                starts.append(np.diff(np.vstack((flow,path)),axis=0).ravel())
        self.last_solve_starts=1;self.last_solver_errors=[];self.last_incumbent_used=False
        def optimize(seed, constraints, iterations,active_first=False):
            try:
                fun=(lambda moves:objective(moves,active_first=True)) if active_first else objective
                jac=(lambda moves:jacobian(moves,True)) if active_first else jacobian
                result=minimize(fun,seed,jac=jac,bounds=Bounds(-bounds,bounds),constraints=constraints,
                    method='SLSQP',options={'maxiter':iterations,'ftol':1e-8})
                if not result.success:self.last_solver_errors.append(str(result.message))
                return result
            except (ValueError,FloatingPointError,OverflowError) as exc:
                self.last_solver_errors.append(str(exc))
                return OptimizeResult(success=False,x=seed,nit=0,message=str(exc))
        def incumbent(seed):
            return OptimizeResult(success=True,x=seed.copy(),nit=0,from_incumbent=True)
        def feasible(result):
            return (result.success and np.isfinite(result.x).all() and np.max(abs(result.x))<=step+1e-7
                    and np.max(abs(result.x[:2]))<=first_limit+1e-7
                    and all(self._flow_allowed(q) and (self.response_path is None or self.response_path.contains(q)) for q in outputs(result.x)[1]))
        solutions=[optimize(initial,constraints,100)]
        solutions.extend(incumbent(seed) for seed in starts if feasible(incumbent(seed)))
        self.last_terminal_zone_feasible=False
        if self.global_workpoint_search and self.adapter.quadratic:
            # Seek an endpoint in the accepted steady target zone, then optimize
            # its dynamic approach. A short local solve otherwise prefers a
            # nearby valley even when a reachable endpoint exists beyond it.
            lower=effective_target-self.config.diameter_deadband
            upper=effective_target+self.config.diameter_deadband
            def terminal_output(moves):
                endpoint=flow+(cumulative@moves).reshape(n,2)[-1]
                return static_at(tuple(endpoint))
            def terminal_jacobian(moves):
                endpoint=flow+(cumulative@moves).reshape(n,2)[-1]
                return gradient_at(tuple(endpoint))@cumulative[-2:]
            terminal=NonlinearConstraint(terminal_output,lower,upper,jac=terminal_jacobian)
            # Avoid repeatedly solving an impossible sampled-model terminal
            # request. This does not reject the target or certify plant range.
            range_overlaps_zone=values.min()<=upper and values.max()>=lower
            terminal_solutions=([optimize(seed,[*constraints,terminal],80) for seed in starts]
                if range_overlaps_zone else [])
            terminal_solutions.extend(incumbent(seed) for seed in starts if feasible(incumbent(seed)))
            terminal_solutions=[s for s in terminal_solutions if feasible(s)
                and lower-1e-6<=terminal_output(s.x)<=upper+1e-6]
            self.last_solve_starts+=len(starts)
            if terminal_solutions:
                solutions=terminal_solutions;self.last_terminal_zone_feasible=True
        if restart or self.transaction_penalty_um2:
            # Solve an actual first restart separately. Otherwise a continuous
            # activity approximation can hide its cost in tiny virtual moves.
            minimum=min(step,restart.activity_scale_ul_min if restart else .1)
            def first_norm(moves):return float(moves[:2]@moves[:2])
            def first_norm_jac(moves):return np.r_[2*moves[:2],np.zeros(2*n-2)]
            first_restart=NonlinearConstraint(first_norm,minimum**2,np.inf,jac=first_norm_jac)
            direction=(np.asarray(self.response_path.offset) if self.response_path else self.static_gradient(flow))
            direction=direction/max(np.max(abs(direction)),1e-9)*min(step,max(.5,minimum))
            active_seeds=list(starts)
            active_seeds.extend(np.r_[sign*direction,np.zeros(2*n-2)] for sign in (-1.,1.))
            active_seeds=[seed for seed in active_seeds if first_norm(seed)>=minimum**2-1e-9
                and feasible(incumbent(seed))]
            active_constraints=[*constraints,first_restart]
            if self.last_terminal_zone_feasible:active_constraints.append(terminal)
            # More than one separated seed preserves nonmonotone alternatives.
            for seed in active_seeds[:4]:
                self.last_solve_starts+=1
                result=optimize(seed,active_constraints,100,True)
                if (feasible(result) and first_norm(result.x)>=minimum**2-1e-7
                        and (not self.last_terminal_zone_feasible
                             or lower-1e-6<=terminal_output(result.x)<=upper+1e-6)):
                    solutions.append(result)
        minimum_response=0.
        if gear is not None and gear.minimum_step>0:
            # Four linear branches implement |first increment|_infinity >=
            # the gear minimum. Reoptimize the complete nonmonotone trajectory;
            # no gradient sign or external fixed flow increment is imposed.
            vertices=first_action_vertices(flow,self.domain,self.response_path,first_limit)
            if self.enforce_model_support:
                vertices=[q for q in vertices if self._flow_allowed(q)]
                for point in self.adapter.private_points:
                    delta=point-flow
                    point=flow+delta*min(1.,first_limit/max(float(np.max(abs(delta))),1e-10))
                    if self._flow_allowed(point):vertices.append(point)
            vertex_seeds=[np.r_[point-flow,np.zeros(2*n-2)] for point in vertices]
            excursion=max((abs(static_at(tuple(point))-nominal) for point in vertices),default=0.)
            minimum_response=excursion*gear.minimum_step/first_limit
            def first_response_squared(moves):
                delta=static_at(tuple(flow+moves[:2]))-nominal
                return delta*delta
            def first_response_jacobian(moves):
                point=tuple(flow+moves[:2]);delta=static_at(point)-nominal
                return np.r_[2*delta*gradient_at(point),np.zeros(2*n-2)]
            response_admission=NonlinearConstraint(first_response_squared,minimum_response**2,np.inf,
                jac=first_response_jacobian)
            for axis in (0,1):
                for sign in (-1.,1.):
                    row=np.zeros(2*n);row[axis]=sign
                    branch=LinearConstraint(row,gear.minimum_step,np.inf)
                    seeds=[s for s in [*starts,*vertex_seeds]
                        if s[axis]*sign>=gear.minimum_step-1e-7 and feasible(incumbent(s))
                        and first_response_squared(s)>=minimum_response**2-1e-9]
                    if not seeds:continue
                    seed=min(seeds,key=lambda s:objective(s,bool(restart)))
                    branch_constraints=[*constraints,branch,response_admission]
                    if self.last_terminal_zone_feasible:branch_constraints.append(terminal)
                    result=optimize(seed,branch_constraints,100,bool(restart))
                    self.last_solve_starts+=1
                    if (feasible(result) and result.x[axis]*sign>=gear.minimum_step-1e-7
                            and first_response_squared(result.x)>=minimum_response**2-1e-8):
                        solutions.append(result)
            # A small remaining distance to a declared boundary is still usable.
            solutions.extend(incumbent(s) for s in vertex_seeds if feasible(incumbent(s)))
        valid=[s for s in solutions if feasible(s)]
        if not valid:
            return self._frozen(item,'predictive solve did not converge'),(),()
        solved=min(valid,key=lambda s:objective(s.x,bool(restart) or bool(self.transaction_penalty_um2)))
        self.last_incumbent_used=bool(solved.get('from_incumbent',False))
        y,plan=outputs(solved.x)
        if (not all(self._flow_allowed(q) for q in plan)
                or np.max(abs(np.diff(np.vstack((flow,plan)),axis=0)))>step+1e-7):
            return self._frozen(item,'predictive solution outside experiment envelope'),(),()
        if self.actuation_profiles is not None and not self.error_gears:
            encoded=np.asarray(preview_encoded(plan[0],self.actuation_profiles))
            noop=np.max(abs(encoded-flow))<1e-8
            needs_allocation=noop or not self._flow_allowed(encoded) or np.max(abs(encoded-plan[0]))>.5
            if self.response_path is not None and not self.response_path.contains(encoded):needs_allocation=True
            options=([tuple(flow)] if noop else encoded_neighborhood(flow,plan[0],self.actuation_profiles,self.domain)) if needs_allocation else []
            if self.response_path is not None:options=[q for q in options if self.response_path.contains(q)]
            if self.enforce_model_support:options=[q for q in options if self._flow_allowed(q)]
            if needs_allocation and not options:
                return self._frozen(item,'no encoded first move inside declared constraints'),(),()
            allocated=[]
            for first in options:
                revised=[np.asarray(first)]
                for goal in plan[1:]:revised.append(self.domain.next_step(revised[-1],goal))
                moves=np.diff(np.vstack((flow,revised)),axis=0).ravel()
                if feasible(incumbent(moves)):allocated.append((objective(moves,bool(restart)),moves))
            if allocated:
                _,moves=min(allocated,key=lambda row:row[0])
                y,plan=outputs(moves)
            elif needs_allocation:
                return self._frozen(item,'no encoded plan inside declared constraints'),(),()
        if self.error_gears:
            # A first-step hold earns only the true all-hold forecast. Future
            # virtual moves must never make an indefinitely deferred action win.
            hold=np.zeros(2*n);hold_cost=objective(hold,True)
            candidates=[];deferred=0;rejected_small=0
            def admits(first):
                nonlocal rejected_small
                delta=np.asarray(first)-flow;magnitude=float(np.max(abs(delta)))
                if magnitude<1e-8:return False
                if magnitude>first_limit+1e-7 or not self._flow_allowed(first):return False
                if self.response_path is not None and not self.response_path.contains(first):return False
                if gear.minimum_step>magnitude+1e-7:
                    extended=flow+delta*(gear.minimum_step/magnitude)
                    boundary=(not self._flow_allowed(extended) or
                        (self.response_path is not None and not self.response_path.contains(extended)))
                    if not boundary:rejected_small+=1;return False
                elif abs(static_at(tuple(first))-nominal)<minimum_response*.98-1e-7:
                    # Two channels can cancel, or a channel can be weak here.
                    # Flow distance alone is not a meaningful correction gear.
                    rejected_small+=1;return False
                return True
            for result in valid:
                raw_plan=outputs(result.x)[1]
                if self.actuation_profiles is not None:
                    nearest=np.asarray(preview_encoded(raw_plan[0],self.actuation_profiles))
                    options=[nearest]
                    if not admits(nearest):
                        options.extend(encoded_neighborhood(flow,raw_plan[0],self.actuation_profiles,self.domain))
                else:options=[raw_plan[0]]
                if np.max(abs(np.asarray(options[0])-flow))<1e-8:
                    if np.max(abs(raw_plan-flow))>1e-7:deferred+=1
                for first in options:
                    if not admits(first):continue
                    revised=[np.asarray(first)]
                    for goal in raw_plan[1:]:revised.append(self.domain.next_step(revised[-1],goal))
                    moves=np.diff(np.vstack((flow,revised)),axis=0).ravel()
                    # Reallocation can leave a narrow path. Validate the entire
                    # sequence again rather than just its encoded first point.
                    if feasible(incumbent(moves)):
                        candidates.append((objective(moves,True),moves,result))
            best=min(candidates,key=lambda row:row[0]) if candidates else None
            moved=best is not None and best[0]<hold_cost-1e-9
            selected=best[1] if moved else hold
            if moved:solved=best[2]
            y,plan=outputs(selected,True)
            magnitude=float(np.max(abs(plan[0]-flow)))
            reason=('improving_immediate_action' if moved else
                'committed_input_predicted_to_reach_band' if gear.name=='await_response' else
                'hold_prediction_within_target_band' if gear.name=='fine' and gear.predicted_hold_gap_um<=self.config.diameter_deadband else
                'no_improving_immediate_action_in_declared_model_domain')
            self.last_restart_evaluation=dict(move_cost=best[0] if best else None,hold_cost=hold_cost,
                selected='move' if moved else 'hold',decision_reason=reason,
                gear=asdict(gear),actual_first_step_ul_min=magnitude,
                minimum_first_response_um=minimum_response,
                actual_first_response_um=self.static_diameter(plan[0])-nominal,
                boundary_limited=bool(moved and magnitude<gear.minimum_step-1e-7),
                deferred_plans_excluded=deferred,small_actions_excluded=rejected_small,
                actionable_candidates=len(candidates),future_only_improvement_credited=False,
                first_restart_encoded=self.actuation_profiles is not None,first_restart_exact=True,
                prospective_restarts_in_prediction=bool(restart),
                future_restart_cost_branches=['none','fitted'] if restart else ['none'],
                forecast_statistic='period_mean' if self.restart_model else 'point',forecast_window_s=self.period,
                selected_plan=plan.tolist())
        elif restart or self.transaction_penalty_um2:
            moves=np.diff(np.vstack((flow,plan)),axis=0).ravel()
            hold=np.zeros(2*n)
            move_cost=objective(moves,True);hold_cost=objective(hold,True)
            selected=hold if hold_cost<=move_cost+1e-9 or np.max(abs(moves[:2]))<1e-8 else moves
            y,plan=outputs(selected,True)
            self.last_restart_evaluation=dict(move_cost=move_cost,hold_cost=hold_cost,
                selected='hold' if np.max(abs(plan[0]-flow))<1e-8 else 'move',
                first_restart_encoded=self.actuation_profiles is not None,first_restart_exact=True,
                prospective_restarts_in_prediction=bool(restart),
                future_restart_cost_branches=['none','fitted'] if restart else ['none'],
                transaction_penalty_um2=self.transaction_penalty_um2,
                future_only_improvement_credited=False,
                forecast_statistic='period_mean' if restart else 'point',forecast_window_s=self.period)
        self.last_incumbent_used=bool(solved.get('from_incumbent',False))
        if self.global_workpoint_search and self.adapter.quadratic:
            self.last_terminal_zone_feasible=lower-1e-6<=self.static_diameter(plan[-1])<=upper+1e-6
        q=plan[0]
        return (PIDCommand(*map(float,q),item.target_diameter_um-item.current_diameter_um,
            float(np.linalg.norm(q-flow)),False,False,'correlation MPC with command-history prediction and residual feedback',
            control_mode='PREDICTIVE_FEEDBACK',control_owner='CORRELATION_MPC_FEEDBACK',frame_id=item.frame_id,
            mpc_prediction_um=tuple(map(float,y+correction)),mpc_horizon_s=float(times[-1]),
            mpc_solver_iterations=int(solved.nit)),tuple(map(tuple,plan)),y)
