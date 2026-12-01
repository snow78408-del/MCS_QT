"""Causal, controller-local response updating from acknowledged offline actions."""
from __future__ import annotations

import math
from collections import deque
import copy

import numpy as np

from .neural_prior import GaussianBelief


class OnlineSteadyBelief:
    def __init__(self, model: dict, time_constants_s, step_s: float, *,
                 response_delays_s=(0.,), review_outliers=True, disturbance_std_log=0.):
        if (not math.isfinite(step_s) or step_s<=0 or not time_constants_s
                or any(not math.isfinite(t) or t<=0 for t in time_constants_s)
                or not response_delays_s or len(set(response_delays_s))!=len(response_delays_s)
                or any(not math.isfinite(d) or not 0<=d<=120
                    or not math.isclose(d/step_s,round(d/step_s),abs_tol=1e-8) for d in response_delays_s)
                or not math.isfinite(disturbance_std_log) or not 0<=disturbance_std_log<=.02):
            raise ValueError('Finite bounded time constants, cycle-aligned delays and disturbance noise required')
        self.time_constants_s=tuple(time_constants_s)
        self.response_delays_s=tuple(response_delays_s)
        self.scenario_tau=np.repeat(np.asarray(time_constants_s,float),len(response_delays_s))
        self.scenario_delay_steps=np.tile(np.rint(np.asarray(response_delays_s)/step_s).astype(int),len(time_constants_s))
        self._input_history=deque(maxlen=int(max(self.scenario_delay_steps))+1)
        self._acknowledged_transitions=0
        self.review_outliers=review_outliers
        self.disturbance_std_log=disturbance_std_log
        self.measurement_rejected=False
        self._review_events=deque(maxlen=128)
        self._review_pending=[]
        self._review_sequence=0
        self._review_suspects=0
        self._review_changes=0
        self._observation_index=0
        axis=model.get('control_axis',0)
        records=sorted(model['training_records'],key=lambda r:tuple(r['flow']) if axis==2 else r['flow'][axis])
        self.q=np.array(model['input_values']) if axis==2 else np.array([r['flow'][axis] for r in records])
        self.prior=np.log([r['mean_ratio'] for r in records])
        # Keep the transferred interior shape when the causal observer updates
        # the steady map. The added knots are predictions, not observations.
        if (local := model.get('local_structure')) and local['status'] == 'applied':
            from .steady_specialization import predict

            grid = [interval['lower'] + fraction * (interval['upper'] - interval['lower'])
                    for interval in local['intervals'] if interval['accepted']
                    for fraction in interval['fractions'][1:-1]]
            self.q = np.unique(np.r_[self.q, grid])
            self.prior = np.log([predict(model, float(q))[0] for q in self.q])
        normalized=(self.q-self.q.min())/(self.q.max()-self.q.min())
        covariance=.08**2*np.exp(-.5*((normalized[:,None]-normalized[None,:])/.25)**2)
        covariance+=np.eye(len(self.q))*.005**2
        self.noise=max(.003,min(.15,model['noise_log']))
        self.calibration_noise = self.noise
        self._measurement_noise_floor = 0.
        hold_steps=math.ceil((max(time_constants_s)+max(response_delays_s))/step_s)
        self._held_samples = deque(maxlen=max(9,hold_steps+1))
        self._held_inputs = deque(maxlen=self._held_samples.maxlen)
        self._held_input_tolerance = .001*float(self.q.max()-self.q.min())
        self._held_input = None
        self._noise_estimates = 0
        self.decay=np.exp(-step_s/self.scenario_tau)
        joint=np.zeros((len(self.q)+1,len(self.q)+1))
        joint[0,0]=self.noise**2
        joint[1:,1:]=covariance
        self.beliefs=[GaussianBelief(np.r_[np.mean(self.prior),self.prior],joint,self.noise**2) for _ in self.decay]
        self.loss=np.zeros(len(self.decay))
        self.likelihood_loss=np.zeros(len(self.decay))
        self.pending=None
        self.updates=0
        self.visited=[]
        self.last_status='no_acknowledged_transition'
        self.initialized=False
        self.missing_observations=0
        self.measurement_available=True

    def basis(self,q):
        if not math.isfinite(q) or not self.q.min()<=q<=self.q.max():
            raise ValueError('Online identification stays inside the private input hull')
        index=min(len(self.q)-2,max(0,int(np.searchsorted(self.q,q)-1)))
        fraction=(q-self.q[index])/(self.q[index+1]-self.q[index])
        result=np.zeros(len(self.q))
        result[index:index+2]=[1.-fraction,fraction]
        return result

    def observe(self,measured: float,current_q: float,*,measurement_std_log: float | None = None):
        if not math.isfinite(measured) or measured<=0:
            raise ValueError('Finite positive optical measurement required')
        if measurement_std_log is not None and (isinstance(measurement_std_log, bool)
                or not math.isfinite(measurement_std_log) or not .003<=measurement_std_log<=.5):
            raise ValueError('Optical log standard deviation must be finite and between .003 and .5')
        self.basis(current_q)
        self._measurement_noise_floor=measurement_std_log or 0.
        for belief in self.beliefs:
            belief.noise_variance=self.effective_noise**2
        self.measurement_available=True
        y=math.log(measured)
        self._observation_index+=1
        self.measurement_rejected=False
        if not self._input_history:
            self._input_history.extend([current_q]*self._input_history.maxlen)
        if not self.initialized:
            for belief in self.beliefs:
                belief.mean[0]=y
            self.initialized=True
        if self.pending is None:
            return
        previous,command=self.pending
        self.pending=None
        if not math.isclose(current_q,command,rel_tol=0.,abs_tol=1e-6):
            self.last_status='actual_input_differs_from_pending_command'
            for belief in self.beliefs:
                belief.mean[0]=y
            self._held_samples.clear()
            self._held_inputs.clear()
            self._held_input = None
            self._input_history.clear()
            self._input_history.extend([current_q]*self._input_history.maxlen)
            self._acknowledged_transitions=0
            self._resolve_pending('unresolved_input_change')
            return
        if not self.review_outliers and abs(y-previous)>.4:
            self.last_status='large_unreviewed_measurement_jump'
            self._held_samples.clear()
            self._held_inputs.clear()
            self._held_input = None
            return
        self._input_history.append(current_q)
        self._acknowledged_transitions+=1
        accepted,changed=self._review_measurement(y,current_q,previous)
        self.measurement_rejected=not accepted
        if not accepted:
            self._held_samples.clear()
            self._held_inputs.clear()
        input_window = [current_q,*self._held_inputs]
        if max(input_window)-min(input_window)>self._held_input_tolerance:
            self._held_samples.clear()
            self._held_inputs.clear()
        self._held_input = current_q
        if accepted:
            self._held_inputs.append(current_q)
            self._held_samples.append(y)
        if len(self._held_samples) == self._held_samples.maxlen:
            differences = np.diff(self._held_samples)
            deviation = float(np.median(abs(differences-np.median(differences))))
            observed_noise = max(.003,min(.15,deviation/(.67448975*math.sqrt(2.))))
            # Repeated acknowledged holds identify measurement variation
            # independently of cross-node calibration/model discrepancy.
            self.noise = float(np.clip(observed_noise,max(.003,.5*self.noise),min(.15,2*self.noise)))
            for belief in self.beliefs:
                belief.noise_variance = self.effective_noise**2
            self._noise_estimates += 1
        for i,(a,belief,delay) in enumerate(zip(self.decay,self.beliefs,self.scenario_delay_steps)):
            self._advance_belief(i, changed=changed)
            if not accepted:
                continue
            features=np.zeros(len(self.q)+1)
            features[0]=1.
            error=y-float(belief.mean[0])
            variance=float(belief.covariance[0,0]+belief.noise_variance)
            nll=min(error**2/variance,100.)+math.log(variance)
            self.likelihood_loss[i]=.98*self.likelihood_loss[i]+.02*nll
            self.loss[i]=.97*self.loss[i]+.03*min(error**2,.15**2)
            weight=min(1.,(.1/max(abs(error),.1))**2)
            belief.observe(features,y,weight=weight)
        self.visited.append(current_q)
        if accepted:
            self.updates+=1
            self.last_status='updated_from_actual_input_and_next_measurement'
        else:
            self.last_status='measurement_spike_pending_review'

    def _advance_belief(self, index: int, *, changed: bool = False) -> None:
        decay=self.decay[index]
        belief=self.beliefs[index]
        basis=self.basis(self._input_history[-1-int(self.scenario_delay_steps[index])])
        transition=np.eye(len(self.q)+1)
        transition[0,0]=decay
        transition[0,1:]=(1.-decay)*basis
        belief.mean=transition@belief.mean
        belief.covariance=transition@belief.covariance@transition.T
        belief.covariance[0,0]+=.001**2
        belief.covariance[1:,1:]+=np.eye(len(self.q))*.0002**2
        belief.covariance[1:,1:]+=self.disturbance_std_log**2
        if changed:
            belief.covariance[1:,1:]+=.02**2

    def observe_missing(self, current_q: float) -> None:
        """Advance one acknowledged cycle without creating an optical sample."""
        self.basis(current_q)
        self._observation_index+=1
        self.missing_observations+=1
        self.measurement_available=False
        self.measurement_rejected=True
        self._held_samples.clear()
        self._held_inputs.clear()
        self._held_input=None
        self._resolve_pending('unresolved_measurement_gap')
        matched=self.pending is not None and math.isclose(current_q,self.pending[1],rel_tol=0.,abs_tol=1e-6)
        if not self._input_history or self.pending is not None and not matched:
            self._input_history.clear()
            self._input_history.extend([current_q]*self._input_history.maxlen)
            self._acknowledged_transitions=0
        else:
            self._input_history.append(current_q)
            if matched:
                self._acknowledged_transitions+=1
        for index in range(len(self.beliefs)):
            self._advance_belief(index)
        self.pending=(math.log(self.filtered_measurement),current_q) if self.initialized else None
        self.last_status='missing_optical_measurement_prediction_only'

    def _resolve_pending(self, status: str) -> None:
        for event in self._review_pending:
            event['classification']=status
        self._review_pending=[]

    def _predicted_response_envelope(self) -> tuple[float,float]:
        centers=[]
        margins=[]
        for decay,belief,delay in zip(self.decay,self.beliefs,self.scenario_delay_steps):
            basis=self.basis(self._input_history[-1-int(delay)])
            center,variance=belief.predict(np.r_[decay,(1.-decay)*basis])
            centers.append(float(center))
            margins.append(max(.18,6*math.sqrt(float(variance)+self.effective_noise**2)))
        reference=float(self.weights@np.asarray(centers))
        envelope=max(abs(center-reference)+margin for center,margin in zip(centers,margins))
        return reference,envelope

    def _review_measurement(self,y: float,current_q: float,previous: float) -> tuple[bool,bool]:
        if not self.review_outliers:
            return True,False
        baseline=None
        threshold=max(.04,6*self.effective_noise)
        if self._review_pending:
            first=self._review_pending[0]
            baseline=first['baseline_log']
            threshold=first['threshold_log']
            same_input=abs(current_q-first['input'])<=self._held_input_tolerance
            same_direction=(y-baseline)*(first['raw_log_ratio']-baseline)>0
            similar_size=abs(y-self._review_pending[-1]['raw_log_ratio'])<max(.025,3*self.noise)
            coherent=same_direction and similar_size
            if not (same_input and coherent and abs(y-baseline)>first['threshold_log']):
                status='isolated_response_spike_cause_unresolved' if abs(y-baseline)<=first['threshold_log'] else 'unresolved_response_change'
                self._resolve_pending(status)
                if not (same_input and abs(y-baseline)>threshold):
                    baseline=None
        if baseline is None:
            held_inputs=[current_q,*self._held_inputs]
            if self.held_response_stationary and max(held_inputs)-min(held_inputs)<=self._held_input_tolerance:
                baseline=float(np.median(np.asarray(self._held_samples)[-6:]))
            elif abs(y-previous)>.4:
                baseline=previous
                threshold=.4
            elif self.active:
                reference,envelope=self._predicted_response_envelope()
                if abs(y-reference)>envelope:
                    baseline=reference
                    threshold=envelope
            if baseline is None or abs(y-baseline)<=threshold:
                return True,False
        self._review_sequence+=1
        event=dict(sequence=self._review_sequence,observation_index=self._observation_index,
            input=current_q,raw_log_ratio=y,
            raw_ratio=math.exp(y),baseline_log=baseline,threshold_log=threshold,
            classification='pending_response_spike',used_for_adaptation=False)
        self._review_events.append(event)
        self._review_pending.append(event)
        self._review_suspects+=1
        if len(self._review_pending)>=3:
            self._resolve_pending('persistent_response_change_confirmed')
            event['used_for_adaptation']=True
            self._review_changes+=1
            return True,True
        return False,False

    def remember(self, measured: float, commanded_q: float):
        self.basis(commanded_q)
        self.pending=(math.log(self.filtered_measurement if self.measurement_rejected else measured),commanded_q)

    @property
    def acknowledged_input_history(self) -> tuple[float, ...]:
        return tuple(self._input_history)

    @property
    def measurement_review(self) -> dict:
        return dict(enabled=self.review_outliers,current_measurement_accepted=not self.measurement_rejected,
            current_measurement_available=self.measurement_available,missing_samples=self.missing_observations,
            pending_samples=len(self._review_pending),suspect_samples=self._review_suspects,
            confirmed_persistent_changes=self._review_changes,
            records=copy.deepcopy(list(self._review_events)),retained_record_limit=self._review_events.maxlen,
            classification_scope='temporal review; optical error versus physical spike remains unproven')

    @property
    def active(self):
        # Even a held input identifies its steady offset. Excitation is a
        # separate statement about dynamics and input-direction coverage.
        return self.updates>=6

    @property
    def input_excited(self):
        span=max(self.visited,default=0.)-min(self.visited,default=0.)
        return bool(self.updates>=6 and span>=.02*(self.q.max()-self.q.min()))

    @property
    def weights(self):
        scores=-.5*self.likelihood_loss*min(self.updates,50)
        weights=np.exp(scores-scores.max())
        return weights/weights.sum()

    def curve(self,grid):
        features=np.array([self.basis(float(q)) for q in grid])
        means=np.array([np.clip(b.mean[1:],self.prior-.4,self.prior+.4) for b in self.beliefs])
        return np.exp(self.weights@(means@features.T))

    def steady_log_distribution(self, q: float) -> tuple[float, float]:
        """Return local steady log moments, including ensemble disagreement."""
        features = np.r_[0., self.basis(q)]
        means, variances = zip(*(belief.predict(features) for belief in self.beliefs))
        means = np.asarray(means)
        mean = float(self.weights @ means)
        variance = float(self.weights @ (np.asarray(variances) + (means - mean) ** 2))
        return mean, max(0., variance)

    @property
    def effective_noise(self) -> float:
        """Preserve supplied optical uncertainty when held samples look quiet."""
        return max(self.noise,self._measurement_noise_floor)

    @property
    def held_response_stationary(self) -> bool:
        return (len(self._held_samples) == self._held_samples.maxlen
            and float(np.ptp(np.asarray(self._held_samples)[-6:])) <= .003)

    @property
    def stationary_observation(self) -> dict | None:
        if not self.held_response_stationary:
            return None
        return dict(input=float(np.median(np.asarray(self._held_inputs)[-6:])),
            input_span=float(np.ptp(self._held_inputs)),
            log_ratio=float(np.median(np.asarray(self._held_samples)[-6:])),
            noise_log=self.effective_noise,samples=6)

    @property
    def held_observation(self) -> dict | None:
        """Summarize an acknowledged hold with an explicit residual drift check."""
        if len(self._held_samples)!=self._held_samples.maxlen or self.effective_noise>.01:
            return None
        values=np.asarray(self._held_samples)[-12:]
        half=len(values)//2
        drift=abs(float(np.mean(values[half:])-np.mean(values[:half])))
        allowance=max(.003,2*self.noise*math.sqrt(1/half+1/(len(values)-half)))
        if drift>allowance:
            return None
        return dict(input=float(np.median(self._held_inputs)),input_span=float(np.ptp(self._held_inputs)),
            log_ratio=float(np.mean(values)),noise_log=self.effective_noise,samples=len(values),
            drift_log=drift,drift_allowance_log=allowance,
            source='acknowledged held-window mean with residual drift check')

    @property
    def filtered_measurement(self):
        return float(np.exp(self.weights@np.array([b.mean[0] for b in self.beliefs])))

    @property
    def evidence(self):
        joint=self.weights.reshape(len(self.time_constants_s),len(self.response_delays_s))
        return dict(updates=self.updates,active=self.active,status=self.last_status,
            input_excited=self.input_excited,
            input_span=max(self.visited,default=0.)-min(self.visited,default=0.),
            time_constant_weights=joint.sum(axis=1).tolist(),prequential_loss=self.loss.tolist(),
            response_delays_s=list(self.response_delays_s),response_delay_weights=joint.sum(axis=0).tolist(),
            joint_time_delay_weights=joint.tolist(),acknowledged_transitions=self._acknowledged_transitions,
            input_history_initialization='initial hold assumed until enough acknowledged transitions',
            input_history_fully_acknowledged=bool(self._acknowledged_transitions>=max(self.scenario_delay_steps)),
            disturbance_std_log=self.disturbance_std_log,measurement_review=self.measurement_review,
            prequential_loss_kind='causal one-step squared error; weights are not calibrated probabilities',
            diagnostic_gaussian_nll=self.likelihood_loss.tolist(),
            time_constant_weight_method='causal joint-state Gaussian predictive likelihood; uncalibrated',
            filtered_ratio=self.filtered_measurement,observation_noise_log=self.noise,
            supplied_optical_std_log=self._measurement_noise_floor or None,
            effective_observation_noise_log=self.effective_noise,
            calibration_noise_log=self.calibration_noise,
            held_input_noise_estimates=self._noise_estimates,
            held_response_stationary=self.held_response_stationary,
            held_input_span=float(np.ptp(self._held_inputs)) if self._held_inputs else 0.,
            held_input_tolerance=self._held_input_tolerance,
            observation_noise_method='held-input log-difference MAD after maximum assumed time constant; bounded factor-two updates',
            independently_validated=False,source='runtime optical feedback; controller-local, never shared training records')
