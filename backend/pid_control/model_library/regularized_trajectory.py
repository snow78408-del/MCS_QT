"""Capture-disjoint checkpoint selection on training chips, for offline research."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from .trajectory_learning import KernelPrior, NeuralTrajectoryPrior, RecordedSequence, fit_kernel_prior, history_features, sequence_arrays


@dataclass(frozen=True)
class RegularizedSettings:
    learning_rate: float = .001
    weight_decay: float = .01
    anchor_penalty: float = .01
    flow_only: bool = False
    maximum_iterations: int = 400
    checkpoints: tuple[int, ...] = (20, 40, 80, 120, 200, 400)
    patience: int = 2

    def __post_init__(self) -> None:
        if (not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= .02
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in (self.weight_decay, self.anchor_penalty))
                or type(self.flow_only) is not bool or type(self.maximum_iterations) is not int
                or not 1 <= self.maximum_iterations <= 2000 or type(self.patience) is not int or self.patience < 1
                or not self.checkpoints or tuple(sorted(set(self.checkpoints))) != tuple(self.checkpoints)
                or any(type(v) is not int or not 1 <= v <= self.maximum_iterations for v in self.checkpoints)):
            raise ValueError("bounded offline regularization and checkpoint settings required")


def split_training_captures(sequences: list[RecordedSequence], *, seed: int) -> tuple[list, list]:
    """Reserve one whole source capture per training chip; never split its frames."""
    groups = defaultdict(list)
    for s in sequences:
        groups[s.chip_group].append(s)
    rng = np.random.default_rng(seed)
    training, validation = [], []
    for chip in sorted(groups):
        members = sorted(groups[chip], key=lambda s: s.source_session)
        if len(members) < 3 or len({s.source_session for s in members}) != len(members):
            raise ValueError("three distinct source captures per training chip required for inner selection")
        held = int(rng.integers(len(members)))
        training.extend(s for i,s in enumerate(members) if i != held)
        validation.append(members[held])
    return training, validation


def validate_partition(training: list[RecordedSequence], validation: list[RecordedSequence]) -> None:
    if not training or not validation or len({(s.measurement_domain,s.quality_scope) for s in training+validation}) != 1:
        raise ValueError("nonempty, matching quality and measurement domains required")
    if ({s.source_session for s in training} & {s.source_session for s in validation}
            or {s.sequence_id for s in training} & {s.sequence_id for s in validation}):
        raise ValueError("inner validation capture leaked into fitting")
    if not {s.chip_group for s in validation} <= {s.chip_group for s in training}:
        raise ValueError("inner validation must use only the outer training chip groups")


def validation_predictions(sequence: RecordedSequence, payload: dict, *, method: str) -> list[dict]:
    """Explicit within-training-chip validation, disjoint from all fit captures.

    This is not a cross-chip assessment; outer tests must use replay_sequence's
    stricter chip exclusion. The normal prediction API is never weakened.
    """
    if (method not in {"bayesian_private","residual_ema"} or payload["schema"] not in {'recorded-neural-prior-v1','recorded-kernel-prior-v1'}
            or 'training_sessions' not in payload or payload["measurement_domain"] != sequence.measurement_domain
            or payload["quality_scope"] != sequence.quality_scope
            or sequence.source_session in payload["training_sessions"]
            or sequence.sequence_id in payload["training_sequences"]):
        raise ValueError("capture-disjoint, compatible inner validation required")
    model = NeuralTrajectoryPrior(payload) if payload['schema']=='recorded-neural-prior-v1' else KernelPrior(payload)
    belief, residual, rows = model.belief(), 0., []
    for i, now in enumerate(sequence.end_times_s):
        if now <= sequence.baseline_end_s:
            continue
        value = sequence.lengths_px[i]
        if value is not None:
            y = math.log(value/sequence.baseline_px)
            x = model.features(history_features(sequence,now))
            nominal = float(x @ np.asarray(payload['mean']))
            if method == 'bayesian_private':
                weight = min(1/60,max(0.,1-belief.information_weight))
                if weight > 1e-12:
                    belief.observe(x,y,weight=weight)
            else:
                residual = .75*residual+.25*(y-nominal)
        target = next((j for j,t in enumerate(sequence.end_times_s) if abs(t-now-30)<1e-6),None)
        if target is None:
            continue
        x = model.features(history_features(sequence,now+30,known_through_s=now))
        prediction = float(belief.predict(x)[0]) if method=='bayesian_private' else float(x @ np.asarray(payload['mean']))+residual
        actual = sequence.lengths_px[target]
        truth = math.log(actual/sequence.baseline_px) if actual is not None else None
        rows.append(dict(chip_group=sequence.chip_group,sequence_id=sequence.sequence_id,
            available_through_s=now,prediction_log_ratio=prediction,error=None if truth is None else prediction-truth,
            validation_scope='within_training_chip_whole_capture',control_authorized=False))
    return rows


def persistence_validation_rows(sequence: RecordedSequence) -> list[dict]:
    last,rows=0.,[]
    for i,now in enumerate(sequence.end_times_s):
        if now<=sequence.baseline_end_s:
            continue
        if sequence.lengths_px[i] is not None:
            last=math.log(sequence.lengths_px[i]/sequence.baseline_px)
        target=next((j for j,t in enumerate(sequence.end_times_s) if abs(t-now-30)<1e-6),None)
        if target is None:
            continue
        value=sequence.lengths_px[target]
        rows.append(dict(chip_group=sequence.chip_group,sequence_id=sequence.sequence_id,
            available_through_s=now,prediction_log_ratio=last,
            error=None if value is None else last-math.log(value/sequence.baseline_px)))
    return rows


def equal_chip_rmse(rows: list[dict], *, error_key: str = 'error') -> float:
    curves, chips = defaultdict(list),defaultdict(list)
    for row in rows:
        if row[error_key] is not None:
            curves[(row['chip_group'],row['sequence_id'])].append(row[error_key]**2)
    for (chip,_),errors in curves.items():
        chips[chip].append(float(np.mean(errors)))
    if not chips:
        raise ValueError('no valid causal validation targets')
    return math.sqrt(float(np.mean([np.mean(v) for v in chips.values()])))


def zero_nominal_reference(training: list[RecordedSequence]) -> dict:
    """Use the existing causal residual update with no learned shared mean."""
    model=fit_kernel_prior(training)
    model.update(mean=[0.]*model['features'],training_sessions=sorted({s.source_session for s in training}),
                 reference='fixed_quarter_rate_ema_without_shared_response')
    return model


def fit_regularized_prior(training: list[RecordedSequence], *, settings: RegularizedSettings,
                          seed: int, validation: list[RecordedSequence] | None = None,
                          iterations: int | None = None) -> tuple[dict, dict]:
    import torch
    from torch import nn
    if not training or len({(s.measurement_domain,s.quality_scope) for s in training}) != 1:
        raise ValueError('one admitted measurement domain and quality tier required')
    if len({s.source_session for s in training}) != len(training):
        raise ValueError('duplicate fit source capture')
    if validation is not None:
        validate_partition(training,validation)
    steps = settings.maximum_iterations if iterations is None else iterations
    if type(steps) is not int or not 1 <= steps <= settings.maximum_iterations:
        raise ValueError('bounded explicit refit iteration count required')
    groups = defaultdict(list)
    for seq in training:
        x,y,_ = sequence_arrays(seq)
        if len(y)>=4:
            groups[seq.chip_group].append((seq.source_session,x,y))
    groups = {k:v for k,v in groups.items() if len(v)>=2}
    if len(groups)<3:
        raise ValueError('three training chip groups with independent support/query captures required')
    rng = np.random.default_rng(seed)
    dtype = torch.float64
    losses, checkpoints = [],[]
    best_payload, best_score, best_method, stale = None,math.inf,None,0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(8,16,dtype=dtype),nn.Tanh(),nn.Linear(16,6,dtype=dtype),nn.Tanh())
        mask = torch.tensor([1.]*6+[0. if settings.flow_only else 1.]*2,dtype=dtype)
        with torch.no_grad():
            network[0].weight.mul_(mask)
        parameters = list(network.parameters())
        anchors = [p.detach().clone() for p in parameters]
        mean = nn.Parameter(torch.zeros(6,dtype=dtype))
        raw = nn.Parameter(torch.eye(6,dtype=dtype)*.54)
        optimizer = torch.optim.Adam([*parameters,mean,raw],lr=settings.learning_rate,weight_decay=settings.weight_decay)
        members = list(groups.values())
        def payload(step):
            with torch.no_grad():
                lower=torch.tril(raw,diagonal=-1)+torch.diag(torch.nn.functional.softplus(raw.diag())+.01)
                return dict(schema='recorded-neural-prior-v1',w1=network[0].weight.tolist(),b1=network[0].bias.tolist(),
                    w2=network[2].weight.tolist(),b2=network[2].bias.tolist(),mean=mean.tolist(),
                    covariance=torch.linalg.inv(lower @ lower.T).tolist(),noise_variance=.02**2,
                    training_sequences=[s.sequence_id for s in training],training_sessions=sorted({s.source_session for s in training}),
                    training_chips=sorted(groups),measurement_domain=training[0].measurement_domain,quality_scope=training[0].quality_scope,
                    iterations=step,seed=seed,loss=losses.copy(),regularization=asdict(settings),
                    curve_information_budget=1.,physical_parameters_identified=False,physical_size_validated=False,control_authorized=False)
        for step in range(1,steps+1):
            lower=torch.tril(raw,diagonal=-1)+torch.diag(torch.nn.functional.softplus(raw.diag())+.01)
            precision=lower @ lower.T
            episodes=[]
            for _ in range(3):
                group=members[int(rng.integers(len(members)))]
                first=int(rng.integers(len(group)))
                other=[j for j,row in enumerate(group) if row[0]!=group[first][0]]
                second=int(rng.choice(other))
                _,a,ya=group[first]
                _,b,yb=group[second]
                sa=np.linspace(0,len(a)-1,min(6,len(a)),dtype=int)
                sb=np.linspace(0,len(b)-1,min(6,len(b)),dtype=int)
                a,b=torch.tensor(a[sa],dtype=dtype),torch.tensor(b[sb],dtype=dtype)
                ya,yb=torch.tensor(ya[sa],dtype=dtype),torch.tensor(yb[sb],dtype=dtype)
                def phi(v):
                    return network(v)-network(torch.zeros_like(v))
                a,b=phi(a),phi(b)
                if rng.uniform()<.25:
                    a,ya=a[:0],ya[:0]
                na,nb=.02**2*max(1,len(a)),.02**2*len(b)
                chol=torch.linalg.cholesky(precision+a.T @ a/na)
                mu=torch.cholesky_solve((precision @ mean+a.T @ ya/na)[:,None],chol)[:,0]
                predictive=nb*torch.eye(len(b),dtype=dtype)+b @ torch.cholesky_solve(b.T,chol)
                cp=torch.linalg.cholesky(predictive)
                error=yb-b @ mu
                episodes.append((error @ torch.cholesky_solve(error[:,None],cp)[:,0]+2*torch.log(cp.diag()).sum())/(2*len(b)))
            penalty=sum((p-a).square().mean() for p,a in zip(parameters,anchors))
            penalty+=mean.square().mean()+(raw-torch.eye(6,dtype=dtype)*.54).square().mean()
            loss=torch.stack(episodes).mean()+settings.anchor_penalty*penalty
            if not torch.isfinite(loss):
                raise ValueError('nonfinite regularized training objective')
            optimizer.zero_grad()
            loss.backward()
            network[0].weight.grad.mul_(mask)
            nn.utils.clip_grad_norm_([*parameters,mean,raw],10.)
            optimizer.step()
            with torch.no_grad():
                network[0].weight.mul_(mask)
            losses.append(float(loss.detach()))
            if validation is not None and (step in settings.checkpoints or step==steps):
                candidate=payload(step)
                scores={mode:equal_chip_rmse([r for s in validation for r in validation_predictions(s,candidate,method=mode)])
                        for mode in ('bayesian_private','residual_ema')}
                mode=min(scores,key=scores.get)
                checkpoints.append(dict(iterations=step,scores=scores))
                if scores[mode]<best_score-1e-10:
                    best_payload,best_score,best_method,stale=candidate,scores[mode],mode,0
                else:
                    stale+=1
                if stale>=settings.patience:
                    break
        if validation is None:
            best_payload=payload(step)
    evidence=dict(checkpoints=checkpoints,completed_iterations=step,selected_iterations=best_payload['iterations'],
        selected_method=best_method,validation_log_rmse=best_score if validation is not None else None,
        fit_chip_groups=sorted(groups),validation_sessions=sorted({s.source_session for s in validation or []}),
        validation_scope='within_outer_training_chip_whole_capture',outer_test_used_for_selection=False,
        control_authorized=False)
    return best_payload,evidence


def default_candidates(maximum_iterations: int = 400) -> dict[str, RegularizedSettings]:
    points=tuple(v for v in (20,40,80,120,200,400) if v<=maximum_iterations)
    base=RegularizedSettings(maximum_iterations=maximum_iterations,checkpoints=points)
    return dict(early_stop=replace(base,learning_rate=.008,weight_decay=0.,anchor_penalty=0.),
                regularized=base,flow_only=replace(base,flow_only=True))
