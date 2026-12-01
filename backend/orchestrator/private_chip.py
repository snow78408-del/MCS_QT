"""Operator workflow for the shared/private library; never constructs devices."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import threading
import time

from ..pid_control.model_library import ChipContext, ModelLibrary, ResponseExperiment, match_models
from ..pid_control.model_library.bridge import prepare_private_adapter
from ..pid_control.model_library.models import digest, valid_flows
from ..vision.review_dataset import sha256
from .chip_model_report import describe_dynamic_model


_DYNAMIC_FRAMEWORK_KINDS = {
    'shared_dynamic_framework_generation',
    'shared_dynamic_framework_private_feedback_generation',
    'shared_dynamic_framework_research',
}


def _shared_dynamic_framework(library: ModelLibrary, sequence) -> tuple[dict, str]:
    """Choose the available cohort; competing structures are ranked by this chip."""
    from ..pid_control.model_library.differentiated_dynamics import SHARED_SCHEMA

    candidates = []
    for archive in library.archives():
        if archive.get('kind') not in _DYNAMIC_FRAMEWORK_KINDS:
            continue
        framework = archive.get('framework') or archive.get('model')
        if not framework or framework.get('schema') not in {SHARED_SCHEMA, 'shared-chip-dynamic-framework-v1'}:
            continue
        compatible = (framework['measurement_domain'], framework['quality_scope']) == (
            sequence.measurement_domain, sequence.quality_scope)
        numeric = compatible and framework['schema'] == SHARED_SCHEMA and bool(framework.get('training_sequences'))
        rank = (numeric, compatible, archive['kind'] != 'shared_dynamic_framework_research',
                framework.get('generation', 0), archive.get('created_at_ns', 0))
        candidates.append((rank, framework, archive['archive_id']))
    if not candidates:
        raise ValueError('公库中没有已归档的动态候选框架')
    _, framework, archive_id = max(candidates, key=lambda row: row[0])
    return framework, archive_id


def validated_start_flows(value) -> tuple[float, float]:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)
            or not valid_flows(tuple(value)) or max(value) > 5000.):
        raise ValueError('起点需要两路有限正流量，Q1须大于Q2并保留泵编码余量，每路不超过5000 μL/min')
    return float(value[0]), float(value[1])


class PrivateChipWorkflow:
    """Slow worker-side persistence, with a small IO-free status snapshot."""

    def __init__(self, database: str | Path | None = None) -> None:
        self.database = database
        self._lock = threading.RLock()
        self._status_lock = threading.Lock()
        self._status = dict(stage='no_private_chip', context_key=None, chip_id=None,
                            hardware_started=False, control_authorized=False)

    def snapshot(self) -> dict:
        with self._status_lock:
            return json.loads(json.dumps(self._status))

    def _publish(self, **values) -> dict:
        with self._status_lock:
            self._status = dict(self._status, **values, hardware_started=False, control_authorized=False)
        return self.snapshot()

    def restore_status(self, status: dict) -> None:
        """Cancel publication after a lifecycle change; persisted evidence stays intact."""
        with self._status_lock:
            self._status = json.loads(json.dumps(status))

    def catalog(self) -> dict:
        with self._lock:
            library = ModelLibrary(self.database)
            profiles = {}
            for model in library.models():
                profile = dict(measurement_domain=model.measurement_domain, conditions=model.conditions)
                profiles.setdefault(digest(profile), dict(profile, model_versions=[]))['model_versions'].append(model.version)
            frameworks=[]
            steady_frameworks={}
            for archive in library.archives():
                if archive.get('kind') in _DYNAMIC_FRAMEWORK_KINDS:
                    framework=archive.get('framework') or archive['model']
                    frameworks.append(dict(version=framework['version'],measurement_domain=framework['measurement_domain'],
                        generation=framework.get('generation',0),direct_control_supported=False))
                elif archive.get('kind')=='shared_steady_framework_generation':
                    framework=archive['framework']
                    steady_frameworks[framework['generation']]=dict(generation=framework['generation'],
                        measurement_domain=framework['measurement_domain'],quality_scope=framework['quality_scope'],
                        training_chips=framework['training_chips'],direct_control_supported=False)
            return dict(profiles=list(profiles.values()),dynamic_frameworks=frameworks,
                        steady_frameworks=list(steady_frameworks.values()),contexts=library.contexts(), database=str(library.path),
                        status=self.snapshot(), hardware_started=False)

    def create(self, context: ChipContext) -> dict:
        with self._lock:
            library = ModelLibrary(self.database)
            key = library.create_private(context)
            self._publish(stage='collect_adaptation', context_key=key, chip_id=context.chip_id,
                          measurement_domain=context.measurement_domain, match=None, preparation=None,
                          adaptation_records=0, validation_records=0, last_calibration_archive=None, snapshot=None,
                          experiment_start_flows=None)
            self._publish(dynamic_model_version=None, dynamic_validation=None, dynamic_structure=None,
                          steady_model_generation=None,steady_model_archive=None,steady_framework_generation=None)
            return dict(context_key=key, context=asdict(context), status=self.snapshot())

    def select(self, context_key: str) -> dict:
        with self._lock:
            context = ModelLibrary(self.database).context(context_key)
            status = self._publish(stage='assessment_required', context_key=context_key, chip_id=context.chip_id,
                                   measurement_domain=context.measurement_domain, match=None, preparation=None,
                                   adaptation_records=0, validation_records=0, last_calibration_archive=None, snapshot=None,
                                   experiment_start_flows=None, dynamic_model_version=None, dynamic_validation=None,
                                   dynamic_structure=None,
                                   steady_model_generation=None,steady_model_archive=None,steady_framework_generation=None)
            return dict(context_key=context_key, status=status)

    def _key(self) -> str:
        key = self._status['context_key']
        if not key:
            raise ValueError('请先建立或选择当前芯片私库')
        return key

    def prepare_survey(self, config: dict, resume_path: str = "") -> dict:
        from .chip_survey import SurveyConfig, make_survey_plan, survey_block_budget
        from .chip_survey_live import load_survey_history

        with self._lock:
            context = ModelLibrary(self.database).context(self._key())
            plan = make_survey_plan(SurveyConfig(**config), context.key)
            history = load_survey_history(resume_path, plan) if resume_path else None
            budget = survey_block_budget(plan, len((history or {}).get("records", [])))
            return dict(plan=plan, context=asdict(context), history=history, block_budget=budget)

    def prepare_random_survey(self, config: dict) -> dict:
        """Worker-side randomized campaign; this method does not start devices."""
        from .random_survey import RandomSurveyConfig, random_campaign

        with self._lock:
            library = ModelLibrary(self.database)
            context = library.context(self._key())
            campaign = random_campaign(RandomSurveyConfig(**config), context.key)
            archive = library.archive(dict(kind='randomized_private_survey_plan', context_key=context.key,
                                           campaign=campaign, control_authorized=False))
            return dict(campaign=campaign, archive_id=archive, hardware_started=False)

    def specialize_dynamics(self, shared: dict, calibration, validation=(), *,
                            use_historical_parameters=False, use_local_structure_advice=False,
                            source_archive_id=None) -> dict:
        """Persist a chip's dynamic posterior without granting formal control."""
        from ..pid_control.model_library.chip_specialization import (
            specialize_chip, validate_chip, verify_sequence_sources,
        )
        from ..pid_control.model_library.trajectory_learning import RecordedSequence

        if use_historical_parameters and use_local_structure_advice:
            raise ValueError('局部结构建议对照必须使用本片数值参数')

        with self._lock:
            library = ModelLibrary(self.database)
            context = library.context(self._key())
            if (any(s.chip_group != context.chip_id or s.measurement_domain != context.measurement_domain
                    for s in [*calibration, *validation]) or not calibration):
                raise ValueError('动态模型数据必须来自当前私库芯片和同一测量定义')
            verify_sequence_sources([*calibration, *validation])
            historical_captures = []
            if shared.get('schema') == 'shared-chip-dynamic-framework-v2':
                from ..pid_control.model_library.differentiated_dynamics import specialize, validate, structural_transfer
                shared = structural_transfer(shared, calibration[0].measurement_domain, calibration[0].quality_scope)
                advice = None
                if use_historical_parameters and shared.get('training_sequences'):
                    historical_captures = [RecordedSequence(**s) for s in shared['training_sequences']
                                           if s['chip_group'] != context.chip_id]
                    verify_sequence_sources(historical_captures)
                if use_local_structure_advice:
                    from ..pid_control.model_library.paired_mpc import local_structure_advice

                    advice = local_structure_advice(shared, list(calibration), 300.)
                model = specialize(shared, list(calibration), use_historical_parameters=bool(historical_captures),
                                   structure_advice=advice)
                if model.get('local_structure_advice', {}).get('applied'):
                    historical_captures = [RecordedSequence(**s) for s in shared['training_sequences']]
            else:
                specialize, validate = specialize_chip, validate_chip
                model = specialize(shared, list(calibration))
            assessment = validate(model, list(validation)) if validation else None
            structure_report = (describe_dynamic_model(model, list(calibration), source_archive_id)
                                if model.get('schema') == 'specialized-chip-dynamic-model-v2' else None)
            archive = library.archive(dict(kind='specialized_chip_dynamic_model', context_key=context.key,
                model=model, validation=assessment, calibration_captures=[asdict(s) for s in calibration],
                validation_captures=[asdict(s) for s in validation], created_at_ns=time.time_ns(),
                historical_captures=[asdict(s) for s in historical_captures], structure_report=structure_report,
                control_authorized=False))
            feedback = library.archive(dict(kind='shared_framework_private_feedback_candidate',
                context_key=context.key, parent_version=shared['version'], chip_id=context.chip_id,
                sequences=[asdict(s) for s in calibration],
                reserved_validation_sessions=[s.source_session for s in validation],
                status='pending_next_generation_training', control_authorized=False))
            self._publish(dynamic_model_version=model['version'], dynamic_validation=assessment,
                          stage='dynamic_model_candidate_archived', dynamic_structure=structure_report)
            return dict(model=model, validation=assessment, archive_id=archive,
                        feedback_archive_id=feedback, status=self.snapshot())

    def specialize_steady(self, shared: dict, nodes, source_files: dict[str, str], *,
                          use_local_structure: bool = False) -> dict:
        """Build a source-bound private steady model from constant-input captures."""
        from ..pid_control.model_library.steady_specialization import specialize
        with self._lock:
            library = ModelLibrary(self.database)
            context = library.context(self._key())
            if not nodes or any(n.chip != context.chip_id or n.domain != context.measurement_domain for n in nodes):
                raise ValueError('稳态数据必须来自当前芯片和同一测量定义')
            required = {s for n in nodes for s in n.source_sha256}
            if any(s not in source_files or sha256(Path(source_files[s])) != s for s in required):
                raise ValueError('稳态适配必须绑定未改动的原始图像')
            model = specialize(shared, list(nodes), use_local_structure=use_local_structure)
            archive = library.archive(dict(kind='specialized_chip_steady_model',context_key=context.key,
                model=model,framework=shared,source_files={s:source_files[s] for s in sorted(required)},
                created_at_ns=time.time_ns(),control_authorized=False))
            feedback = library.archive(dict(kind='shared_steady_feedback_candidate',context_key=context.key,
                nodes=[asdict(n) for n in nodes],parent_generation=shared['generation'],
                status='pending_optical_and_response_validation',control_authorized=False))
            evolution = self._absorb_steady_feedback(shared,list(nodes))
            self._publish(steady_model_generation=model['generation'],steady_model_archive=archive,
                          steady_framework_generation=evolution['generation'],
                          stage='steady_model_ready_for_offline_control')
            return dict(model=model,archive_id=archive,feedback_archive_id=feedback,
                        framework_feedback=evolution,status=self.snapshot())

    def _absorb_steady_feedback(self, shared: dict, nodes: list) -> dict:
        """Evolve the research cohort after a new chip; never promote its quality."""
        from ..pid_control.model_library.steady_specialization import SteadyNode, task_key, train_framework
        library = ModelLibrary(self.database)
        parents = [a['framework'] for a in library.archives()
            if a.get('kind') == 'shared_steady_framework_generation'
            and a['framework']['measurement_domain'] == shared['measurement_domain']
            and a['framework']['quality_scope'] == shared['quality_scope']
            and {digest(r) for r in shared['training_records']} <=
                {digest(r) for r in a['framework']['training_records']}]
        parent = max([shared,*parents],key=lambda p:len(p['training_records']))
        existing = {digest(r) for r in parent['training_records']}
        changed = not {digest(asdict(n)) for n in nodes} <= existing
        reason = 'already_absorbed'
        child = parent
        if changed:
            additions = [n for n in nodes if digest(asdict(n)) not in existing]
            previous_sources = {s for r in parent['training_records'] for s in r['source_sha256']}
            if previous_sources & {s for n in additions for s in n.source_sha256}:
                reason = 'overlapping_private_observations_require_explicit_source_aggregation'
                changed = False
            else:
                by_task = {}
                if parent.get('training_tasks'):
                    lookup={digest(r):r for r in parent['training_records']}
                    for ids in parent['training_tasks']:
                        group=[SteadyNode(**lookup[identity]) for identity in ids]
                        by_task[task_key(group)]=group
                else:
                    for raw in parent['training_records']:
                        by_task.setdefault((raw['chip'],0,raw['flow'][1]),[]).append(SteadyNode(**raw))
                group=by_task.setdefault(task_key(nodes),[])
                present={digest(asdict(n)) for n in group}
                group.extend(n for n in nodes if digest(asdict(n)) not in present)
                child = train_framework(list(by_task.values()),parent=parent)
                reason = 'private_data_absorbed_without_quality_promotion'
        known=next((a for a in library.archives() if a.get('kind')=='shared_steady_framework_generation'
                    and a['framework']['generation']==child['generation']),None)
        archived=known['archive_id'] if known else library.archive(dict(kind='shared_steady_framework_generation',
            context_key=self._key(),framework=child,created_at_ns=time.time_ns(),control_authorized=False))
        return dict(generation=child['generation'],archive_id=archived,changed=changed,reason=reason,
                    quality_scope=child['quality_scope'],live_control_ready=False)

    def offline_steady_controller(self, archive_id: str, **assumptions):
        """Construct the archived private controller without constructing devices."""
        from ..pid_control.model_library.steady_specialization import OfflineSteadyMPC
        with self._lock:
            archives = ModelLibrary(self.database).archives(self._key())
            selected = next((a for a in archives if a.get('kind') == 'specialized_chip_steady_model'
                             and a.get('archive_id') == archive_id), None)
            if selected is None:
                raise ValueError('当前私库中找不到该稳态模型')
            if any(sha256(Path(path)) != expected for expected,path in selected['source_files'].items()):
                raise ValueError('稳态模型来源图像已改变')
            parameters=OfflineSteadyMPC.default_offline_parameters(assumptions.get('step_s',5.))
            if assumptions.get('adaptive') is False:
                parameters['response_delays_s']=(0.,)
            parameters.update(assumptions)
            return OfflineSteadyMPC(selected['model'],**parameters)

    def import_dynamic_campaign(self, path: str | Path) -> dict:
        """Build the current chip from a source-bound shared/private campaign."""
        from ..pid_control.model_library.trajectory_learning import RecordedSequence
        from .reviewed_online_campaign import REVIEWED_CAMPAIGN, response_from_review
        with self._lock:
            payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            if payload.get('schema') == 'private-chip-steady-campaign-v1':
                from ..pid_control.model_library.steady_specialization import SteadyNode
                nodes = [SteadyNode(**n) for n in payload['nodes']]
                shared = payload.get('shared')
                if shared is None:
                    compatible = [a for a in ModelLibrary(self.database).archives()
                        if a.get('kind') == 'shared_steady_framework_generation'
                        and a['framework']['measurement_domain'] == nodes[0].domain
                        and a['framework']['quality_scope'] == nodes[0].quality_scope]
                    if not compatible:
                        raise ValueError('首次稳态分化需要共库框架')
                    shared = max(compatible,key=lambda a:a['created_at_ns'])['framework']
                use_local_structure = payload.get('use_local_steady_structure', False)
                if type(use_local_structure) is not bool:
                    raise ValueError('局部稳态结构必须显式配置为布尔值')
                built = self.specialize_steady(shared, nodes, payload['source_files'],
                                               use_local_structure=use_local_structure)
                assessed = self.assess()
                assessed['framework_feedback'] = built['framework_feedback']
                return assessed
            if payload.get('schema') == REVIEWED_CAMPAIGN:
                context = ModelLibrary(self.database).context(self._key())
                calibration, validation = ([response_from_review(row, context, Path(path)) for row in payload[role]]
                                           for role in ('calibration', 'validation'))
            elif payload.get('schema') == 'private-chip-differentiation-campaign-v1':
                calibration, validation = ([RecordedSequence(**s) for s in payload[role]]
                                           for role in ('calibration', 'validation'))
            else:
                raise ValueError('需要共库框架、本片适配和独立验证响应组成的分化数据包')
            if not calibration:
                raise ValueError('需要本片有效换档响应以选择共库结构')
            use_historical_parameters = payload.get('use_historical_parameters', False)
            use_local_structure_advice = payload.get('use_local_structure_advice', False)
            publish_shared_feedback = payload.get('publish_shared_feedback', True)
            if any(type(flag) is not bool for flag in (use_historical_parameters, use_local_structure_advice,
                                                       publish_shared_feedback)):
                raise ValueError('历史数值参数、结构建议与公库回流选项必须为布尔值')
            shared = payload.get('shared')
            source_archive_id = None
            if shared is None:
                shared, source_archive_id = _shared_dynamic_framework(ModelLibrary(self.database), calibration[0])
            if (shared.get('schema') == 'shared-chip-dynamic-framework-v1'
                    and (source_archive_id is not None or not use_historical_parameters)):
                from ..pid_control.model_library.differentiated_dynamics import structural_transfer

                shared = structural_transfer(shared, calibration[0].measurement_domain, calibration[0].quality_scope)
            result = self.specialize_dynamics(shared, calibration, validation,
                use_historical_parameters=use_historical_parameters,
                use_local_structure_advice=use_local_structure_advice, source_archive_id=source_archive_id)
            assessment = self.assess()
            if publish_shared_feedback and result['validation'] and result['validation']['passed']:
                assessment['framework_feedback'] = self._absorb_dynamic_feedback(shared,calibration)
            return assessment

    def _absorb_dynamic_feedback(self, shared: dict, calibration: list) -> dict:
        """Automatically evolve the compatible cohort or retain a bounded receipt."""
        from ..pid_control.model_library import differentiated_dynamics as dd
        from ..pid_control.model_library.framework_evolution import evolve_from_sources
        from ..pid_control.model_library.chip_specialization import verify_sequence_sources
        from ..pid_control.model_library.trajectory_learning import RecordedSequence
        library = ModelLibrary(self.database)
        cohort = (calibration[0].measurement_domain,calibration[0].quality_scope)
        reserved = set()
        pool = {}
        for archive in library.archives():
            if archive.get('kind') == 'shared_framework_private_feedback_candidate':
                reserved.update(archive['reserved_validation_sessions'])
            if (archive.get('kind') == 'specialized_chip_dynamic_model' and (archive.get('validation') or {}).get('passed')):
                for raw in archive.get('calibration_captures',[]):
                    s = RecordedSequence(**raw)
                    if (s.measurement_domain,s.quality_scope) == cohort:
                        if s.sequence_id in pool and pool[s.sequence_id].version != s.version:
                            raise ValueError('回流响应身份冲突；需要新的来源版本')
                        pool[s.sequence_id] = s
        private = [s for s in pool.values() if s.source_session not in reserved]
        compatible = (shared['measurement_domain'],shared['quality_scope']) == cohort
        originals = [RecordedSequence(**s) for s in shared.get('training_sequences',[])] if compatible else []
        result = None
        if (compatible and {s.sequence_id:s.version for s in originals} == shared['source_versions']
                and not reserved.intersection(shared['training_sessions'])):
            result = evolve_from_sources(shared,originals,private,reserved_validation_sessions=tuple(sorted(reserved)))
        else:
            for s in originals:
                if s.source_session not in reserved:pool.setdefault(s.sequence_id,s)
            private = [s for s in pool.values() if s.source_session not in reserved]
        if result is None and len({s.chip_group for s in private}) >= 3:
            verify_sequence_sources(private)
            child = dd.train_framework(private)
            child.pop('version')
            child.update(generation=shared.get('generation',0)+1,structure_source_version=shared['version'],
                         reserved_validation_sessions=sorted(reserved))
            child['version'] = digest(child)
            result = dict(framework=child,changed=True,feedback=dict(added_ids=[s.sequence_id for s in private],
                reserved_validation_sessions=sorted(reserved),shared_direct_mpc_supported=False,control_authorized=False))
        elif result is None:
            receipt = dict(status='private_feedback_retained_for_target_measurement_cohort',
                private_chips=len({s.chip_group for s in private}),target_measurement_domain=cohort[0],
                response_ids=[s.sequence_id for s in private],direct_control_supported=False,control_authorized=False)
            key = library.archive(dict(kind='shared_framework_feedback_receipt',context_key=self._key(),**receipt))
            return dict(**receipt,archive_id=key)
        key = library.archive(dict(kind='shared_dynamic_framework_generation',context_key=self._key(),
                                   **result,control_authorized=False))
        return dict(archive_id=key,version=result['framework']['version'],changed=result['changed'],
                    direct_control_supported=False)

    def evolve_shared_framework(self, shared: dict, training, private, *, reserved_validation_sessions=()) -> dict:
        """Offline next-generation training; existing private versions stay fixed."""
        from ..pid_control.model_library.framework_evolution import evolve_from_sources

        with self._lock:
            library = ModelLibrary(self.database)
            context = library.context(self._key())
            if not private or any(s.chip_group != context.chip_id for s in private):
                raise ValueError('回流数据必须保留当前私库芯片身份')
            reserved = set(reserved_validation_sessions)
            for archive in library.archives(context.key):
                if archive.get('kind') == 'shared_framework_private_feedback_candidate':
                    reserved.update(archive['reserved_validation_sessions'])
            result = evolve_from_sources(shared, list(training), list(private),
                                         reserved_validation_sessions=tuple(sorted(reserved)))
            archive = library.archive(dict(kind='shared_dynamic_framework_generation', context_key=context.key,
                                           **result, control_authorized=False))
            return dict(**result, archive_id=archive, hardware_started=False)

    @staticmethod
    def _verify_sources(records: list[ResponseExperiment]) -> None:
        for record in records:
            source = Path(record.source)
            if not source.is_file() or sha256(source) != record.source_sha256:
                raise ValueError(f'实验来源不存在或内容已改变：{record.record_id}')

    def import_records(self, path: str | Path) -> dict:
        with self._lock:
            payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            if not isinstance(payload, list) or not payload:
                raise ValueError('实验文件必须包含非空记录数组')
            records = [ResponseExperiment.from_mapping(row) for row in payload]
            self._verify_sources(records)
            library = ModelLibrary(self.database)
            library.add_experiments(records, context_key=self._key())
            self._publish(stage='assessment_required', match=None, preparation=None)
            return dict(imported=len(records), status=self.snapshot())

    def assess(self) -> dict:
        with self._lock:
            library = ModelLibrary(self.database)
            key = self._key()
            context = library.context(key)
            dynamic = latest_dynamic_archive(library, key)
            if dynamic is not None:
                from ..pid_control.model_library.differentiated_bridge import DifferentiatedResponseAdapter
                from ..pid_control.model_library.differentiated_dynamics import validate
                from ..pid_control.model_library.trajectory_learning import RecordedSequence
                from ..pid_control.model_library.chip_specialization import verify_sequence_sources
                captures = [RecordedSequence(**s) for s in dynamic['validation_captures']]
                calibration = [RecordedSequence(**s) for s in dynamic['calibration_captures']]
                verify_sequence_sources([*calibration, *captures])
                validation = validate(dynamic['model'], captures) if captures else dict(passed=False,reason='independent_changed_capture_required')
                ready = validation['passed'] and context.geometry is not None
                if ready:
                    DifferentiatedResponseAdapter(dynamic, context)
                structure = dynamic.get('structure_report') or describe_dynamic_model(dynamic['model'], calibration)
                report = dict(status='differentiated', selected=dict(version=dynamic['model']['version']),
                    validation=validation, ranking=structure['candidates'], model_family=dynamic['model']['schema'],
                    dynamic_structure=structure)
                snapshot = library.save_snapshot(key, report)
                self._publish(stage='model_ready_for_experimental_preflight' if ready else
                    'measurement_geometry_required' if context.geometry is None else 'independent_validation_required',
                    dynamic_model_version=dynamic['model']['version'], dynamic_validation=validation,
                    dynamic_structure=structure,
                    adaptation_records=len(calibration), validation_records=len(captures), snapshot=snapshot,
                    match=dict(status='differentiated', selected=report['selected'], validation=validation,
                               candidate_count=len(structure['candidates'])))
                return dict(report=report, status=self.snapshot())
            steady = [a for a in library.archives(key) if a.get('kind') == 'specialized_chip_steady_model']
            if steady:
                latest = max(steady,key=lambda a:a['created_at_ns'])
                controller = self.offline_steady_controller(latest['archive_id'])
                model = controller.model
                report = dict(status='steady_differentiated',model_family=model['schema'],
                    selected=dict(version=model['generation']),ranking=[],
                    offline_control_ready=True,live_control_ready=False,
                    offline_control_parameters=controller.default_offline_parameters(),
                    validation=dict(passed=False,reason='independent_dynamic_and_optical_validation_required'),
                    dynamics_status=model['dynamics_status'],input_support=dict(q1=model['q1'],q2=model['q2'],
                        controlled_channel=model.get('control_axis',0)+1,
                        values=model.get('input_values',model['q1']),fixed_flow=model.get('fixed_flow')))
                if 'local_structure' in model:
                    report['local_steady_structure'] = model['local_structure']
                snapshot = library.save_snapshot(key,report)
                self._publish(stage='steady_model_ready_for_offline_control',snapshot=snapshot,
                    steady_model_generation=model['generation'],steady_model_archive=latest['archive_id'],match=report)
                return dict(report=report,status=self.snapshot())
            records = library.experiments(key)
            self._verify_sources(records)
            report = match_models(library.models(), context, records)
            snapshot = library.save_snapshot(key, report)
            ready = report['status'] == 'matched' and report['validation']['passed'] and context.geometry is not None
            stage = 'model_ready_for_experimental_preflight' if ready else (
                'measurement_geometry_required' if context.geometry is None else (
                    'independent_validation_required' if report['status'] == 'matched' else report['status']))
            compact = dict(status=report['status'], selected=report.get('selected'), validation=report['validation'],
                           candidate_count=len(report['ranking']))
            self._publish(stage=stage, match=compact, snapshot=snapshot, preparation=None,
                          adaptation_records=len([r for r in records if r.role=='adaptation' and r.eligible]),
                          validation_records=len([r for r in records if r.role=='validation' and r.eligible]))
            return dict(report=report, status=self.snapshot())

    def export_preparation(self, path: str | Path, start_flows=None) -> dict:
        with self._lock:
            output = Path(path)
            if output.exists():
                raise ValueError('准备包已存在，请使用新文件名')
            library = ModelLibrary(self.database)
            key = self._key()
            records = library.experiments(key)
            self._verify_sources(records)
            dynamic = latest_dynamic_archive(library, key)
            if dynamic is not None:
                from ..pid_control.model_library.differentiated_bridge import DifferentiatedResponseAdapter
                context = library.context(key)
                adapter = DifferentiatedResponseAdapter(dynamic, context)
                start = validated_start_flows(start_flows if start_flows is not None else
                    dynamic['calibration_captures'][0]['initial_flow'])
                adapter.bind_reference(start)
                payload = dict(schema='private-chip-live-preparation-v3', context_key=key,
                    database=str(library.path.resolve()), chip_id=context.chip_id,
                    measurement_domain=context.measurement_domain, geometry=list(context.geometry),
                    selected_version=adapter.model['version'], match_snapshot=adapter.model['version'],
                    dynamic_archive_id=dynamic['archive_id'], model_family=adapter.model['schema'],
                    experiment_start_flows=list(start), independent_validation=adapter.validation,
                    requires_fresh_measurement_baseline=True, requires_current_geometry_check=True,
                    formal_mpc_qualified=False, control_authorized=False)
                payload['preparation_id'] = digest(payload)
                with output.open('x', encoding='utf-8') as stream:
                    json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                library.archive(dict(kind='private_chip_live_preparation', context_key=key,
                    preparation=payload, source=str(output), source_sha256=sha256(output)))
                self._publish(stage='experimental_preparation_exported', preparation=str(output), experiment_start_flows=list(start))
                return dict(path=str(output), preparation=payload, status=self.snapshot())
            adapter, context, report = prepare_private_adapter(library, key)
            selected = next(m for m in library.models() if m.version == report['selected']['version'])
            shared = {r.record_id:r for r in library.experiments()}
            self._verify_sources([shared[uid] for uid in selected.training_ids])
            start = validated_start_flows(start_flows if start_flows is not None else adapter.reference.tolist())
            try:
                adapter.bind_reference(start)
            except ValueError as exc:
                raise ValueError('起点不在当前共库／私库共同支持域内') from exc
            if not adapter.supports(start):
                raise ValueError('起点没有共库／私库激励方向支持')
            payload = dict(schema='private-chip-live-preparation-v2', context_key=key,
                database=str(library.path.resolve()), chip_id=context.chip_id,
                measurement_domain=context.measurement_domain, geometry=list(context.geometry),
                selected_version=selected.version, match_snapshot=adapter.library_lineage['match_snapshot'],
                experiment_start_flows=list(start), independent_validation=report['validation'],
                requires_fresh_measurement_baseline=True, requires_current_geometry_check=True,
                formal_mpc_qualified=False, control_authorized=False)
            payload['preparation_id'] = digest(payload)
            with output.open('x',encoding='utf-8') as stream:
                stream.write(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
            library.archive(dict(kind='private_chip_live_preparation', context_key=key,
                                 preparation=payload, source=str(output), source_sha256=sha256(output)))
            self._publish(stage='experimental_preparation_exported', preparation=str(output),
                          experiment_start_flows=list(start))
            return dict(path=str(output), preparation=payload, status=self.snapshot())

    def archive_calibration(self, result, saved: dict) -> dict | None:
        with self._lock:
            if not self._status['context_key']:
                return None
            library = ModelLibrary(self.database)
            context = library.context(self._key())
            if result.record.chip_id != context.chip_id:
                raise ValueError('标定芯片身份与当前私库不同；结果已保存，未加入其他芯片私库')
            sources = {str(Path(value)):sha256(Path(value)) for value in saved.values()
                       if isinstance(value,(str,Path)) and Path(value).is_file()}
            if not sources:
                raise ValueError('没有可追溯的已保存标定文件')
            archive = library.archive(dict(kind='private_chip_calibration_capture', context_key=context.key,
                chip_id=context.chip_id, source_sha256=sources, session_id=result.session_id,
                capture_conditions=result.config.to_dict() if getattr(result,'config',None) is not None else None,
                validated_for_mpc=result.record.authorized_for_mpc, eligible_response_rows_created=0,
                require_response_source_review=True, control_authorized=False))
            self._publish(last_calibration_archive=archive)
            return dict(archive_id=archive, eligible_response_rows_created=0)


def load_live_preparation(path: str | Path) -> dict:
    """Integrity/identity checks only; execution revalidates the actual library."""
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    core = {k:v for k,v in payload.items() if k!='preparation_id'}
    schema = payload.get('schema')
    if (schema not in {'private-chip-live-preparation-v1', 'private-chip-live-preparation-v2', 'private-chip-live-preparation-v3'}
            or payload.get('preparation_id')!=digest(core)
            or payload.get('control_authorized') is not False
            or payload.get('formal_mpc_qualified') is not False
            or (schema == 'private-chip-live-preparation-v1' and payload.get('experiment_start_flows')!=[50.,20.])
            or not payload.get('context_key') or not payload.get('selected_version')
            or not payload.get('database') or payload.get('requires_fresh_measurement_baseline') is not True
            or payload.get('requires_current_geometry_check') is not True):
        raise ValueError('无效或已修改的私库实机准备包')
    validated_start_flows(payload.get('experiment_start_flows'))
    if schema == 'private-chip-live-preparation-v3' and (not payload.get('dynamic_archive_id')
            or payload.get('model_family') != 'specialized-chip-dynamic-model-v2'):
        raise ValueError('分化准备包缺少冻结模型归档')
    return payload


def verify_preparation_sources(library: ModelLibrary, preparation: dict) -> None:
    """Recheck source bytes before device discovery, not only when exporting."""
    if preparation.get('schema') == 'private-chip-live-preparation-v3':
        from ..pid_control.model_library.differentiated_bridge import DifferentiatedResponseAdapter
        archive = latest_dynamic_archive(library, preparation['context_key'], preparation['dynamic_archive_id'])
        if archive is None:
            raise ValueError('准备包引用的本片分化模型不存在')
        adapter = DifferentiatedResponseAdapter(archive, library.context(preparation['context_key']))
        if adapter.model['version'] != preparation['selected_version']:
            raise ValueError('准备包与本片模型版本不同')
        return
    selected = next((m for m in library.models() if m.version == preparation['selected_version']),None)
    if selected is None:
        raise ValueError('准备包引用的模型版本不存在')
    shared = {r.record_id:r for r in library.experiments()}
    PrivateChipWorkflow._verify_sources([shared[uid] for uid in selected.training_ids])
    PrivateChipWorkflow._verify_sources(library.experiments(preparation['context_key']))


def latest_dynamic_archive(library: ModelLibrary, context_key: str, archive_id: str | None = None) -> dict | None:
    candidates = [a for a in library.archives(context_key) if a.get('kind') == 'specialized_chip_dynamic_model'
        and a.get('model', {}).get('schema') == 'specialized-chip-dynamic-model-v2'
        and 'validation_captures' in a and (archive_id is None or a['archive_id'] == archive_id)]
    return max(candidates, key=lambda a: a.get('created_at_ns', 0)) if candidates else None
