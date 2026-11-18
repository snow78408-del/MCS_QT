"""Bounded survey executor with injectable device/clock/persistence boundaries."""
from __future__ import annotations

import copy
import math
from typing import Protocol

from .chip_survey import SurveyConfig, assess_endpoint, check_step, freeze_predictor, summarize_survey, survey_block_budget


class SurveyIO(Protocol):
    def clock(self) -> float: ...
    def check(self) -> None: ...
    def apply(self, qc: float, qd: float) -> tuple[float, float, float, float]: ...
    def observe(self) -> list[dict]: ...
    def wait(self, seconds: float) -> None: ...
    def save(self, event: dict) -> None: ...
    def progress(self, values: dict) -> None: ...


class SurveyRunner:
    def __init__(self, plan: dict, io: SurveyIO, history: dict | None = None) -> None:
        self.plan, self.io = plan, io
        self.config = SurveyConfig(**plan["config"])
        self.records = copy.deepcopy((history or {}).get("records", []))
        self.references = copy.deepcopy((history or {}).get("block_references", []))
        self.frozen = copy.deepcopy((history or {}).get("frozen_predictor"))
        if history and history["campaign_id"] != plan["campaign_id"]:
            raise ValueError("续测节点或芯片条件与原测量不一致")
        if [r["index"] for r in self.records] != list(range(len(self.records))):
            raise ValueError("续测记录必须是完整连续前缀")
        for record, node in zip(self.records, plan["nodes"]):
            if any(record.get(k) != node[k] for k in node):
                raise ValueError("续测节点与原计划不符")
            if not record['endpoint'].get('measurement_valid', record['endpoint'].get('steady', False)):
                raise ValueError('续测记录含缺测节点；请先复核并重新测量该节点，不能跳过继续')
        self.start = io.clock()
        self.last_charge = self.start
        self.delivery = [0., 0.]
        self.upper_rates = [max(n["qc"] for n in plan["nodes"])+.5,
                            max(n["qd"] for n in plan["nodes"])+.5]
        self.current = (self.config.qc, self.config.qd)
        self.first_measurement = True
        self.measurement_review_required = False

    def _check(self) -> None:
        self.io.check()
        now = self.io.clock()
        elapsed = now-self.last_charge
        if elapsed < 0:
            raise RuntimeError("测量时钟倒退")
        self.delivery = [used+rate*elapsed/60. for used, rate in zip(self.delivery, self.upper_rates)]
        self.last_charge = now
        reserve = self.config.stop_reserve_seconds
        if now-self.start+reserve > self.config.max_session_seconds:
            raise RuntimeError("本次测量时间预算已到，保留停机时间")
        if any(used+rate*reserve/60. > cap for used, rate, cap in zip(
                self.delivery, self.upper_rates, (self.config.usable_oil_ul, self.config.usable_water_ul))):
            raise RuntimeError("本次可用液量达到安全上限，保留停机液量")

    def _can_fit_node(self) -> bool:
        self._check()
        seconds = self.config.max_node_seconds+self.config.transaction_seconds+self.config.stop_reserve_seconds
        return (self.io.clock()-self.start+seconds <= self.config.max_session_seconds and
                all(used+rate*seconds/60. <= cap for used, rate, cap in zip(
                    self.delivery, self.upper_rates, (self.config.usable_oil_ul, self.config.usable_water_ul))))

    def _measure(self, node: dict) -> dict:
        self._check()
        check_step(self.current, (node["qc"], node["qd"]), self.config.max_step_fraction)
        sent = self.io.clock()
        actual_qc, actual_qd, command_started, origin = self.io.apply(node["qc"], node["qd"])
        self._check()
        earliest = self.start if self.first_measurement else sent
        self.first_measurement = False
        if (not earliest <= command_started <= origin <= self.io.clock() or
                origin-command_started > self.config.transaction_seconds or
                self.io.clock()-sent > self.config.transaction_seconds):
            raise RuntimeError("泵事务时间无效或超过已预留事务预算")
        if (any(not math.isfinite(actual) or actual <= 0 for actual in (actual_qc, actual_qd)) or
                any(abs(actual/target-1) > .005 for actual, target in zip((actual_qc, actual_qd), (node["qc"], node["qd"])))):
            raise RuntimeError("节点流量回读与请求不一致")
        self.current = (actual_qc, actual_qd)
        receipt = dict(node=node, actual_qc=actual_qc, actual_qd=actual_qd,
                       command_started=command_started, readback_completed=origin)
        self.io.save(dict(event="transaction", **receipt))
        samples, seen = [], set()
        valid_count = 0
        next_endpoint = self.config.node_seconds
        while True:
            self._check()
            now = self.io.clock()
            for row in self.io.observe():
                identity = (row.get("session_id"), row.get("droplet_id"))
                if identity in seen:
                    continue
                seen.add(identity)
                if (row.get("sample_start_monotonic", -1) < origin or
                        not origin <= row.get("capture_monotonic", -1) <= now):
                    continue
                samples.append(row)
                valid_count += int(bool(row.get("quality_valid")))
                self.io.save(dict(event="sample", node_index=node["index"], **row))
            elapsed = now-origin
            self.io.progress(dict(status="running", phase=node["label"], node_index=node["index"],
                                  node_elapsed_s=elapsed, node_minimum_s=self.config.node_seconds,
                                  valid_samples=valid_count,
                                  delivery_upper_ul=list(self.delivery)))
            if elapsed >= next_endpoint:
                endpoint = assess_endpoint(samples, origin, now, self.config)
                if endpoint["steady"] or elapsed >= self.config.max_node_seconds:
                    result = dict(**node, endpoint=endpoint, command=receipt, observed_seconds=elapsed)
                    self.io.save(dict(event="endpoint", result=result))
                    return result
                next_endpoint = min(next_endpoint+self.config.extension_seconds, self.config.max_node_seconds)
            self.io.wait(min(.2, max(.001, next_endpoint-elapsed)))

    def run(self) -> dict:
        if len(self.records) >= len(self.plan["nodes"]):
            raise ValueError("本计划已测完，请查看结果或另建补测计划")
        if survey_block_budget(self.plan, len(self.records))["guaranteed_plan_nodes"] < 1:
            raise ValueError("本次液量或时长不足以容纳参考、完整节点及停机余量")
        if not self._can_fit_node():
            raise ValueError("本次液量或时长不足以容纳一个完整节点及停机余量")
        if self.records:
            # Every refill/session break is explicit: establish a fresh reference,
            # rather than silently joining histories separated by a pump restart.
            reference = dict(self.plan["nodes"][0], label="C-resume", index=-1)
            ref = self._measure(reference)
            self.references.append(ref)
            original = self.records[0]["endpoint"]
            if (not ref["endpoint"]["steady"] or not original["steady"] or
                    abs(ref["endpoint"]["diameter_um"]/original["diameter_um"]-1) > .05):
                raise RuntimeError("续测参考点未通过或相对首次参考偏移超过5%；请另建芯片状态测量轮次")
        measured = 0
        for node in self.plan["nodes"][len(self.records):]:
            if measured >= self.config.max_nodes or not self._can_fit_node():
                break
            if node["role"] == "validation" and self.frozen is None:
                self.frozen = freeze_predictor(self.records, self.plan["nodes"])
                self.io.save(dict(event="model_frozen_before_validation", model=self.frozen))
            self.records.append(self._measure(node))
            measured += 1
            if not self.records[-1]['endpoint'].get('measurement_valid', False):
                # Retain the failed node and raw source evidence, then return
                # to the owner's existing verified-stop path before any move.
                self.measurement_review_required = True
                self.io.save(dict(event='measurement_review_required', node_index=node['index'],
                                  reason=self.records[-1]['endpoint']['reason']))
            self.io.save(dict(event="checkpoint", checkpoint=self.checkpoint()))
            if self.measurement_review_required:
                break
        return self.checkpoint()

    def checkpoint(self) -> dict:
        return dict(schema="private-chip-survey-checkpoint-v1", campaign_id=self.plan["campaign_id"],
                    context_key=self.plan["context_key"], records=self.records,
                    block_references=self.references, frozen_predictor=self.frozen,
                    status="measurement_review_required" if self.measurement_review_required else
                           "complete" if len(self.records) == len(self.plan["nodes"]) else "partial",
                    summary=summarize_survey(self.records, self.frozen, self.references),
                    delivery_upper_ul=list(self.delivery), control_authorized=False)
