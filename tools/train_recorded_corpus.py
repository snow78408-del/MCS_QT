"""Train and register offline experts from audited real sources, retaining exclusions."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pid_control.model_library.corpus_training import (
    derive_measurement_views, evaluate_recorded_sequences, evaluate_static_points, fit_static_models,
    historical_sequences, historical_static_points, reviewed_sequences, reviewed_static_points,
)
from backend.pid_control.model_library.daily_identity import validate_daily_grouping
from backend.pid_control.model_library.session_corpus import read_json, sha256
from backend.pid_control.model_library.storage import ModelLibrary
from backend.pid_control.model_library.trajectory_learning import fit_kernel_prior, fit_neural_trajectory_prior
from tools.benchmark_library_architecture import read_shared_records, source_hashes


def write_new(path: Path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def markdown_report(result: dict) -> str:
    counts = result["counts"]
    lines = ["# 真实记录整理、审核与离线训练", "", "原始文件不覆盖，所有模型仅供离线研究。", "",
             f"审核{counts['audited_sessions']}个会话目录；{counts['new_recorded_sequences']}个光学候选轨迹视图进入研究训练（不是独立实验数）。",
             f"原登记{counts['historical_response_sequences']}条响应完整保留；静态窗口共{counts['static_windows']}个，其中{counts['qualified_static_windows']}个通过各自窗口检查。",
             "不同光学方法是同一原图的不同测量视图，不能相加当成新增实验。", "",
             "## 整芯片留出、逐窗预测", "", "| 测量域 / 方法 / 时域 | 芯片等权log RMSE | 芯片组 | 原始轨迹 | 评分预测 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for key, score in result["prediction"]["summary"].items():
        value = "—" if score["chip_equal_log_rmse"] is None else f"{score['chip_equal_log_rmse']:.5f}"
        lines.append(f"| {key} | {value} | {score['scored_chips']} | {score['scored_sequences']} | {score['predictions']} |")
    lines.extend(["", "未来新指令不会提前进入预测；默认保持已提交设置，事后单列期间又发生新指令的预测。",
                  "正常历史候选与新光学候选质量层、测量方法分开训练；无其他芯片训练数据时明确报告不足。",
                  "神经先验只在至少3个训练芯片组、组内有独立支持和查询轨迹时训练；不足时不把相邻帧伪装成芯片或独立实验。",
                  "静态单芯片域的评测是整采集块留出；跨芯片域才做整芯片留出。输入秩不足不宣称识别两通道作用。",
                  "图像旧尺寸撤回、人工整段排除、缺图、时间异常、事务窗口及无可靠基线均保留；未放宽生产视觉或硬件资格。",
                  "所有时间箱与原图抽样仍相关，评分按轨迹和芯片等权，不能用帧数冒充独立实验量。",
                  "训练对象是候选像素／相对长度信号；这不是已认证的液滴物理尺寸或新动作的真实闭环证据。", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neural-iterations", type=int, default=120)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--supplemental-review", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.neural_iterations <= 2000:
        parser.error("bounded neural training iterations required")
    if not (args.intake / "completion.json").is_file():
        raise ValueError("complete source intake required")
    records = read_shared_records(args.database)
    source_db = sqlite3.connect(args.database.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    archives = [json.loads(r[0]) for r in source_db.execute("SELECT payload FROM archives")]
    groupings = []
    for archive in archives:
        if archive.get("kind") == "operator_daily_chip_grouping":
            try:
                validate_daily_grouping(records, archive)
                groupings.append(archive)
            except ValueError:
                continue
    if len(groupings) != 1:
        source_db.close()
        raise ValueError("one current explicit historical chip grouping required")
    registry = next(r for r in archives if r.get("schema") == "audited-response-library-import-v1")
    historical_audit = read_json(Path(registry["audit"]))
    dataset = next(Path(p) for p in historical_audit["source_sha256"] if p.endswith("dataset.json"))
    if sha256(dataset) != historical_audit["source_sha256"][str(dataset)]:
        source_db.close()
        raise ValueError("registered historical measurements changed")
    protocol = read_json(args.intake / "protocol.json")
    repo = Path(__file__).resolve().parents[1]
    hashes = source_hashes()
    hashes["tools/train_recorded_corpus.py"] = sha256(Path(__file__))
    args.output.mkdir(parents=True, exist_ok=False)
    backup = sqlite3.connect(args.output / "library_before.sqlite3")
    source_db.backup(backup)
    backup.close()
    source_db.close()
    for name in hashes:
        path = args.output / "frozen_source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((repo / name).read_bytes())
    write_new(args.output / "protocol.json", dict(schema="recorded-corpus-training-v1", source_sha256=hashes,
        intake=str(args.intake), intake_inventory_sha256=sha256(args.intake / "inventory.json"),
        historical_dataset_sha256=sha256(dataset), historical_records=[asdict(r) for r in records],
        grouping=groupings[0], neural_iterations=args.neural_iterations, synthetic_training_samples=0,
        operator_evidence=protocol["evidence"], measurement_views=["consensus", "verified", "capsule"],
        supplemental_review=dict(directory=str(args.supplemental_review),
            protocol_sha256=sha256(args.supplemental_review / "protocol.json"),
            reviews_sha256=sha256(args.supplemental_review / "reviews.json")) if args.supplemental_review else None,
        register=args.register, hardware_requested=False, control_authorized=False))
    intake_source = args.intake
    if args.supplemental_review:
        if not (args.supplemental_review / "completion.json").is_file():
            raise ValueError("supplemental geometry review is incomplete")
        combined = read_json(args.intake / "inventory.json")
        extra = read_json(args.supplemental_review / "reviews.json")["reviews"]
        combined["reviews"] = combined["reviews"] + extra
        intake_source = args.output / "combined_intake"
        intake_source.mkdir()
        write_new(intake_source / "inventory.json", combined)
        write_new(intake_source / "completion.json", dict(parent_complete=True, supplemental_complete=True))
    derived = derive_measurement_views(intake_source, args.output / "measurement_views")
    old_sequences = historical_sequences(records, groupings[0])
    new_sequences, rejected_sequences = reviewed_sequences(derived)
    sequences = old_sequences + new_sequences
    points = historical_static_points(dataset) + reviewed_static_points(derived, protocol["optical_assets"])
    write_new(args.output / "sequences.json", dict(sequences=[asdict(s) for s in sequences], rejected=rejected_sequences))
    write_new(args.output / "static_points.json", points)
    import torch
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        prediction = evaluate_recorded_sequences(sequences, neural_iterations=args.neural_iterations,
            progress=lambda r: print(json.dumps(r), flush=True))
        final_models, final_model_rejections = [], []
        for domain, quality in sorted({(s.measurement_domain, s.quality_scope) for s in sequences}):
            members = [s for s in sequences if s.measurement_domain == domain and s.quality_scope == quality]
            final_models.append(fit_kernel_prior(members))
            try:
                final_models.append(fit_neural_trajectory_prior(members, iterations=args.neural_iterations))
            except ValueError as error:
                final_model_rejections.append(dict(domain=domain, quality_scope=quality, reason=str(error)))
    finally:
        torch.set_num_threads(old_threads)
    static = evaluate_static_points(points)
    static_models = fit_static_models(points)
    inventory = read_json(args.intake / "inventory.json")
    counts = dict(audited_sessions=inventory["session_count"], historical_response_sequences=len(old_sequences),
        new_recorded_sequences=len(new_sequences), unique_new_source_sessions=len({s.source_session for s in new_sequences}),
        total_sequences=len(sequences), static_windows=len(points), qualified_static_windows=sum(p["qualified_candidate_signal"] for p in points),
        prediction_rows=len(prediction["predictions"]), final_dynamic_models=len(final_models), static_models=len(static_models),
        source_roles=dict(Counter(a.get("intake_role", "unknown") for a in inventory["sessions"])))
    result = dict(schema="recorded-corpus-training-result-v1", counts=counts, prediction=prediction,
        static_evaluation=static, final_models=final_models, static_models=static_models, rejected_sequences=rejected_sequences,
        final_model_rejections=final_model_rejections,
        source="recorded_experiments_only", hardware_requested=False, control_authorized=False)
    write_new(args.output / "results.json", result)
    with (args.output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(markdown_report(result))
    expected = {name: sha256(repo / name) for name in hashes}
    if expected != hashes:
        raise ValueError("training source changed; completion withheld")
    source_metadata = {}
    for sequence in sequences:
        for name, fingerprint in sequence.source_sha256.items():
            if name in source_metadata and source_metadata[name] != fingerprint:
                raise ValueError("inconsistent source metadata versions")
            source_metadata[name] = fingerprint
    for name, fingerprint in source_metadata.items():
        if sha256(Path(name)) != fingerprint:
            raise ValueError("input source changed during model training")
    if sha256(args.intake / "inventory.json") != read_json(args.output / "protocol.json")["intake_inventory_sha256"]:
        raise ValueError("source inventory changed during training")
    if args.register:
        library = ModelLibrary(args.database)
        entries = []
        for audit in inventory["sessions"]:
            entries.append(library.archive(dict(kind="recorded_session_dataset", audit=audit,
                corpus_protocol_sha256=sha256(args.intake / "protocol.json"), normal_training_eligible=False,
                control_authorized=False)))
        for model in final_models + static_models:
            entries.append(library.archive(dict(kind="recorded_research_model", model=model,
                training_corpus_sha256=sha256(args.output / "sequences.json"), control_authorized=False)))
        for sequence in sequences:
            entries.append(library.archive(dict(kind="recorded_training_sequence", sequence=asdict(sequence),
                                                version=sequence.version, control_authorized=False)))
        entries.append(library.archive(dict(kind="recorded_static_dataset", source=str(args.output / "static_points.json"),
            source_sha256=sha256(args.output / "static_points.json"), windows=len(points),
            qualified_windows=counts["qualified_static_windows"], control_authorized=False)))
        write_new(args.output / "registration.json", dict(archive_ids=entries, raw_experiments_rewritten=False,
            formal_models_rewritten=False, normal_qualification_granted=False))
    write_new(args.output / "completion.json", dict(source_unchanged=True, counts=counts, registered=args.register,
        synthetic_training_samples=0, formal_control_authorized=False))
    print(json.dumps(counts), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
