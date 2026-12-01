"""Read-only source auditing for recorded sessions, never device discovery."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

from .models import digest


def sha256(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_ndjson(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def confined_path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError("nonempty source path required")
    source = (root / name).resolve()
    if root.resolve() not in source.parents:
        raise ValueError("recorded source path escapes its session")
    return source


def discover_sessions(root: Path) -> list[Path]:
    base = Path(root).resolve()
    if not base.exists():
        raise FileNotFoundError(f"Session root does not exist: {base}")
    rg_bin = shutil.which("rg")
    if rg_bin is not None:
        result = subprocess.run(
            [rg_bin, "--files", str(base), "-g", "session_summary.json", "-g", "frame_manifest.ndjson"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 1:
            return []
        if result.returncode != 0:
            raise subprocess.CalledProcessError(
                result.returncode, result.args, output=result.stdout, stderr=result.stderr
            )
        return sorted({Path(line).resolve().parent for line in result.stdout.splitlines() if line.strip()})
    found: set[Path] = set()
    for name in ("session_summary.json", "frame_manifest.ndjson"):
        for path in base.rglob(name):
            if path.is_file():
                found.add(path.resolve().parent)
    return sorted(found)


def resolve_plan(session: Path) -> tuple[dict | None, dict]:
    direct = session / "session_plan.json"
    if direct.is_file():
        return read_json(direct), {str(direct): sha256(direct)}
    for identity in (session / "explicit_source_identity.json", session / "source_identity.json"):
        if not identity.is_file():
            continue
        sources = read_json(identity)
        candidates = [Path(name) for name in sources if Path(name).suffix.lower() == ".json"]
        for path in candidates:
            if path.is_file() and sha256(path) == sources[str(path)]:
                value = read_json(path)
                if isinstance(value, dict) and "apparatus" in value and "session_id" in value:
                    return value, {str(identity): sha256(identity), str(path): sources[str(path)]}
    return None, {}


def audit_session(session: Path) -> dict:
    session = session.resolve(strict=True)
    plan, plan_sources = resolve_plan(session)
    summary_path, manifest_path = session / "session_summary.json", session / "frame_manifest.ndjson"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    sources = dict(plan_sources)
    for name in ("session_summary.json", "frame_manifest.ndjson", "commands.ndjson", "registered_geometry.json",
                 "operator_annotation.json", "attempt_annotation.json", "data_validity.json", "mpc_solves.json",
                 "analysis_summary.json", "online/online_measurements.ndjson", "provenance/effective_config.json"):
        path = session / name
        if path.is_file():
            sources[str(path)] = sha256(path)
    rows = read_ndjson(manifest_path) if manifest_path.is_file() else []
    seen, paths, missing, changed, previous, clock_errors, raw_bytes = set(), set(), 0, 0, None, 0, 0
    shapes = Counter()
    phases = Counter()
    wall_dates = set()
    gap_frames = 0
    examples = []
    for row in rows:
        stamp = row.get("host_monotonic_s")
        hardware = row.get("hardware_frame_id")
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            raise ValueError("recorded frame clock must be finite")
        identity = (hardware, stamp)
        clock_errors += int(identity in seen or previous is not None and stamp <= previous)
        seen.add(identity)
        previous = stamp
        path = confined_path(session, row["image"])
        paths.add(str(path))
        if not path.is_file():
            missing += 1
            if len(examples) < 3:
                examples.append(str(path))
        else:
            size = path.stat().st_size
            raw_bytes += size
            changed += int(row.get("bytes") is not None and row["bytes"] != size)
        shapes[str(row.get("raw_shape"))] += 1
        phases[str(row.get("phase"))] += 1
        gap_frames += int(bool(row.get("hardware_gap_before_frame")))
        wall = row.get("wall_clock_s")
        if isinstance(wall, (int, float)) and math.isfinite(wall):
            wall_dates.add(datetime.fromtimestamp(wall, timezone.utc).astimezone(timezone.utc).date().isoformat())
    annotations = {name: read_json(session / name) for name in
                   ("operator_annotation.json", "attempt_annotation.json", "data_validity.json") if (session / name).is_file()}
    excluded = any(value.get("exclude_from_model_training") is True for value in annotations.values())
    phases_list = summary.get("segments") or []
    # Session aliases describe acquisition history, not physical chip labels.
    apparatus = (plan or {}).get("apparatus", {})
    layer = summary.get("result_layers") or {}
    return dict(schema="recorded-session-audit-v1", session=str(session), session_key=digest(str(session)),
        source_sha256=sources, plan=plan, annotations=annotations,
        source_manifest_sha256=sha256(manifest_path) if manifest_path.is_file() else None,
        raw_frame_entries=len(rows), unique_frame_identities=len(seen), unique_image_paths=len(paths),
        missing_raw_images=missing, changed_raw_sizes=changed, nonmonotonic_or_duplicate_clocks=clock_errors,
        raw_bytes_present=raw_bytes, missing_examples=examples, shapes=dict(shapes), phases=dict(phases),
        hardware_gap_frames=gap_frames, utc_capture_dates=sorted(wall_dates),
        declared_chip_alias=apparatus.get("chip_id"), chip_alias_status=apparatus.get("chip_id_status"),
        segments=phases_list, completed=layer.get("run_completed", summary.get("completed")),
        captured_measurement_accepted=layer.get("measurement_accepted", summary.get("measurement_accepted")),
        explicitly_excluded_from_model_training=excluded,
        normal_training_eligible=False, physical_measurement_validated=False, control_authorized=False)


def selected_frames(session: Path, hz: int = 5) -> list[dict]:
    if type(hz) is not int or not 2 <= hz <= 10:
        raise ValueError("bounded source sampling rate required")
    rows = read_ndjson(session / "frame_manifest.ndjson")
    selected, previous, last_cell = [], None, None
    if not rows:
        return []
    origin = rows[0]["host_monotonic_s"]
    for row in rows:
        stamp = row["host_monotonic_s"]
        if not math.isfinite(stamp) or previous is not None and stamp <= previous:
            raise ValueError("strict capture order required for causal replay")
        previous = stamp
        cell = math.floor((stamp - origin) * hz)
        if cell != last_cell:
            selected.append(row)
            last_cell = cell
    return selected


def committed_inputs(session: Path, audit: dict) -> dict:
    segments = audit["segments"]
    commands = read_ndjson(session / "commands.ndjson") if (session / "commands.ndjson").is_file() else []
    starts, interruptions, setting, running_checks = [], [], {}, []
    first_start = min((r["observation_started_monotonic"] for r in segments if
                       isinstance(r.get("observation_started_monotonic"), (int, float))), default=None)
    for command in commands:
        sent, received = command.get("sent_monotonic"), command.get("readback_monotonic")
        if (not isinstance(sent, (int, float)) or not isinstance(received, (int, float))
                or not math.isfinite(sent) or not math.isfinite(received) or received < sent):
            raise ValueError("ordered finite command acknowledgements required")
        request, name = command.get("request") or {}, command.get("command_id", "")
        if first_start is not None and sent <= first_start and command.get("ok"):
            if name.startswith("wsp-ch") and request.get("channel") in (1, 2):
                setting[request["channel"]] = float(request["target_ul_min"])
        event = dict(start=sent, end=received, ok=command.get("ok"), command_id=name)
        # LiveSession._verify_running records this exact successful read_rse
        # check. It neither writes a flow setting nor starts/stops a channel.
        # Failed checks and every unrecognised command remain interruptions.
        if (name == 'online-run-state' and request == {'channels': [1, 2]}
                and command.get('ok') is True and command.get('detail') == 'ok'):
            running_checks.append(event)
        else:
            interruptions.append(event)
    if first_start is not None and len(setting) == 2:
        starts.append(dict(at_s=first_start, flow=[setting[1], setting[2]], kind="acknowledged_initial_setting"))
    solves_path = session / "mpc_solves.json"
    if solves_path.is_file():
        for transaction in read_json(solves_path).get("solves", []):
            if transaction.get("transaction_committed"):
                start, end = transaction["transaction_started_monotonic"], transaction["transaction_completed_monotonic"]
                q = transaction["verified_flows_ul_min"]
                if not math.isfinite(start) or not math.isfinite(end) or end < start or len(q) != 2 or not all(math.isfinite(v) and v > 0 for v in q):
                    raise ValueError("verified transaction settings and times required")
                starts.append(dict(at_s=end, flow=q, kind="verified_transaction_readback"))
                interruptions.append(dict(start=start, end=end, ok=True, command_id="verified_transaction"))
    for segment in segments:
        # Recorded observation phases are eligible only outside transaction
        # budgets. The latter explicitly are not physical/device flow readbacks.
        if segment.get("rate_kind") or segment.get("label") == "mpc_transaction":
            continue
        stamp = segment.get("observation_started_monotonic")
        if stamp is None:
            continue
        if not solves_path.is_file():
            if starts and stamp == first_start:
                # Initial WSP acknowledgements contain the protocol-encoded
                # setting, while segment labels may retain nominal integers.
                # Preserve both; never turn the nominal label into a second
                # conflicting device setting or round the readback away.
                starts[0]["nominal_flow"] = [segment.get("q1_ul_min"), segment.get("q2_ul_min")]
                continue
            q = [segment.get("q1_ul_min"), segment.get("q2_ul_min")]
            survey_matches = [c for c in commands if c.get("ok")
                              and c.get("command_id") == "survey_transition"
                              and c.get("readback_monotonic", math.inf) <= stamp
                              and [c.get("request", {}).get("q1"), c.get("request", {}).get("q2")] == q]
            if survey_matches:
                actual = [segment.get("actual_q1"), segment.get("actual_q2")]
                if (not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                            and math.isfinite(v) and v > 0 for v in actual)
                        or any(abs(a-b) > .5 for a, b in zip(actual, q))):
                    raise ValueError("survey transition requires matching actual readbacks")
                starts.append(dict(at_s=stamp, flow=actual, nominal_flow=q,
                                   kind="verified_survey_stage_readback"))
                continue
            if all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in q):
                matching = [c for c in commands if c.get("ok") and c.get("readback_monotonic", math.inf) <= stamp
                            and c.get("request", {}).get("q1_ul_min") == q[0]
                            and c.get("request", {}).get("q2_ul_min") == q[1]]
                if matching:
                    acknowledged = matching[-1]
                    starts.append(dict(at_s=acknowledged["readback_monotonic"], flow=q,
                                       kind="acknowledged_transition_nominal_setting",
                                       encoded_readback_available=False))
    # Keep the explicit verified transaction over a nearby observation label.
    starts.sort(key=lambda r: r["at_s"])
    unique = []
    for row in starts:
        if unique and row["at_s"] == unique[-1]["at_s"]:
            if row["flow"] != unique[-1]["flow"]:
                raise ValueError("conflicting device settings at the same capture time")
            continue
        unique.append(row)
    exclusions = audit.get("node_quality_exclusions", [])
    if any(not isinstance(row.get("start"), (int, float)) or not isinstance(row.get("end"), (int, float))
           or not math.isfinite(row["start"]) or not math.isfinite(row["end"]) or row["end"] <= row["start"]
           for row in exclusions):
        raise ValueError("finite ordered node exclusion intervals required")
    return dict(initial_observation_start=first_start, history=unique, interruptions=interruptions,
                verified_read_only_running_checks=running_checks,
                excluded_intervals=exclusions,
                input_unit="device_setting_ul_min", physical_flow_measured=False)
