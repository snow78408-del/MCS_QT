import hashlib

from tools.build_remeasured_private_models import late_nodes


def rows():
    return [
        dict(
            status="reviewed_optical_candidates",
            session="capture",
            stage_id=str(q),
            flow=[q, 20.0],
            source_sha256=hashlib.sha256(f"{q}-{t}".encode()).hexdigest(),
            source=f"{q}-{t}.png",
            session_offset_s=t,
            mean_length_ratio=2.0 + q / 100.0,
        )
        for q in (40.0, 60.0, 90.0)
        for t in (100.0, 104.0, 110.0, 114.0, 120.0, 124.0, 130.0)
    ]


def test_sparse_replay_builds_only_source_supported_private_nodes():
    tasks, files, excluded = late_nodes("20261113", rows())
    assert len(tasks) == 1 and len(tasks[0]) == 3
    assert all(n.quality_scope == "unvalidated_optical_candidate" for n in tasks[0])
    assert len(files) == 21
    assert not excluded


def test_unresolved_images_cannot_disappear_from_recognition_fraction():
    data = rows()
    for row in data:
        if row["session_offset_s"] <= 110.0:
            row["status"] = "recognition_unresolved"
            row.pop("mean_length_ratio")
    tasks, _, excluded = late_nodes("20261113", data)
    assert not tasks
    assert excluded["insufficient_recognized_fraction"] == 21


def test_node_qc_exclusion_is_preserved_and_invalid_flow_never_trains():
    data = rows()
    for row in data:
        if row["flow"][0] == 40.0:
            row["node_quality_excluded"] = True
        elif row["flow"][0] == 60.0:
            row["flow"][0] = 20.0
    tasks, _, excluded = late_nodes("20261113", data)
    assert not tasks
    assert excluded["outside_controller_flow_invariants"] == 7
    assert excluded["source_or_transaction_excluded"] == 7


def test_current_scan_policy_retains_recorded_thirty_twenty_private_nodes():
    data = rows()
    for row in data:
        if row["flow"][0] == 40.0:
            row["flow"][0] = 30.0
    tasks, _, excluded = late_nodes("20261113", data)
    assert not excluded
    assert any(node.flow == (30.0, 20.0) for task in tasks for node in task)


def test_two_input_data_builds_supported_segments_instead_of_disappearing():
    data = rows()
    for row in data:
        row["flow"][1] = {40.0: 18.0, 60.0: 22.0, 90.0: 25.0}[row["flow"][0]]
    tasks, _, _ = late_nodes("20261110", data)
    assert len(tasks) == 2
    assert all(len(task) == 2 for task in tasks)
    assert len({n.flow for task in tasks for n in task}) == 3
