"""Join authored task inputs with evaluator-only labels by scenario ID."""

from .paths import resolve_dataset_paths
from .schemas.scenario import ScenarioSuite
from .utils.file_utils import DATA_DIR, read_json, read_jsonl, records_by_id


def load_scenario_suite(data_dir=DATA_DIR, *, version=None):
    paths = resolve_dataset_paths(data_dir, version=version)
    manifest = read_json(paths.manifest)
    tasks = records_by_id(read_jsonl(paths.reference(manifest.pop("tasks_file"))), "id")
    outcomes = records_by_id(read_jsonl(paths.reference(manifest.pop("outcomes_file"))), "id")
    if tasks.keys() != outcomes.keys():
        raise ValueError(f"Task and ground-truth IDs differ: {sorted(tasks.keys() ^ outcomes.keys())}")

    scenarios = []
    for case_id, task in tasks.items():
        outcome = outcomes[case_id]
        overlap = (task.keys() & outcome.keys()) - {"id"}
        if overlap:
            raise ValueError(f"{case_id} has fields in both task and ground truth: {sorted(overlap)}")
        scenarios.append({**task, **outcome})
    suite = {**manifest, "scenarios": scenarios}
    ScenarioSuite.model_validate(suite)
    return suite


def load_split_assignments(paths, task_ids):
    """Validate the versioned split assignments and keep related variants together."""
    dataset_version = read_json(paths.manifest)["dataset_version"]
    split = read_json(paths.split_manifest)
    catalogue = read_json(paths.scenario_catalogue)
    if any(record.get("schema_version") != 1 or record.get("dataset_version") != dataset_version
           for record in (split, catalogue)):
        raise ValueError("Split manifest and scenario catalogue must declare the selected dataset version.")
    assignments = split["task_splits"]
    rows = records_by_id(catalogue["scenarios"], "id")
    if assignments.keys() != set(task_ids) or rows.keys() != assignments.keys():
        raise ValueError("Split manifest and catalogue must cover each executable task once.")
    groups = {}
    for task_id, selected in assignments.items():
        row = rows[task_id]
        group = row["group_id"]
        tags = row["tags"]
        if (selected not in {"train", "validation", "test"} or not group or not row["primary_family"]
                or row["difficulty"] not in {"easy", "medium", "hard"}
                or not isinstance(tags, list) or not tags or any(not isinstance(tag, str) or not tag for tag in tags)):
            raise ValueError(f"Invalid split or catalogue entry for {task_id}.")
        if groups.setdefault(group, selected) != selected:
            raise ValueError(f"Scenario group {group} appears in multiple splits.")
    return assignments
