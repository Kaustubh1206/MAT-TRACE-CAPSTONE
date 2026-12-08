"""Resolve dataset and collection paths."""

import re
from dataclasses import dataclass
from pathlib import Path

from .utils.file_utils import DATABASE_FILES, DATA_DIR, read_json


def contained_path(root, reference):
    path = (root / reference).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path must stay within {root}: {reference}")
    return path


DATASET_VERSION = "retail-v3.0"
DATASET_DIR = DATA_DIR / "retail_v3"


@dataclass(frozen=True)
class DatasetPaths:
    """All files of the retail dataset, relative to its root folder (data/retail_v3)."""
    root: Path

    @property
    def manifest(self):
        return self.root / "dataset_manifest.json"

    @property
    def database(self):
        return self.root / "database"

    @property
    def policy(self):
        return self.root / "policies" / "policies.json"

    @property
    def split_manifest(self):
        return self.root / "splits" / "split_manifest.json"

    @property
    def scenario_catalogue(self):
        return self.root / "scenarios" / "scenario_catalogue.json"

    def reference(self, filename):
        return contained_path(self.root, filename)

    def reference_files(self, manifest):
        """Every file a run depends on. Collections store their hashes to detect later edits."""
        return (
            self.manifest, self.reference(manifest["tasks_file"]), self.reference(manifest["outcomes_file"]),
            *(self.policy if name == "policies.json" else self.database / name for name in DATABASE_FILES),
            self.split_manifest, self.scenario_catalogue,
        )


def resolve_dataset_paths(data_dir=DATA_DIR, *, version=None):
    """Return the paths of the retail-v3.0 dataset (the only dataset in this project)."""
    if version not in (None, DATASET_VERSION):
        raise ValueError(f"Unknown dataset version {version!r}; only {DATASET_VERSION} is available.")
    paths = DatasetPaths(Path(data_dir).resolve() / DATASET_DIR.name)
    if not paths.manifest.is_file():
        raise FileNotFoundError(f"No dataset manifest at {paths.manifest}.")
    return paths


def collection_paths(data_dir, name):
    """The files of one collection.

        data/executions/<name>/raw_traces/                         one trace per execution (Phase 3)
        data/executions/<name>/ground_truth/execution_labels.jsonl the labels (Phase 2), for evaluation only
        data/executions/<name>/collection_manifest.json            executions, splits and file names
        data/processed/<name>/transition_units/transitions.jsonl   Transition Units (Phase 3)
        data/processed/<name>/dependency_graphs/graphs.jsonl       dependency graphs (Phase 3)
    """
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Collection name must use letters, digits, hyphens, or underscores.")
    execution = Path(data_dir) / "executions" / name
    processed = Path(data_dir) / "processed" / name
    return {
        "traces": execution / "raw_traces",
        "labels": execution / "ground_truth" / "execution_labels.jsonl",
        "transitions": processed / "transition_units" / "transitions.jsonl",
        "graphs": processed / "dependency_graphs" / "graphs.jsonl",
        "manifest": execution / "collection_manifest.json",
    }


def collection_manifest_path(data_dir, name):
    root = Path(data_dir).resolve()
    return contained_path(root, collection_paths(root, name)["manifest"])


def collection_artifact_path(data_dir, collection, filename, kind):
    """Resolve a file named in the manifest and check it stays in the collection's own folder.

    `kind` is "traces", "labels", "transitions" or "graphs".
    """
    root = Path(data_dir).resolve()
    path = (root / filename).resolve()
    default = collection_paths(root, collection.collection)[kind]
    scope = default if kind == "traces" else default.parent
    if not path.is_relative_to(scope) or path.suffix != ".jsonl":
        raise ValueError(f"Expected a {kind} JSONL path under {scope}: {filename}")
    return path


def split_feature_paths(data_dir, collection, explicit=None):
    """Folder with schema.json and the split CSVs: data/features/<collection>, or `explicit` if given.

    Returned twice (schema folder, CSV folder) because callers still unpack two values.
    """
    directory = explicit if explicit is not None else Path(data_dir) / "features" / collection.collection
    return directory, directory
