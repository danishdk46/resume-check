import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas
from huggingface_hub import hf_hub_download

from resume_check.text import MIN_WORDS, clean, mask

DATA_FOLDER = Path("data")


@dataclass(frozen=True)
class Dataset:
    name: str
    repo_id: str
    revision: str
    filename: str
    text_column: str


ATLAS = Dataset(
    "atlas", "ahmedheakl/resume-atlas", "3f80ca910fa9964890afb7845c09e239d07b9b1d", "train.csv", "Text"
)
CLASSIC = Dataset(
    "classic", "brackozi/Resume", "dcac2bd6bda1076ee1e1e7625fc08e77530f40f3", "UpdatedResumeDataSet.csv", "Resume"
)


def download(dataset: Dataset) -> Path:
    return Path(
        hf_hub_download(
            dataset.repo_id,
            dataset.filename,
            repo_type="dataset",
            revision=dataset.revision,
            local_dir=DATA_FOLDER / dataset.name,
            token=False,
        )
    )


def prepare(raw: pandas.DataFrame) -> pandas.DataFrame:
    """Mask and clean the texts, and drop resumes that are too short."""
    rows = pandas.DataFrame({"category": raw["category"], "text": raw["text"].fillna("").map(mask)})
    rows["clean"] = rows["text"].map(clean)
    return rows[rows["clean"].str.split().str.len() >= MIN_WORDS].reset_index(drop=True)


def load(dataset: Dataset) -> tuple[pandas.DataFrame, dict]:
    """Return the prepared resumes and a description of the file."""
    path = download(dataset)
    raw = pandas.read_csv(path).rename(columns={"Category": "category", dataset.text_column: "text"})
    rows = prepare(raw)
    description = {
        "repo_id": dataset.repo_id,
        "revision": dataset.revision,
        "file": dataset.filename,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(raw),
        "categories": int(raw["category"].nunique()),
        "empty_texts": int((raw["text"].fillna("").str.strip() == "").sum()),
        "dropped_short_texts": len(raw) - len(rows),
        "rows_used": len(rows),
    }
    return rows, description
