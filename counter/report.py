"""CSV report export."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd

from .line_counter import ObjectCounter


def summary_dataframe(counter: ObjectCounter) -> pd.DataFrame:
    df = pd.DataFrame(counter.summary_rows(), columns=["class", "unique_objects", "in", "out"])
    total = pd.DataFrame([{
        "class": "TOTAL",
        "unique_objects": counter.total_unique,
        "in": counter.total_in,
        "out": counter.total_out,
    }])
    return pd.concat([df, total], ignore_index=True)


def events_dataframe(counter: ObjectCounter) -> pd.DataFrame:
    cols = ["frame", "time_sec", "track_id", "class_name", "direction"]
    return pd.DataFrame([asdict(e) for e in counter.events], columns=cols)


def save_reports(counter: ObjectCounter, out_dir: str | Path = "reports") -> Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = {
        "summary": out / f"summary_{stamp}.csv",
        "events": out / f"events_{stamp}.csv",
    }
    summary_dataframe(counter).to_csv(paths["summary"], index=False)
    events_dataframe(counter).to_csv(paths["events"], index=False)
    return paths
