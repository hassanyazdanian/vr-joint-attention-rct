"""Recreate Table 8 from authorized task scores or inspect its published counts.

Optional private input: one row per child, visit and task. Each observed
integer score is 0 to 3. Missing scores are empty or omitted. No child
identifiers are printed or exported. Run outside a shared environment.
"""
import argparse
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
GROUPS = {0: "Sham", 1: "Training"}
TASKS = {
    1: "Auditory orienting",
    2: "Following the avatar’s head turn",
    3: "Visual tracking",
    4: "Requesting an action",
    5: "Prompted attention sharing",
    6: "Attracting the avatar’s attention",
}
KEY = ["task", "visit", "arm"]
COLS = KEY + ["first_attempt", "assessed"]


def summarize(path):
    if HERE.parent in path.resolve().parents:
        raise ValueError("Keep the controlled input outside the repository.")
    d = pd.read_csv(path, usecols=["id", "group", "time", "task", "score"])
    assert not d[["id", "time", "group", "task"]].isna().any().any()
    assert not d.duplicated(["id", "time", "task"]).any()
    assert d.groupby("id").group.nunique().eq(1).all()
    assert set(d.group) == set(GROUPS) and set(d.time) == {"T1", "T2", "T3"}
    assert set(d.task) == set(TASKS)
    d = d.dropna(subset=["score"]).copy()
    assert d.score.isin([0, 1, 2, 3]).all()
    d["arm"] = d.group.map(GROUPS)
    d["visit"] = d.time
    d["success"] = d.score == 3
    return d.groupby(KEY, as_index=False).agg(
        first_attempt=("success", "sum"), assessed=("id", "size")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, help="Authorized private long CSV")
    args = parser.parse_args()
    published = pd.read_csv(HERE / "aggregates" / "table8_jast.csv")
    assert len(published) == 36 and not published.duplicated(KEY).any()
    if args.scores:
        data = summarize(args.scores)
        pd.testing.assert_frame_equal(
            data[COLS].sort_values(KEY).reset_index(drop=True),
            published[COLS].sort_values(KEY).reset_index(drop=True),
            check_dtype=False,
        )
        print("All 36 cells agree with Table 8.")
    else:
        data = published
        print("Displaying aggregate counts from Table 8. Individual scores were not used.")
    data = data.copy()
    data["cell"] = data.first_attempt.astype(str) + "/" + data.assessed.astype(str)
    out = data.pivot(index="task", columns=["visit", "arm"], values="cell")
    order = pd.MultiIndex.from_product([["T1", "T2", "T3"], ["Training", "Sham"]])
    print(out.reindex(columns=order).rename(index=TASKS).to_string())


if __name__ == "__main__":
    main()
