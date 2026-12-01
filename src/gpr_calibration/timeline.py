"""SimBench timeline, seasons and day splits.

The timeline and the original seasonal 30-day split are ported unchanged from
PhI-GPR ``seasonal/dsse.py`` (d8f7825). New here: the deterministic selection
of calibration days among the original training days and the three-way split
``train (25) / calibration (5) / test (unchanged)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    N_CALIBRATION_DAYS,
    N_TRAINING_DAYS_PER_SEASON,
    SEASON_DAY_RANGES,
    SEASON_ORDER,
)

EXPECTED_SIMBENCH_YEAR = 2016
EXPECTED_YEAR_STEPS = 35136
EXPECTED_YEAR_DAYS = 366
EXPECTED_SPRING_DST_DATE = "2016-03-27"
EXPECTED_AUTUMN_DST_DATE = "2016-10-30"


# ---------------------------------------------------------------------------
# SimBench timeline (PhI-GPR, unchanged)
# ---------------------------------------------------------------------------


def _profile_time_frames(net):
    profiles = net.get("profiles", None)
    if not isinstance(profiles, dict):
        raise RuntimeError("The loaded SimBench network does not expose net.profiles as a dictionary.")
    frames = [
        (str(name), frame)
        for name, frame in profiles.items()
        if isinstance(frame, pd.DataFrame) and "time" in frame.columns and not frame.empty
    ]
    if not frames:
        raise RuntimeError("No SimBench profile table with a `time` column was found in net.profiles.")
    return frames


def build_simbench_timeline(net):
    """Timestep table from SimBench's own profile ``time`` column.

    The row position is the unique ``simbench_step``; the local-clock label is not
    unique on the autumn DST day and is kept as metadata only.
    """
    time_frames = _profile_time_frames(net)
    reference_name, reference_frame = time_frames[0]
    labels = reference_frame["time"].astype(str).reset_index(drop=True)
    for name, frame in time_frames[1:]:
        if not frame["time"].astype(str).reset_index(drop=True).equals(labels):
            raise RuntimeError(f"SimBench profile time axes differ between '{reference_name}' and '{name}'.")
    parsed = pd.to_datetime(labels, format="%d.%m.%Y %H:%M", errors="raise")
    timeline = pd.DataFrame(
        {
            "simbench_step": np.arange(len(labels), dtype=int),
            "timestamp": labels.to_numpy(),
            "date": parsed.dt.strftime("%Y-%m-%d").to_numpy(),
            "day_of_year": parsed.dt.dayofyear.astype(int).to_numpy(),
        }
    )
    timeline["step_in_day"] = timeline.groupby("date", sort=False).cumcount().astype(int)
    return timeline


def validate_simbench_timeline(timeline):
    """Validate the 2016 SimBench timeline (step count, DST days, duplicated labels)."""
    if timeline.empty:
        raise RuntimeError("SimBench timeline is empty.")
    if not np.array_equal(timeline["simbench_step"].to_numpy(dtype=int), np.arange(len(timeline))):
        raise RuntimeError("simbench_step must be the unique contiguous row position 0..N-1.")
    day_counts = timeline.groupby("date", sort=False).size().astype(int)
    years = sorted(pd.to_datetime(timeline["date"]).dt.year.unique().tolist())
    if years != [EXPECTED_SIMBENCH_YEAR]:
        raise RuntimeError(f"Expected the SimBench profile year {EXPECTED_SIMBENCH_YEAR}, got {years}.")
    if len(timeline) != EXPECTED_YEAR_STEPS:
        raise RuntimeError(f"Expected {EXPECTED_YEAR_STEPS} SimBench timesteps, got {len(timeline)}.")
    if timeline["date"].nunique() != EXPECTED_YEAR_DAYS:
        raise RuntimeError(f"Expected {EXPECTED_YEAR_DAYS} calendar days.")
    spring = int(day_counts.get(EXPECTED_SPRING_DST_DATE, -1))
    autumn = int(day_counts.get(EXPECTED_AUTUMN_DST_DATE, -1))
    if spring != 92 or autumn != 100:
        raise RuntimeError(f"Unexpected DST day lengths: spring {spring}, autumn {autumn}.")
    normal = day_counts.drop([EXPECTED_SPRING_DST_DATE, EXPECTED_AUTUMN_DST_DATE], errors="ignore")
    if (normal != 96).any():
        raise RuntimeError("All non-DST days must contain 96 SimBench timesteps.")
    duplicate_labels = int((timeline["timestamp"].value_counts() > 1).sum())
    if duplicate_labels != 4:
        raise RuntimeError(f"Expected four duplicated local-clock labels on the autumn DST day, got {duplicate_labels}.")
    return {
        "total_timesteps": int(len(timeline)),
        "total_days": int(timeline["date"].nunique()),
        "spring_dst_timesteps": spring,
        "autumn_dst_timesteps": autumn,
        "normal_day_timesteps": 96,
        "duplicate_local_timestamp_labels": duplicate_labels,
        "rows_participating_in_duplicate_local_timestamps": int(timeline["timestamp"].duplicated(keep=False).sum()),
    }


# ---------------------------------------------------------------------------
# Seasons and the original split (PhI-GPR, unchanged)
# ---------------------------------------------------------------------------


def season_days(season, n_available_days=366):
    if season not in SEASON_DAY_RANGES:
        raise KeyError(f"Unknown season: {season}")
    days = []
    for start, end in SEASON_DAY_RANGES[season]:
        days.extend(range(int(start), int(end) + 1))
    if any(day > int(n_available_days) for day in days):
        raise ValueError(f"Season '{season}' requires day {max(days)}, only {n_available_days} available.")
    return days


def season_for_day(day):
    day = int(day)
    for season in SEASON_ORDER:
        for start, end in SEASON_DAY_RANGES[season]:
            if int(start) <= day <= int(end):
                return season
    raise ValueError(f"Day {day} is outside the configured seasonal ranges.")


def distributed_days_from_candidates(candidates, n_days):
    """Select whole days approximately evenly over an ordered candidate list (PhI-GPR)."""
    candidates = [int(day) for day in candidates]
    if n_days < 1 or n_days > len(candidates):
        raise ValueError(f"Cannot select {n_days} days from {len(candidates)} candidates.")
    if n_days == len(candidates):
        return candidates.copy()
    indices = np.rint(np.linspace(0, len(candidates) - 1, n_days)).astype(int)
    selected_indices = sorted(set(int(index) for index in indices))
    if len(selected_indices) < n_days:
        available = [i for i in range(len(candidates)) if i not in selected_indices]
        while len(selected_indices) < n_days:
            index = max(available, key=lambda i: (min(abs(i - chosen) for chosen in selected_indices), -i))
            selected_indices.append(index)
            available.remove(index)
    selected_indices = sorted(selected_indices[:n_days])
    return [candidates[index] for index in selected_indices]


def seasonal_train_test_split(n_available_days, n_training_days=N_TRAINING_DAYS_PER_SEASON):
    """Original PhI-GPR split: 30 distributed training days per season, all others are test days."""
    splits = {}
    for season in SEASON_ORDER:
        candidates = season_days(season, n_available_days)
        if n_training_days >= len(candidates):
            raise ValueError(f"Season '{season}' has too few days for {n_training_days} training days.")
        training = distributed_days_from_candidates(candidates, n_training_days)
        training_set = set(training)
        splits[season] = {
            "all_days": candidates,
            "training_days": training,
            "test_days": [day for day in candidates if day not in training_set],
            "unused_days": [],
        }
    return splits


def day_noise_seed(base_seed, day):
    sequence = np.random.SeedSequence([int(base_seed), int(day)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


# ---------------------------------------------------------------------------
# Calibration days (new)
# ---------------------------------------------------------------------------


def block_centre_days(ordered_days, n_days):
    """Stratified selection: split ``ordered_days`` into ``n_days`` consecutive
    blocks (``numpy.array_split``) and take the centre of each block (lower
    middle for even block sizes).

    With 30 chronologically ordered winter training days and 5 calibration days
    every block holds 6 training days and the selected positions are 2, 8, 14, 20
    and 26, i.e. days 7, 26, 44, 338 and 357 (7 Jan, 26 Jan, 13 Feb, 3 Dec,
    22 Dec 2016): three in Jan-Feb, two in December. Each calibration day
    represents one fifth of the ordered training days, and the season's first
    and last training days (1 Jan, 31 Dec holidays) are not used. The rule is
    purely calendar based; it does not look at loads, residuals or test data.
    """
    ordered_days = [int(day) for day in ordered_days]
    if not 1 <= n_days < len(ordered_days):
        raise ValueError(f"Cannot hold out {n_days} of {len(ordered_days)} days.")
    positions = []
    for block in np.array_split(np.arange(len(ordered_days)), n_days):
        positions.append(int(block[(len(block) - 1) // 2]))
    return [ordered_days[position] for position in positions]


def season_portions(season):
    """Named calendar portions of a season, e.g. winter -> Jan-Feb and December."""
    ranges = SEASON_DAY_RANGES[season]
    if season == "winter":
        names = ["jan_feb", "december"]
    else:
        names = [f"part_{i + 1}" for i in range(len(ranges))]
    return {name: (int(start), int(end)) for name, (start, end) in zip(names, ranges)}


def portion_of_day(season, day):
    for name, (start, end) in season_portions(season).items():
        if start <= int(day) <= end:
            return name
    raise ValueError(f"Day {day} is not in season {season}.")


def calibration_split(season, n_available_days=366, n_calibration_days=N_CALIBRATION_DAYS):
    """Three-way split of one season.

    * ``original_training_days``: the 30 PhI-GPR training days, unchanged;
    * ``calibration_days``: ``n_calibration_days`` of them (block-centre rule);
    * ``training_days``: the remaining 25, used to fit the GP;
    * ``test_days``: the original PhI-GPR test days, unchanged.
    """
    original = seasonal_train_test_split(n_available_days)[season]
    ordered_training = list(original["training_days"])  # season order (Jan..Feb, Dec)
    calibration = block_centre_days(ordered_training, n_calibration_days)
    calibration_set = set(calibration)
    training = [day for day in ordered_training if day not in calibration_set]
    test = list(original["test_days"])

    # Integrity checks: disjoint, complete, and every season portion represented.
    if set(training) & set(test) or set(calibration) & set(test) or set(training) & calibration_set:
        raise RuntimeError("Training, calibration and test days overlap.")
    if sorted(training + calibration + test) != sorted(original["all_days"]):
        raise RuntimeError("The three-way split does not cover the season exactly once.")
    portions = season_portions(season)
    missing = [name for name in portions if not any(portion_of_day(season, d) == name for d in calibration)]
    if missing:
        raise RuntimeError(f"Calibration days miss the season portion(s) {missing}.")
    return {
        "season": season,
        "all_days": list(original["all_days"]),
        "original_training_days": ordered_training,
        "training_days": training,
        "calibration_days": calibration,
        "test_days": test,
        "calibration_day_rule": "block_centre",
    }


def day_table(split, timeline):
    """One row per season day: role, date, weekday, portion, number of timesteps."""
    roles = {}
    for day in split["training_days"]:
        roles[day] = "train"
    for day in split["calibration_days"]:
        roles[day] = "calibration"
    for day in split["test_days"]:
        roles[day] = "test"
    first = timeline.drop_duplicates("day_of_year").set_index("day_of_year")
    counts = timeline.groupby("day_of_year").size()
    rows = []
    for day in split["all_days"]:
        date = pd.Timestamp(first.loc[day, "date"])
        rows.append(
            {
                "season": split["season"],
                "day_of_year": int(day),
                "date": date.strftime("%Y-%m-%d"),
                "weekday": date.day_name(),
                "is_weekend": bool(date.dayofweek >= 5),
                "portion": portion_of_day(split["season"], day),
                "role": roles[day],
                "original_role": "train" if day in set(split["original_training_days"]) else "test",
                "n_timesteps": int(counts.loc[day]),
            }
        )
    return pd.DataFrame(rows)
