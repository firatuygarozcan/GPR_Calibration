"""Original split is preserved; calibration days are a deterministic, representative subset."""

import pytest

from gpr_calibration.config import SEASON_ORDER
from gpr_calibration.timeline import block_centre_days, calibration_split, portion_of_day, seasonal_train_test_split

ORIGINAL_WINTER_TRAINING = [1, 4, 7, 10, 13, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 48, 51, 54, 57, 60,
                            338, 341, 344, 347, 350, 354, 357, 360, 363, 366]


def test_original_winter_split_is_unchanged():
    split = seasonal_train_test_split(366)["winter"]
    assert split["training_days"] == ORIGINAL_WINTER_TRAINING
    assert len(split["test_days"]) == 61
    assert set(split["test_days"]).isdisjoint(ORIGINAL_WINTER_TRAINING)


def test_winter_calibration_split():
    split = calibration_split("winter")
    assert split["calibration_days"] == [7, 26, 44, 338, 357]  # Jan 7, Jan 26, Feb 13, Dec 3, Dec 22
    assert split["original_training_days"] == ORIGINAL_WINTER_TRAINING
    assert len(split["training_days"]) == 25
    assert set(split["calibration_days"]) <= set(ORIGINAL_WINTER_TRAINING)
    assert set(split["calibration_days"]).isdisjoint(split["training_days"])
    assert split["test_days"] == seasonal_train_test_split(366)["winter"]["test_days"]
    portions = {portion_of_day("winter", d) for d in split["calibration_days"]}
    assert portions == {"jan_feb", "december"}


def test_block_centre_rule():
    assert block_centre_days(list(range(30)), 5) == [2, 8, 14, 20, 26]
    assert block_centre_days(list(range(10)), 3) == [1, 5, 8]
    with pytest.raises(ValueError):
        block_centre_days([1, 2], 2)


@pytest.mark.parametrize("season", SEASON_ORDER)
def test_split_is_defined_for_every_season(season):
    split = calibration_split(season)
    assert len(split["calibration_days"]) == 5 and len(split["training_days"]) == 25
    assert sorted(split["training_days"] + split["calibration_days"] + split["test_days"]) == sorted(split["all_days"])
