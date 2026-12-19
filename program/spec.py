from dataclasses import dataclass

import config


@dataclass
class Spec:
    team: int = config.TEAM_ID
    first_season: int = config.FIRST_SEASON
    exclude: tuple = config.EXCLUDE_SEASONS
    new_park_from: int = config.NEW_PARK_FROM
    horizon: str = "preseason"
    promotions: str = None
    min_train: int = config.MIN_TRAIN_SEASONS

    def validate(self):
        if self.horizon not in config.HORIZONS:
            raise ValueError("horizon must be one of %s" % ", ".join(config.HORIZONS))
        if self.min_train < 1:
            raise ValueError("min-train must be at least 1")
        if self.first_season < 1990:
            raise ValueError("first-season must be 1990 or later")
        return self
