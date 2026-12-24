from dataclasses import dataclass

METRES_PER_CELL = 0.5
SPEED_OF_SOUND = 343.0
MAP_RESOLUTION = 4
IMAGE_MAX_SIDE = 640

NOISE_LEVELS = {
    "Silent": None, "Low": 30, "20 dB": 20, "Medium": 10, "High": 0, "-5 dB": -5,
}


@dataclass(frozen=True)
class Difficulty:
    size: int
    noise: str
    energy: float
    regeneration: float
    health: int


DIFFICULTIES = {
    "Easy": Difficulty(17, "Low", 120, 16, 9),
    "Normal": Difficulty(21, "Medium", 100, 12, 7),
    "Hard": Difficulty(31, "High", 80, 9, 5),
}


@dataclass(frozen=True)
class SonarMode:
    key: str
    cost: int
    reach: float
    arc: int
    step: int
    enhanced: bool


MODES = {
    "Normal": SonarMode("SPACE", 12, 5.0, 60, 4, False),
    "Enhanced": SonarMode("Q", 23, 5.0, 60, 3, True),
    "360°": SonarMode("E", 36, 2.9, 360, 10, False),
}
