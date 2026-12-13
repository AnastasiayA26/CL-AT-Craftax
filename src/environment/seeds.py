"""Fixed seed plan (decided before any training).

zero-shot / final gameplay test maps : 30000-30029 (6 per goal), never used for training or model selection
dataset train                        : 20000-20799 (160 per goal)
dataset validation                   : 20800-20899 (20 per goal)  -> checkpoint selection (loss only)
dataset test                         : 20900-20999 (20 per goal)  -> held-out loss + extra gameplay maps
Goal of a seed = GOAL_IDS[seed % 5].
"""
from src.environment.prompts import GOAL_IDS

ZERO_SHOT = list(range(30000, 30030))
TRAIN = list(range(20000, 20800))
VAL = list(range(20800, 20900))
TEST = list(range(20900, 21000))
DATASET = TRAIN + VAL + TEST


def goal_of(seed):
    return GOAL_IDS[seed % 5]


def split_of(seed):
    if seed in range(20000, 20800):
        return "train"
    if seed in range(20800, 20900):
        return "validation"
    if seed in range(20900, 21000):
        return "test"
    if seed in range(30000, 30030):
        return "gameplay_test"
    return "other"
