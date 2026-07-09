"""Demographic label constants for gender classification with race as protected attribute."""

from __future__ import annotations

DEMO_COLUMNS = ("race", "gender")
UNKNOWN_RACE = -1

RACE_LABELS = {0: "White", 1: "Black", 2: "Asian", 3: "Other"}
GENDER_LABELS = {0: "female", 1: "male"}

FAIRFACE_RACE_MAP = {
    "White": 0,
    "Black": 1,
    "East Asian": 2,
    "Southeast Asian": 2,
    "Indian": 2,
    "Latino_Hispanic": 3,
    "Middle Eastern": 3,
}

FAIRFACE_GENDER_MAP = {"Female": 0, "Male": 1}


def format_group_key(attribute: str, value: int | str) -> str:
    if attribute == "race" and isinstance(value, int):
        if value == UNKNOWN_RACE:
            return "race=unknown"
        return f"race={RACE_LABELS.get(value, value)}"
    if attribute == "gender" and isinstance(value, int):
        return f"gender={GENDER_LABELS.get(value, value)}"
    return f"{attribute}={value}"
