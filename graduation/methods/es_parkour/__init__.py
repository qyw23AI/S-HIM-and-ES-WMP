"""ES-Parkour (ICME 2025) spiking visual parkour baseline package."""

from .presets import get_parkour_preset, list_parkour_presets

__all__ = [
    "ESStudent",
    "SpikeBlock",
    "Teacher",
    "es_spike_inputs",
    "get_parkour_preset",
    "list_parkour_presets",
]


def __getattr__(name):
    if name in ("ESStudent", "SpikeBlock", "es_spike_inputs"):
        from . import student

        return getattr(student, name)
    if name == "Teacher":
        from .teacher import Teacher

        return Teacher
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
