"""Wave Function Collapse from scratch — learn tile adjacency from a
sample map, then generate larger maps that satisfy those rules."""

from .rules import Rules, learn_rules, verify_grid
from .solver import GenerationFailure, GenerationResult, generate
from .tiles import sample_grid

__all__ = [
    "GenerationFailure",
    "GenerationResult",
    "Rules",
    "generate",
    "learn_rules",
    "sample_grid",
    "verify_grid",
]

__version__ = "1.0.0"
