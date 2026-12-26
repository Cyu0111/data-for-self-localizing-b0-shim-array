"""Shim calculation and visualization."""

from .plot_style import apply_arial_style


# Apply once at package import so every GUI/export plotting module inherits it.
apply_arial_style()
