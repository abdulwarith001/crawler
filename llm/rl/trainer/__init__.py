"""
Trainer package for Verifiable Reasoning RL.
"""

from .trainer import VerifiableRLTrainer
from .diagnostics import GradientDiagnostics
from .manifest import VRRLManifestGenerator

__all__ = [
    "VerifiableRLTrainer",
    "GradientDiagnostics",
    "VRRLManifestGenerator",
]
