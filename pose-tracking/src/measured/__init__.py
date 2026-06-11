"""Real measurement pipeline for the pose-tracking pillar.

Distinct from `algorithm/pose-tracking/src/*.py` which are the simulated
scaffolds emitted by the the research loop.  Everything in this package
(`measured/`) must produce numbers from real data, real weights, and a real
GPU — never from anchored published bands.
"""

MEASURED_PIPELINE_VERSION = "0.1.0"
