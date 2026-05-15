"""Synthetic UVSS defect generator package.

Supports multiple part types and multiple defect families:
  - corrosion: 배기관 (exhaust pipe, 5812), 소음기 (muffler, 5822)
  - oil_leak:  종감속기 (final drive, 4553)

Architecture inherited verbatim from synthetic_corrosion_generator@v7.
Pipe corrosion behaviour is frozen — any shared code paths preserve it
byte-identical.
"""

__version__ = "0.1.0"
