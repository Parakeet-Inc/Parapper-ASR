#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.analysis.analyze_parakeet_q4_error."""

import sys

from asr_onnx_tools.analysis import analyze_parakeet_q4_error as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    sys.modules[__name__] = _implementation
