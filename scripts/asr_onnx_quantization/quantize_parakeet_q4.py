#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.quantize.quantize_parakeet_q4."""

import sys

from asr_onnx_tools.quantize import quantize_parakeet_q4 as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    sys.modules[__name__] = _implementation
