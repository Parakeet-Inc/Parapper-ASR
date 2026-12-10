#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.quantize.quantize_hqq_w4a8."""

import sys

from asr_onnx_tools.quantize import quantize_hqq_w4a8 as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    sys.modules[__name__] = _implementation
