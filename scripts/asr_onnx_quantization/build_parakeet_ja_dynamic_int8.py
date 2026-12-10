#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.quantize.build_parakeet_ja_dynamic_int8."""

import sys

from asr_onnx_tools.quantize import build_parakeet_ja_dynamic_int8 as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
