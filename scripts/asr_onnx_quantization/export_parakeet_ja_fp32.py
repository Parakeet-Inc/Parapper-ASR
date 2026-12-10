#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.export.export_parakeet_ja_fp32."""

import sys

from asr_onnx_tools.export import export_parakeet_ja_fp32 as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
