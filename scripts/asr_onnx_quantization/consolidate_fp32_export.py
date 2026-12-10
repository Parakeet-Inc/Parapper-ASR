#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.export.consolidate_fp32_export."""

import sys

from asr_onnx_tools.export import consolidate_fp32_export as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
