#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.export.extract_encoder_from_ctc."""

import sys

from asr_onnx_tools.export import extract_encoder_from_ctc as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
