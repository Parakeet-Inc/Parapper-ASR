#!/usr/bin/env python3
"""Compatibility entry point for asr_onnx_tools.analysis.compare_asr_transcripts."""

import sys

from asr_onnx_tools.analysis import compare_asr_transcripts as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    sys.modules[__name__] = _implementation
