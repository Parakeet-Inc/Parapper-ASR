#!/usr/bin/env python3
"""Compatibility entry point for parapper_diagnostics.corpora.summarize_jsut_auxiliary_metrics."""

import sys

from parapper_diagnostics.corpora import summarize_jsut_auxiliary_metrics as _implementation

if __name__ == "__main__":
    _implementation.run(_implementation.parse_args())
else:
    sys.modules[__name__] = _implementation
