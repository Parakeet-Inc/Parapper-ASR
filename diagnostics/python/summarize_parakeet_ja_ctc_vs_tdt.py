#!/usr/bin/env python3
"""Compatibility entry point for parapper_diagnostics.corpora.summarize_parakeet_ja_ctc_vs_tdt."""

import sys

from parapper_diagnostics.corpora import summarize_parakeet_ja_ctc_vs_tdt as _implementation

if __name__ == "__main__":
    _implementation.run()
else:
    sys.modules[__name__] = _implementation
