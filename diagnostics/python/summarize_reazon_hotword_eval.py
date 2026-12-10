#!/usr/bin/env python3
"""Compatibility entry point for parapper_diagnostics.hotwords.summarize_reazon_hotword_eval."""

import sys

from parapper_diagnostics.hotwords import summarize_reazon_hotword_eval as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
