#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""UI package namespace for NepTrainKit.

This package groups all user-interface related modules (pages, views, widgets).
It currently provides compatibility re-exports so existing modules can
incrementally switch to `NepTrainKit.ui.*` imports.
"""

from NepTrainKit import _is_runtime_health_check, _try_import_src_rc

if not _is_runtime_health_check:
    _try_import_src_rc()

