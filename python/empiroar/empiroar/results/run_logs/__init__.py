"""Run-log observation values: location, availability, status, and the reader.

The shared reader (:class:`~empiroar.results.run_logs._reader.RunLogReader`,
re-exported as ``empiroar.results.RunLogReader``) and the frozen value types
(``_model``) that describe what it streams. Workflows depends on the public
``empiroar.results`` surface; nothing here names its own exports, so the
sanctioned root stays the single source of public names.
"""
