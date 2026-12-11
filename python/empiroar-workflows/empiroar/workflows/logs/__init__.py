"""Log observation, export, and notebook display for workflow runs.

``_logs.py`` carries the per-step log-reading capability injected into
every run view; ``_export.py`` the durable log export; ``_notebook.py``
the notebook display projection. The best-effort ``emit_*`` logging
helpers live here too, so no workflow module defines its own copy.

The module re-exports the symbols other workflow modules import; the
redundant ``as`` aliases mark each as an intentional re-export, the same
pattern the package root uses.
"""

from empiroar.workflows.logs._export import (
    _stage_file_copy as _stage_file_copy,
    export_run_logs as export_run_logs,
    publish_file as publish_file,
)
from empiroar.workflows.logs._logs import (
    ConsoleStep as ConsoleStep,
    RunLogAccess as RunLogAccess,
    _LogTarget as _LogTarget,
    console_log_lines as console_log_lines,
    emit_debug as emit_debug,
    emit_info as emit_info,
    emit_warning as emit_warning,
)
from empiroar.workflows.logs._notebook import display_logs as display_logs
