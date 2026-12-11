"""Marker package for the ``empiroar.workflows.tools`` tool facade layer.

This initializer deliberately exports nothing. The session-scoped,
per-tool facade surface lives in
:mod:`empiroar.workflows.tools.registry`: the closed
:class:`~empiroar.workflows.tools.registry.ToolRegistry` (one
non-callable :class:`~empiroar.workflows.tools.registry.ToolHandle`
plain attribute per generated tool, constructed by
:class:`~empiroar.workflows.session.SessionContext` as its ``tools``
attribute). The tool-agnostic execution coordination the handles
dispatch to stays in :mod:`empiroar.workflows.executors`, and the only
other tool-specific module here is :mod:`empiroar.workflows.tools.gwas.gwas`,
hosting the GWAS batching facade
(:meth:`~empiroar.workflows.tools.gwas.gwas.GwasBatching.split`), which the
GWAS handle's batchable specs delegate to through
:meth:`~empiroar.workflows.specs.BatchableToolRunSpec.batched` and
whose ``Steps`` output feeds a GWAS handle's ``run``/``submit`` like any
other steps input. Every other generated tool config needs no facade: the
config's own ``tool()`` descriptor carries identity, output location,
CLI tokens, and the typed results reader straight into execution. A root
convenience surface here would only create a re-export hazard the
import-architecture guard must police, so support imports use the
concrete module paths above.
"""
