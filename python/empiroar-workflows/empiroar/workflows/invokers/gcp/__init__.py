"""The GCP Batch execution backend: invoker, placement walk, and selection.

``batch.py`` is the only workflow-owned module allowed to import
``gc_batch`` or the GCP SDK. Importing this package's placement,
instance-selection, or constants modules never loads that chain; the
SDK loads only when :mod:`empiroar.workflows.invokers.gcp.batch` is
imported.
"""
