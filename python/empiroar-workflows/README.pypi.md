# empiroar-workflows

Run [empiroar](https://pypi.org/project/empiroar/) tool commands locally or as parallel
Google Cloud Batch jobs, through one session-scoped Python API.

```bash
pip install empiroar-workflows
```

`get_session_context()` returns a context whose `tools` registry holds one handle per
tool (`ctx.tools.gwas`, `ctx.tools.convert`, ...). Each handle builds run specs from the
tool's config and executes them: `run` blocks until every step finishes, `submit`
coordinates in the background.

- Documentation: https://docs.empiroar.io
- Source and issues: https://github.com/empirico-oss/empiroar
