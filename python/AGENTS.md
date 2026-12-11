## uv run usage
- prefer using `just` commands over raw `uv` commands if possible
- If running `uv run` directly use `--no-sync` if you don't need to recompile the pyo3 bindings to prevent long crate rebuilds

## Python rules
- do not re-export symbols in `__init__.py` files unless told to specifically
- do not add `__all__` definitions to modules
- never use `from <package> import *`; always explicitly list packages being imported

## Testing
- When running python tests **ALWAYS** use `just py-test`. You can provide pytest arguments / test selection strings as a parameter to the command, like `just py-test path/to/file/to/test.py`
- unit tests should execute fast; most tests should take <3s
- longer-running tests should still be included when necessary, but should be marked in pytest with the 'integration' label so they can be deselected when running fast tests during development 

## Additional development instructions
- Always run `just py-format` before creating a PR or before pushing changes to a PR

## Notes
- `just py-pyright` uses a dev-profile maturin build when the extension must be rebuilt; run `just py-dev` first if bindings are not installed.
