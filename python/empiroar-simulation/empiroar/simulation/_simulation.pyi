"""Type stubs for the native simulation extension.

Hand-written rather than generated: the module is four functions with one
signature between them, so a generator would be more machinery than the surface
it describes. The three exception types are declared here because
:mod:`empiroar.simulation.runner` catches them by name, and a stub that omitted
them would make every one of those ``except`` clauses an error.

Each function takes the operation's configuration as a JSON object and returns
its result as one. See :mod:`empiroar.simulation.runner` for why the boundary
carries documents rather than arguments.
"""

class ConfigError(RuntimeError):
    """The configuration document did not deserialise into the operation's config."""

class RunError(RuntimeError):
    """The operation itself failed."""

class ResultEncodingError(RuntimeError):
    """The operation finished but its result could not be serialised."""

def reference_from_tree(config_json: str) -> str: ...
def trees_to_roar(config_json: str) -> str: ...
def add_missingness(config_json: str) -> str: ...
def simulate_cohort_to_roar(config_json: str) -> str: ...
