use pyo3::create_exception;
use pyo3::exceptions::PyRuntimeError;

create_exception!(_empiroar, EmpiroarError, PyRuntimeError);

// The settings-surface exception: a subclass of the library's
// error base so `except EmpiroarError` keeps catching everything, while tests
// and callers can single out settings-shaped failures (an invalid typed
// input, a bad selected document, a logging-init or process-configuration
// conflict) by name.
create_exception!(_empiroar, ProcessSettingsError, EmpiroarError);
