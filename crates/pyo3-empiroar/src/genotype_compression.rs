use empiroar::genotype_parquet_write::GenotypeColumnCompression as CoreGenotypeColumnCompression;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;

#[pyclass(
    name = "GenotypeColumnCompression",
    eq,
    eq_int,
    module = "empiroar.core._empiroar",
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyGenotypeColumnCompression {
    Zstd,
    Uncompressed,
    Snappy,
}

impl From<PyGenotypeColumnCompression> for CoreGenotypeColumnCompression {
    fn from(value: PyGenotypeColumnCompression) -> Self {
        match value {
            PyGenotypeColumnCompression::Zstd => Self::Zstd,
            PyGenotypeColumnCompression::Uncompressed => Self::Uncompressed,
            PyGenotypeColumnCompression::Snappy => Self::Snappy,
        }
    }
}

impl From<CoreGenotypeColumnCompression> for PyGenotypeColumnCompression {
    fn from(value: CoreGenotypeColumnCompression) -> Self {
        match value {
            CoreGenotypeColumnCompression::Zstd => Self::Zstd,
            CoreGenotypeColumnCompression::Uncompressed => Self::Uncompressed,
            CoreGenotypeColumnCompression::Snappy => Self::Snappy,
        }
    }
}

/// `(callable, args)` pair `pickle` calls to rebuild a value: here
/// `getattr(GenotypeColumnCompression, "ZSTD")`.
type ReduceByClassAttribute<'py> = (Bound<'py, PyAny>, (Bound<'py, PyType>, &'static str));

impl PyGenotypeColumnCompression {
    /// Name of the class attribute that exposes this variant. Pickling reconstructs
    /// through it because the enum deliberately has no constructor.
    fn class_attribute(&self) -> &'static str {
        match self {
            Self::Zstd => "ZSTD",
            Self::Uncompressed => "UNCOMPRESSED",
            Self::Snappy => "SNAPPY",
        }
    }

    /// Canonical lowercase CLI spelling of this variant (``"zstd"``,
    /// ``"uncompressed"``, or ``"snappy"``).
    ///
    /// This is the spelling the generated config ``to_dict()`` projection emits
    /// so config dicts stay JSON-compatible; it is constructor-round-trippable
    /// because ``parse_genotype_compression`` accepts exactly these strings.
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::Zstd => "zstd",
            Self::Uncompressed => "uncompressed",
            Self::Snappy => "snappy",
        }
    }
}

pub fn parse_genotype_compression(
    value: &Bound<'_, PyAny>,
) -> PyResult<PyGenotypeColumnCompression> {
    if let Ok(compression) = value.extract::<PyGenotypeColumnCompression>() {
        return Ok(compression);
    }
    if let Ok(s) = value.extract::<&str>() {
        return s
            .parse::<CoreGenotypeColumnCompression>()
            .map(Into::into)
            .map_err(|e| PyValueError::new_err(e));
    }
    Err(PyValueError::new_err(
        "genotype_compression must be GenotypeColumnCompression or str (zstd, uncompressed, snappy)",
    ))
}

#[pymethods]
impl PyGenotypeColumnCompression {
    #[classattr]
    const ZSTD: Self = Self::Zstd;
    #[classattr]
    const UNCOMPRESSED: Self = Self::Uncompressed;
    #[classattr]
    const SNAPPY: Self = Self::Snappy;

    fn __repr__(&self) -> &'static str {
        match self {
            Self::Zstd => "GenotypeColumnCompression.ZSTD",
            Self::Uncompressed => "GenotypeColumnCompression.UNCOMPRESSED",
            Self::Snappy => "GenotypeColumnCompression.SNAPPY",
        }
    }

    fn __str__(&self) -> &'static str {
        self.as_str()
    }

    #[classmethod]
    fn from_str(_cls: &Bound<'_, PyType>, value: &str) -> PyResult<Self> {
        value
            .parse::<CoreGenotypeColumnCompression>()
            .map(Into::into)
            .map_err(|e| PyValueError::new_err(e))
    }

    /// Pickle support. Config classes expose compression values, so they cannot be
    /// pickled unless this enum can be. It has no `tp_new`, which rules out the
    /// `__getnewargs_ex__` route the config classes use, so rebuild it by fetching the
    /// class attribute instead.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<ReduceByClassAttribute<'py>> {
        let getattr = py.import("builtins")?.getattr("getattr")?;
        Ok((getattr, (py.get_type::<Self>(), self.class_attribute())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_core_round_trip() {
        for core in [
            CoreGenotypeColumnCompression::Zstd,
            CoreGenotypeColumnCompression::Uncompressed,
            CoreGenotypeColumnCompression::Snappy,
        ] {
            let py: PyGenotypeColumnCompression = core.into();
            let back: CoreGenotypeColumnCompression = py.into();
            assert_eq!(back, core);
        }
    }

    #[test]
    fn as_str_spells_each_variant_canonically() {
        assert_eq!(PyGenotypeColumnCompression::Zstd.as_str(), "zstd");
        assert_eq!(
            PyGenotypeColumnCompression::Uncompressed.as_str(),
            "uncompressed"
        );
        assert_eq!(PyGenotypeColumnCompression::Snappy.as_str(), "snappy");
    }
}
