//! Resolved variant-QC policy from CLI flags (global defaults + per-sample-set overrides).

use std::collections::HashMap;

use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

/// Resolved variant-QC policy: global defaults + per-sample-set overrides
/// parsed from CLI flags. Layered with JSONL `variant_qc` at the merge point.
#[derive(Debug, Clone, Default)]
pub struct VariantQcCliPolicy {
    pub global_defaults: SampleSetVariantQcConfig,
    pub sample_set_overrides: HashMap<String, SampleSetVariantQcConfig>,
}

impl VariantQcCliPolicy {
    /// True when no global default and no per-sample-set override is set.
    pub fn is_empty(&self) -> bool {
        self.global_defaults.is_empty() && self.sample_set_overrides.is_empty()
    }

    /// Resolve the effective variant-QC policy for a single sample set by
    /// applying precedence: per-sample-set CLI override > JSONL `variant_qc` >
    /// global CLI defaults > unset.
    pub fn resolve(
        &self,
        sample_set_id: &str,
        jsonl: Option<&SampleSetVariantQcConfig>,
    ) -> SampleSetVariantQcConfig {
        let cli_override = self.sample_set_overrides.get(sample_set_id);

        let mut effective = SampleSetVariantQcConfig::default();
        if let Some(cli) = cli_override {
            effective = cli.clone();
        }
        if let Some(jsonl) = jsonl {
            effective = effective.with_defaults(jsonl);
        }
        effective.with_defaults(&self.global_defaults)
    }
}
