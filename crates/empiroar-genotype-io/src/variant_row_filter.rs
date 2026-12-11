//! Genotype-I/O-owned variant row filter abstraction.
//!
//! Convert and variant-ops layers inject concrete filters that implement these
//! traits so genotype sources do not depend on `convert_filters`.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Statistics tracking for variant row filtering.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct VariantFilterStats {
    pub total_input: usize,
    pub passed: usize,
    pub rejected_by_invalid_id: usize,
    pub rejected_by_variant_list: usize,
    pub rejected_by_mac: usize,
    pub rejected_by_maf: usize,
    pub rejected_by_missingness: usize,
    pub rejected_by_hwe: usize,
    /// Decoded rows outside every `--region` interval. Rows in row groups the
    /// planner pruned by position are never decoded and are not counted.
    #[serde(default)]
    pub rejected_by_region: usize,
}

impl VariantFilterStats {
    pub fn merge(&mut self, other: &VariantFilterStats) {
        self.total_input += other.total_input;
        self.passed += other.passed;
        self.rejected_by_invalid_id += other.rejected_by_invalid_id;
        self.rejected_by_variant_list += other.rejected_by_variant_list;
        self.rejected_by_mac += other.rejected_by_mac;
        self.rejected_by_maf += other.rejected_by_maf;
        self.rejected_by_missingness += other.rejected_by_missingness;
        self.rejected_by_hwe += other.rejected_by_hwe;
        self.rejected_by_region += other.rejected_by_region;
    }

    pub fn total_filtered(&self) -> usize {
        self.rejected_by_invalid_id
            + self.rejected_by_variant_list
            + self.rejected_by_mac
            + self.rejected_by_maf
            + self.rejected_by_missingness
            + self.rejected_by_hwe
            + self.rejected_by_region
    }

    pub fn get_breakdown(&self) -> HashMap<String, usize> {
        let mut breakdown = HashMap::new();
        breakdown.insert("invalid_id".to_string(), self.rejected_by_invalid_id);
        breakdown.insert("variant_list".to_string(), self.rejected_by_variant_list);
        breakdown.insert("region".to_string(), self.rejected_by_region);
        breakdown.insert("mac".to_string(), self.rejected_by_mac);
        breakdown.insert("maf".to_string(), self.rejected_by_maf);
        breakdown.insert("missingness".to_string(), self.rejected_by_missingness);
        breakdown.insert("hwe".to_string(), self.rejected_by_hwe);
        breakdown
    }

    pub fn to_filter_tally(&self) -> empiroar_runtime::filter_tally::FilterTally {
        empiroar_runtime::filter_tally::FilterTally::new("variants", self.total_input)
            .excluded("invalid variant id", self.rejected_by_invalid_id)
            .excluded("--variant-list", self.rejected_by_variant_list)
            .excluded("--region", self.rejected_by_region)
            .excluded("MAC thresholds", self.rejected_by_mac)
            .excluded("MAF thresholds", self.rejected_by_maf)
            .excluded("--max-missing", self.rejected_by_missingness)
            .excluded("--min-hwe", self.rejected_by_hwe)
            .with_remaining(self.passed)
    }
}

/// Filter criteria for serialization to JSON metadata.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct VariantFilterCriteria {
    pub min_mac: Option<u32>,
    pub max_mac: Option<u32>,
    pub min_maf: Option<f64>,
    pub max_maf: Option<f64>,
    #[serde(rename = "max_missing", alias = "max_missingness")]
    pub max_missingness: Option<f64>,
    #[serde(rename = "min_hwe", alias = "min_hwe_pvalue")]
    pub min_hwe_pvalue: Option<f64>,
    pub variant_list_file: Option<String>,
    pub variant_list_count: Option<usize>,
    /// `--region` intervals as `chr:start-end`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regions: Option<Vec<String>>,
}

/// Sink for accumulating per-variant filter statistics across threads.
pub trait VariantFilterStatsSink: Send + Sync {
    fn record(&self, stats: &VariantFilterStats);
    fn snapshot(&self) -> VariantFilterStats;
}

/// Row-level variant filter applied during genotype decode/write paths.
pub trait VariantRowFilter: Send + Sync {
    #[inline]
    fn variant_id_in_list(&self, variant_id: &str) -> bool {
        let _ = variant_id;
        true
    }

    fn passes_filter(&self, genotype: &ETXRoaringGenotype) -> (bool, VariantFilterStats);

    fn filter_criteria(&self) -> VariantFilterCriteria;

    fn sample_set_id(&self) -> &str;
}

/// Thread-safe accumulator for filter statistics.
#[derive(Clone)]
pub struct VariantFilterStatsAccumulator {
    stats: Arc<Mutex<VariantFilterStats>>,
}

impl VariantFilterStatsAccumulator {
    pub fn new() -> Self {
        Self {
            stats: Arc::new(Mutex::new(VariantFilterStats::default())),
        }
    }
}

impl Default for VariantFilterStatsAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl VariantFilterStatsSink for VariantFilterStatsAccumulator {
    fn record(&self, stats: &VariantFilterStats) {
        let mut locked = self.stats.lock().unwrap();
        locked.merge(stats);
    }

    fn snapshot(&self) -> VariantFilterStats {
        self.stats.lock().unwrap().clone()
    }
}

impl VariantFilterStatsAccumulator {
    pub fn add(&self, stats: &VariantFilterStats) {
        self.record(stats);
    }

    pub fn get(&self) -> VariantFilterStats {
        self.snapshot()
    }
}

/// Pair of filter + stats sink used by PLINK sources and convert write paths.
pub type VariantFilterBundle = (Arc<dyn VariantRowFilter>, Arc<dyn VariantFilterStatsSink>);

#[cfg(test)]
mod tests {
    use super::VariantFilterCriteria;

    #[test]
    fn dataset_filters_write_the_new_keys_and_read_the_old_ones() {
        let criteria = VariantFilterCriteria {
            min_mac: Some(1),
            max_mac: None,
            min_maf: None,
            max_maf: None,
            max_missingness: Some(0.05),
            min_hwe_pvalue: Some(1e-6),
            variant_list_file: None,
            variant_list_count: None,
            regions: None,
        };
        let written = serde_json::to_value(&criteria).unwrap();
        assert_eq!(written["max_missing"], 0.05);
        assert_eq!(written["min_hwe"], 1e-6);
        assert!(written.get("max_missingness").is_none());
        assert!(written.get("min_hwe_pvalue").is_none());

        let parsed: VariantFilterCriteria = serde_json::from_value(serde_json::json!({
            "max_missingness": 0.1,
            "min_hwe_pvalue": 1e-4
        }))
        .unwrap();
        assert_eq!(parsed.max_missingness, Some(0.1));
        assert_eq!(parsed.min_hwe_pvalue, Some(1e-4));
    }
}
