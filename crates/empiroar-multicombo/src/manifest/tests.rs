use arrow::array::{Array, AsArray};
use arrow::datatypes::{Float64Type, UInt32Type, UInt64Type};
use serde_json::json;

use super::*;
use crate::test_cohort::{call_table, plan, resolve};
use crate::{CallTable, ConditionWalk, MissingPolicy, OrientationPolicy};

fn manifest() -> ComboManifest {
    let kept = json!({"type": "multicombo", "name": "kept", "default_value": 0, "conditions": [
        {"output_value": 1, "variant_calls": [{"variant": "chr7:5:C:T", "call": 1}]},
        {"output_value": 2, "variant_calls": [{"variant": "chr7:5:C:T", "call": 1}, {"variant": "chr2:9:A:G", "call": 2}]}]});
    let skipped = json!({"type": "multicombo", "name": "gone", "default_value": null, "conditions": [
        {"output_value": 1, "variant_calls": [{"variant": "chr3:1:A:G", "call": [1, 2]}, {"variant": "chr2:9:A:G", "call": 1}]}]});
    let table = call_table(&[
        ("chr7:5:C:T", &[Some(1), Some(0), None, Some(1)]),
        ("chr2:9:G:A", &[Some(0), Some(0), Some(1), Some(2)]),
    ]);
    manifest_of(&format!("{kept}\n{skipped}"), &table)
}

fn manifest_of(jsonl: &str, table: &CallTable) -> ComboManifest {
    let orientation = OrientationPolicy::RemapSwapped;
    let plan = plan(jsonl, orientation);
    let resolution = resolve(&plan, table, orientation);
    let walk = ConditionWalk::new(MissingPolicy::NullIfAmbiguous);
    let mut manifest = ComboManifest::new(ManifestRun {
        run_id: "r7".to_owned(),
        missing_policy: "null-if-ambiguous",
        allele_swap_remap: true,
    });
    for combo in plan.combos() {
        let status = match resolution.bind(combo, table) {
            Ok(bound) => ComboStatus::Evaluated(walk.evaluate(&bound).counts()),
            Err(reason) => ComboStatus::Skipped(reason),
        };
        manifest.record(combo, &resolution, status, Some(combo.anchor().chrom));
    }
    manifest
}

#[test]
fn batch_conforms_to_the_declared_schema() {
    let batch = manifest().to_record_batch().unwrap();
    assert_eq!(batch.schema(), ComboManifest::schema());
    assert_eq!(batch.num_rows(), 2);
}

#[test]
fn every_row_names_the_run_and_its_settings() {
    let batch = manifest().to_record_batch().unwrap();
    let text = |name: &str| -> Vec<String> {
        let column = batch.column_by_name(name).unwrap().as_string::<i32>();
        column.iter().map(|v| v.unwrap().to_owned()).collect()
    };
    assert_eq!(text("run_id"), ["r7", "r7"]);
    assert_eq!(text("missing_policy"), ["null-if-ambiguous"; 2]);
    let remap = batch
        .column_by_name("allele_swap_remap")
        .unwrap()
        .as_boolean();
    assert!(remap.value(0) && remap.value(1));
}

#[test]
fn records_status_counts_and_placement() {
    let batch = manifest().to_record_batch().unwrap();
    let text = |name: &str| {
        batch
            .column_by_name(name)
            .unwrap()
            .as_string::<i32>()
            .clone()
    };
    let count = |name: &str| {
        batch
            .column_by_name(name)
            .unwrap()
            .as_primitive::<UInt64Type>()
            .clone()
    };

    assert_eq!(text("status").value(0), "ok");
    assert_eq!(text("status").value(1), "skipped");
    assert!(text("skip_reason").is_null(0));
    assert_eq!(text("skip_reason").value(1), "absent_variant");
    // kept: chr7 het -> 1, so samples 0 and 3 are 1, sample 2 is 1 or 0 -> null.
    assert_eq!(
        [
            count("n_value_0").value(0),
            count("n_value_1").value(0),
            count("n_value_2").value(0),
            count("n_null").value(0)
        ],
        [1, 2, 0, 1]
    );
    assert!(count("n_null").is_null(1));
    let freq = batch
        .column_by_name("cohort_carrier_freq")
        .unwrap()
        .as_primitive::<Float64Type>();
    assert!((freq.value(0) - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(text("anchor_chrom").value(0), "chr2");
    let position = batch
        .column_by_name("anchor_position")
        .unwrap()
        .as_primitive::<UInt32Type>();
    assert_eq!(position.value(0), 9);

    let chromosomes = batch
        .column_by_name("chromosomes")
        .unwrap()
        .as_list::<i32>();
    let kept_chroms = chromosomes.value(0);
    let kept_chroms = kept_chroms.as_string::<i32>();
    assert_eq!(
        kept_chroms.iter().flatten().collect::<Vec<_>>(),
        ["chr2", "chr7"]
    );

    let dropped = batch
        .column_by_name("dropped_conditions")
        .unwrap()
        .as_list::<i32>();
    assert_eq!(dropped.value(0).len(), 1);
    assert_eq!(dropped.value(1).len(), 0);
}

#[test]
fn records_each_referenced_variant_with_its_match() {
    let batch = manifest().to_record_batch().unwrap();
    let terms = batch.column_by_name("terms").unwrap().as_list::<i32>();
    let skipped = terms.value(1);
    let skipped = skipped.as_struct();
    let field = |name: &str| skipped.column_by_name(name).unwrap().clone();
    let variant = field("variant");
    let term_match = field("term_match");
    let dataset_id = field("dataset_id");
    assert_eq!(variant.as_string::<i32>().value(0), "chr2:9:A:G");
    assert_eq!(term_match.as_string::<i32>().value(0), "swapped");
    assert_eq!(dataset_id.as_string::<i32>().value(0), "chr2:9:G:A");
    assert_eq!(variant.as_string::<i32>().value(1), "chr3:1:A:G");
    assert_eq!(term_match.as_string::<i32>().value(1), "absent");
    assert!(dataset_id.is_null(1));
}

/// A variant named only by a dropped condition is still read, so its absence
/// skips the combo, and the manifest shows why.
#[test]
fn absent_variant_in_a_dropped_condition_skips_the_combo() {
    let combo = json!({"type": "multicombo", "name": "shadowed", "default_value": 0, "conditions": [
        {"output_value": 1, "variant_calls": [{"variant": "chr7:5:C:T", "call": 1}]},
        {"output_value": 2, "variant_calls": [{"variant": "chr7:5:C:T", "call": 1}, {"variant": "chr9:1:A:G", "call": 1}]}]});
    let table = call_table(&[("chr7:5:C:T", &[Some(1), Some(0)])]);
    let batch = manifest_of(&combo.to_string(), &table)
        .to_record_batch()
        .unwrap();

    let text = |name: &str| {
        batch
            .column_by_name(name)
            .unwrap()
            .as_string::<i32>()
            .clone()
    };
    assert_eq!(text("status").value(0), "skipped");
    assert_eq!(text("skip_reason").value(0), "absent_variant");

    let dropped = batch
        .column_by_name("dropped_conditions")
        .unwrap()
        .as_list::<i32>();
    let dropped = dropped.value(0);
    let dropped = dropped.as_struct();
    let index = |name: &str| {
        dropped
            .column_by_name(name)
            .unwrap()
            .as_primitive::<UInt32Type>()
            .value(0)
    };
    assert_eq!(
        (dropped.len(), index("condition"), index("shadowed_by")),
        (1, 2, 1)
    );

    let terms = batch.column_by_name("terms").unwrap().as_list::<i32>();
    let terms = terms.value(0);
    let terms = terms.as_struct();
    let field = |name: &str| {
        terms
            .column_by_name(name)
            .unwrap()
            .as_string::<i32>()
            .clone()
    };
    assert_eq!(field("variant").value(1), "chr9:1:A:G");
    assert_eq!(field("term_match").value(1), "absent");
}
