//! Small in-memory cohorts and the parse-plan-resolve-walk pipeline over them.

use std::collections::HashMap;

use empiroar_core::genotype_orientation::ParquetAltCoded;
use empiroar_core::ETXRoaringGenotype;

use crate::resolver::Site;
use crate::variant_key::VariantKey;
use crate::{
    CallTable, ComboPlan, ComboSpec, ConditionWalk, MissingPolicy, OrientationPolicy, Resolution,
    VariantResolver,
};

/// ALT-allele count per sample; `None` is a missing call.
pub(crate) type Geno = Option<u8>;

/// One ALT-coded row per `(dataset id, genotypes)`.
pub(crate) fn call_table(variants: &[(&str, &[Geno])]) -> CallTable {
    let n_samples = variants.first().map_or(0, |(_, g)| g.len() as u32);
    let mut table = CallTable::new(n_samples);
    for (id, genotypes) in variants {
        let mut row = ETXRoaringGenotype::new(id.to_string());
        for (sample, geno) in (0u32..).zip(genotypes.iter()) {
            match geno {
                Some(1) => row.hets.add(sample),
                Some(2) => row.encoded_homs.add(sample),
                None => row.missings.add(sample),
                _ => {}
            }
        }
        table.insert(id, ParquetAltCoded::from_harmonized_genotype(&row));
    }
    table
}

pub(crate) fn plan(jsonl: &str, policy: OrientationPolicy) -> ComboPlan {
    let spec = ComboSpec::from_jsonl(jsonl.as_bytes()).expect("valid combos");
    ComboPlan::new(spec, &VariantResolver::new(policy))
}

/// Resolve as the run does, with the table's own ids standing in for every
/// id the dataset stores at a swapped site.
pub(crate) fn resolve(
    plan: &ComboPlan,
    table: &CallTable,
    policy: OrientationPolicy,
) -> Resolution {
    let mut resolution = VariantResolver::new(policy).resolve(plan, table);
    resolution.withhold_multiallelic_swaps(&site_ids(table));
    resolution
}

fn site_ids(table: &CallTable) -> HashMap<Site, Vec<String>> {
    let mut ids: HashMap<Site, Vec<String>> = HashMap::new();
    for id in table.ids() {
        let key = VariantKey::parse(id).expect("table ids are chr:pos:ref:alt");
        ids.entry((key.chrom(), key.position()))
            .or_default()
            .push(id.to_owned());
    }
    ids
}

/// Per-sample values of every combo in `jsonl`, remapping swapped alleles.
pub(crate) fn evaluate(jsonl: &str, table: &CallTable, policy: MissingPolicy) -> Vec<Vec<Geno>> {
    let orientation = OrientationPolicy::RemapSwapped;
    let plan = plan(jsonl, orientation);
    let resolution = resolve(&plan, table, orientation);
    let walk = ConditionWalk::new(policy);
    plan.combos()
        .iter()
        .map(|combo| {
            let bound = resolution
                .bind(combo, table)
                .expect("every variant present");
            walk.evaluate(&bound).values()
        })
        .collect()
}
