//! Every dataset id stored at a few sites, read without genotypes.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroUsize;

use crate::variant_key::chrom_of;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_utils::RegionalInterval;

use super::MulticomboError;
use crate::resolver::Site;

/// The ids `repo` stores at each of `sites`, sorted.
///
/// Plans one-position intervals on every stored partition of each site's
/// chromosome, so files and row groups are pruned by their position range,
/// then reads only the id, chrom and pos columns of the row groups left.
/// No genotype is decoded. Row groups are whole, so rows outside `sites`
/// are dropped here.
pub(super) fn ids_at(
    repo: &ParquetGenotypeRepository,
    sites: &BTreeSet<Site>,
    block_size: NonZeroUsize,
) -> Result<HashMap<Site, Vec<String>>, MulticomboError> {
    let intervals: Vec<RegionalInterval> = repo
        .chrom_file_map
        .keys()
        .filter_map(|stored| chrom_of(stored).map(|canonical| (stored, canonical)))
        .flat_map(|(stored, canonical)| {
            sites
                .iter()
                .filter(move |(chrom, _)| *chrom == canonical)
                .map(move |&(_, position)| RegionalInterval {
                    chromosome: stored.clone(),
                    start_pos: position,
                    end_pos: position,
                })
        })
        .collect();
    let mut ids: HashMap<Site, Vec<String>> = HashMap::new();
    if intervals.is_empty() {
        return Ok(ids);
    }
    let plan = VariantSelectionPlan::new(None, intervals, None);
    let blocks =
        repo.plan_blocks(&BlockPlanRequest::new(block_size.get()).with_selection_plan(&plan))?;
    for block in &blocks {
        let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
            block,
            IdentityColumns::Locus,
        )?;
        for (id, identity) in identities {
            let Some(chrom) = chrom_of(&identity.chrom) else {
                continue;
            };
            let site = (chrom, identity.position);
            if sites.contains(&site) {
                ids.entry(site).or_default().push(id);
            }
        }
    }
    ids.values_mut()
        .for_each(|site_ids| site_ids.sort_unstable());
    Ok(ids)
}
