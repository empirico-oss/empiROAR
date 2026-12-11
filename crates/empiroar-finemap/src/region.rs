//! Fine-mapping regions and their per-ancestry data.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::genetic_entity_repo::GenotypeRepository;
use empiroar_ld::{
    fetch_genotypes, signed_r_matrix_from_genotypes, subset_variant_stats, LdSampleSubset,
    VariantSubsetStats,
};
use empiroar_sumstats::{SumstatRow, SumstatSource, VariantFilter};
use rayon::prelude::*;

use crate::susiex::assemble::{
    candidate_variants, select, AncestryPanelInput, AssembleOptions, AssembledRegion,
};

type RegionResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// `chrom:start-end`, both ends inclusive. `chrom` must match the GWAS
/// output's `chrom=` partition value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    pub chrom: String,
    pub start: u32,
    pub end: u32,
}

impl Region {
    /// Stable id used as the `region_id` output column, e.g. `1:1000-2000`.
    pub fn id(&self) -> String {
        format!("{}:{}-{}", self.chrom, self.start, self.end)
    }
}

impl fmt::Display for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id())
    }
}

impl FromStr for Region {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let err = || format!("invalid region '{s}': expected CHROM:START-END");
        let (chrom, range) = s.rsplit_once(':').ok_or_else(err)?;
        let (start, end) = range.split_once('-').ok_or_else(err)?;
        let parse = |v: &str| v.replace(',', "").parse::<u32>().map_err(|_| err());
        let (start, end) = (parse(start)?, parse(end)?);
        if chrom.is_empty() || start > end {
            return Err(err());
        }
        Ok(Self {
            chrom: chrom.to_string(),
            start,
            end,
        })
    }
}

/// Regions from a region file, in file order.
///
/// Each line is either `CHROM:START-END` or tab/space-delimited
/// `CHROM START END`, 1-based and inclusive like `--region`. Columns after the
/// third (a label, say) are ignored. Blank lines and lines starting with `#`
/// are skipped, as is a header row (`chrom start end`) on the first data line.
pub fn parse_region_list(text: &str) -> Result<Vec<Region>, String> {
    let mut regions = Vec::new();
    let mut first = true;
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        let parsed = match fields.as_slice() {
            [one] => one.parse::<Region>(),
            [chrom, start, end, ..] => format!("{chrom}:{start}-{end}").parse::<Region>(),
            _ => Err(format!(
                "expected CHROM:START-END or CHROM<TAB>START<TAB>END, got '{line}'"
            )),
        };
        let header = first && fields.len() >= 3 && fields[1].parse::<u64>().is_err();
        first = false;
        match parsed {
            Ok(region) => regions.push(region),
            Err(_) if header => {}
            Err(e) => return Err(format!("line {}: {e}", i + 1)),
        }
    }
    Ok(regions)
}

/// One ancestry: its GWAS summary statistics and its LD samples.
pub struct Ancestry {
    pub sample_set_id: String,
    pub sumstats: Box<dyn SumstatSource>,
    pub ld_samples: LdSampleSubset,
}

/// Load, LD, and assemble one region.
///
/// The region's GWAS rows name the candidate variants. Their genotypes are
/// decoded once; each ancestry's allele counts then fix its LD panel and the
/// model variants, and LD is computed only among the model variants in each
/// panel. `max_variants` bounds the model, after the MAF filter.
pub fn load_region(
    region: &Region,
    ancestries: &[Ancestry],
    repo: &dyn GenotypeRepository,
    coding: DatasetGenotypeCoding,
    options: &AssembleOptions,
    max_variants: usize,
) -> RegionResult<AssembledRegion> {
    let filter = VariantFilter::all()
        .with_chromosomes([region.chrom.as_str()])
        .with_position_range(region.start..=region.end);
    let rows: Vec<Vec<SumstatRow>> = ancestries
        .iter()
        .map(|a| a.sumstats.load(&filter))
        .collect::<Result<_, _>>()?;
    let row_refs: Vec<&[SumstatRow]> = rows.iter().map(Vec::as_slice).collect();
    let candidates = candidate_variants(&row_refs)?;
    let ids: Vec<Arc<str>> = candidates
        .iter()
        .map(|v| Arc::clone(&v.variant_id))
        .collect();
    let subsets: Vec<&LdSampleSubset> = ancestries.iter().map(|a| &a.ld_samples).collect();
    let genotypes: HashMap<Arc<str>, ETXRoaringGenotype> = fetch_genotypes(repo, &ids, &subsets)?;
    let stats: Vec<Vec<Option<VariantSubsetStats>>> = ancestries
        .iter()
        .map(|a| {
            ids.par_iter()
                .map(|id| {
                    genotypes
                        .get(id)
                        .and_then(|g| subset_variant_stats(g, &a.ld_samples, coding))
                })
                .collect()
        })
        .collect();
    let inputs: Vec<AncestryPanelInput<'_>> = ancestries
        .iter()
        .zip(&rows)
        .zip(&stats)
        .map(|((a, rows), stats)| AncestryPanelInput {
            sample_set_id: &a.sample_set_id,
            rows,
            stats,
        })
        .collect();
    let selection = select(&candidates, &inputs, options)?;
    if selection.n_variants() > max_variants {
        return Err(format!(
            "region {region} has {} variants passing --maf {} (of {} candidates), above \
             --max-region-variants {max_variants}; each sample set's dense LD matrix needs p^2 x 4 bytes",
            selection.n_variants(),
            options.maf,
            candidates.len()
        )
        .into());
    }
    Ok(selection.assemble(|k, ids| {
        signed_r_matrix_from_genotypes(ids, &genotypes, &ancestries[k].ld_samples, coding)
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_parses_and_formats() {
        let r: Region = "chr1:1,000-2000".parse().unwrap();
        assert_eq!(r.chrom, "chr1");
        assert_eq!((r.start, r.end), (1000, 2000));
        assert_eq!(r.id(), "chr1:1000-2000");
        assert!("1:5-4".parse::<Region>().is_err());
        assert!("1-5".parse::<Region>().is_err());
    }

    #[test]
    fn region_list_reads_both_line_forms_in_order() {
        let text = "# loci\nchrom\tstart\tend\tname\nchr1\t62098774\t63098774\tANGPTL3\n\n\
                    chr2:1,000-2,000\nchr3 5 9\n";
        let regions = parse_region_list(text).unwrap();
        let ids: Vec<String> = regions.iter().map(Region::id).collect();
        assert_eq!(
            ids,
            ["chr1:62098774-63098774", "chr2:1000-2000", "chr3:5-9"]
        );
    }

    #[test]
    fn region_list_rejects_bad_lines_with_their_number() {
        let err = parse_region_list("chr1\t10\t20\nchr1\t30\n").unwrap_err();
        assert!(err.starts_with("line 2:"), "{err}");
        let err = parse_region_list("chr1\t10\t20\nchr1\tten\t20\n").unwrap_err();
        assert!(err.starts_with("line 2:"), "{err}");
        let err = parse_region_list("chr1\t20\t10\n").unwrap_err();
        assert!(err.starts_with("line 1:"), "{err}");
        assert!(parse_region_list("# nothing\n").unwrap().is_empty());
    }
}
