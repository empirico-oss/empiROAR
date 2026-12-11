use croaring::Bitmap;
use empiroar_core::chromosome;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use log::warn;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::io::SeekFrom;
use std::io::{self, BufRead, BufReader, Seek};
use std::path::Path;

pub type VariantIdList<'a> = [String]; //we're batching by variant, so we should just have a slice/view of slice of variant ids
pub type IndividualIdList = [String];
pub type GenotypeBytes = [u8];
//allow process batch to be a function or closure
pub type ProcessPlinkBatchFn = dyn for<'a, 'b, 'c> FnMut(&'a [u8], &'b [String], &'c [String]);

pub const PLINK_MAGIC: [u8; 3] = [0x6C, 0x1B, 0x01];

/// Reads individual IDs (IIDs) from the `.fam` file.
///
/// A PLINK FAM line is `FID IID father mother sex phenotype`. Column 2 is the
/// id. One entry is kept per row: `.bed` width is `len.div_ceil(4)`, so a
/// repeated IID must not be collapsed. A line with fewer than two fields, a
/// column 2 that already appeared, or a line whose first token is a comment
/// marker (`#...` or `//...`) is `InvalidData` naming the path and the
/// 1-indexed line. A comment line is not skipped and its token is not an IID.
/// An inline hash inside an IID (`IND1#note`) is a legal IID. `S4  # note`
/// has first token `S4`, so column 2 `#` is a normal IID.
///
/// This is PLINK ingest, not the filter reader
/// [`empiroar_identity::sample_set_config::read_sample_ids_from_file`].
/// That reader skips `#` and `//` lines and keeps a repeated id once.
/// Collapsing here would assign a later person's genotype byte to an earlier
/// index.
pub fn read_fam_file(fam_path: &Path) -> io::Result<Vec<String>> {
    let file = BufReader::new(File::open(fam_path)?);
    let mut iids = Vec::new();
    let mut seen = HashSet::new();

    for (idx, line) in file.lines().enumerate() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let Some(fid) = fields.next() else {
            continue;
        };
        if fid.starts_with('#') || fid.starts_with("//") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "FAM file '{}' line {} starts with a comment marker; a comment line is not a sample row",
                    fam_path.display(),
                    idx + 1
                ),
            ));
        }
        let Some(iid) = fields.next() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "FAM file '{}' line {} has no individual id (column 2)",
                    fam_path.display(),
                    idx + 1
                ),
            ));
        };
        if !seen.insert(iid.to_string()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "FAM file '{}' line {} repeats individual id '{iid}'",
                    fam_path.display(),
                    idx + 1
                ),
            ));
        }
        iids.push(iid.to_string());
    }

    Ok(iids)
}

/// Parsed BIM record.
///
/// `chrom` is canonicalized via [`chromosome::canonical`] at parse time so the
/// rest of the pipeline never has to re-normalize or re-parse chromosome names.
#[derive(Debug, Clone)]
pub struct BimRecord {
    pub chrom: String,
    pub variant_id: String,
    pub genetic_distance: f64,
    pub position: u32,
    pub allele1: String,
    pub allele2: String,
}

impl BimRecord {
    /// Return a variant ID whose chromosome prefix agrees with `self.chrom`
    /// (canonical form).
    ///
    /// Common case: the BIM SNP ID already begins with the canonical
    /// chromosome (e.g. `chr22:16650523:T:C` with `chrom=chr22`) — returned
    /// verbatim so downstream consumers see the user's original SNP ID.
    ///
    /// Mismatch case: when the SNP ID's chromosome prefix canonicalizes to
    /// something else (e.g. column 1 `23` -> `chrX`, column 2
    /// `23:100:A:G` -> prefix `chr23`), we rewrite only the chromosome
    /// field and preserve the rest of the ID so positions and alleles stay
    /// intact.
    ///
    /// Fallback: if the SNP ID has no colon (e.g. rsIDs, `.`, or empty),
    /// we synthesize `chrom:pos:allele1:allele2` from the remaining BIM
    /// columns so the ID is never empty.
    ///
    /// The colonless synthesis is derived from the A1/A2 columns, whose order
    /// is minor/major by PLINK convention and therefore cannot orient REF/ALT.
    /// A synthesized ID must never feed `--ref-from-id` orientation: it would
    /// parse back to the same A1/A2 pair and silently orient by column order.
    /// [`Self::has_orienting_cpra_id`] gates that path.
    pub fn canonical_variant_id(&self) -> String {
        if let Some(rest_start) = self.variant_id.find(':') {
            let existing_prefix = &self.variant_id[..rest_start];
            if existing_prefix == self.chrom.as_str() {
                self.variant_id.clone()
            } else {
                format!("{}{}", self.chrom, &self.variant_id[rest_start..])
            }
        } else {
            format!(
                "{}:{}:{}:{}",
                self.chrom, self.position, self.allele1, self.allele2
            )
        }
    }

    /// Whether the raw SNP ID (BIM column 2) is a genuine `chrom:pos:ref:alt`
    /// identifier usable for `--ref-from-id` orientation.
    ///
    /// True only when the raw ID parses as the 4-field CPRA shape AND its
    /// embedded position agrees with the BIM position column. This inspects the
    /// raw column-2 value before any synthesis, so an rsID / `.` / empty ID (for
    /// which [`Self::canonical_variant_id`] would fabricate a pair from A1/A2)
    /// returns `false`. The position check mirrors `locus_matches` in the PLINK
    /// aligner and rejects a stale CPRA ID carried onto the wrong row.
    pub fn has_orienting_cpra_id(&self) -> bool {
        empiroar_core::variant_id::parse(&self.variant_id)
            .is_some_and(|parsed| parsed.position == self.position)
    }
}

/// Parse a PLINK `.bim` file into structured records with canonical chromosome
/// names.
///
/// Emits an `Err` for any row whose first column is not a recognised
/// chromosome (PLINK `0`/typos/etc.), so malformed input surfaces early rather
/// than silently producing empty parquet partitions downstream.
///
/// Emits a single `warn!` per file when any row's BIM column 1 chromosome
/// disagrees with the chromosome prefix embedded inside the SNP ID
/// (column 2). The column-1 value is always authoritative; the warning exists
/// to flag inputs that would otherwise silently drop variants.
pub fn parse_bim_file(bim_path: &Path) -> io::Result<Vec<BimRecord>> {
    let file = BufReader::new(File::open(bim_path)?);
    let mut records = Vec::new();
    let mut warned_mismatch = false;

    for (line_idx, line) in file.lines().enumerate() {
        let line = line?;
        let fields: Vec<&str> = line.split_whitespace().collect();

        // BIM format: chrom, variant_id, genetic_distance(cM), position(bp), allele1, allele2
        if fields.len() < 6 {
            continue;
        }

        let chrom = chromosome::canonical(fields[0])
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Unrecognised chromosome '{}' in BIM file {} (line {})",
                        fields[0],
                        bim_path.display(),
                        line_idx + 1
                    ),
                )
            })?
            .into_owned();
        let variant_id = fields[1].to_string();
        let genetic_distance = fields[2].parse::<f64>().unwrap_or(0.0);
        let position = fields[3].parse::<u32>().unwrap_or(0);
        let allele1 = fields[4].to_string();
        let allele2 = fields[5].to_string();

        if !warned_mismatch {
            if let Some(id_chrom) = chromosome::from_variant_id(&variant_id) {
                if id_chrom.as_ref() != chrom.as_str() {
                    warn!(
                        "BIM {}: chromosome column '{}' disagrees with SNP ID prefix '{}' \
                         (canonical '{}' vs '{}'). Using column 1 as authoritative. \
                         Consider re-exporting the BIM with consistent naming.",
                        bim_path.display(),
                        fields[0],
                        id_chrom.as_ref(),
                        chrom,
                        id_chrom.as_ref()
                    );
                    warned_mismatch = true;
                }
            }
        }

        records.push(BimRecord {
            chrom,
            variant_id,
            genetic_distance,
            position,
            allele1,
            allele2,
        });
    }

    Ok(records)
}

/// A `.bim` parsed once, with the canonical id of every record.
///
/// For callers that inspect the records before reading genotypes (orientation
/// preflight, chromosome stats, a variant-list check) and then hand them to
/// [`crate::parquet_utils::PlinkGenotypeSource::from_parsed`], so the file is
/// parsed and its ids built once per run.
#[derive(Debug, Clone)]
pub struct ParsedBim {
    records: Vec<BimRecord>,
    canonical_ids: Vec<String>,
}

impl ParsedBim {
    pub fn read(bim_path: &Path) -> io::Result<Self> {
        let records = parse_bim_file(bim_path)?;
        let canonical_ids = records
            .iter()
            .map(BimRecord::canonical_variant_id)
            .collect();
        Ok(Self {
            records,
            canonical_ids,
        })
    }

    pub fn records(&self) -> &[BimRecord] {
        &self.records
    }

    /// [`BimRecord::canonical_variant_id`] of each record, in file order.
    pub fn canonical_ids(&self) -> &[String] {
        &self.canonical_ids
    }

    pub(crate) fn into_parts(self) -> (Vec<BimRecord>, Vec<String>) {
        (self.records, self.canonical_ids)
    }
}

/// Compute per-chromosome statistics from BIM records
pub fn compute_chrom_stats(records: &[BimRecord]) -> HashMap<String, ChromStats> {
    let mut stats: HashMap<String, ChromStats> = HashMap::new();

    for record in records {
        let entry = stats
            .entry(record.chrom.clone())
            .or_insert_with(|| ChromStats {
                chrom: record.chrom.clone(),
                min_pos: u32::MAX,
                max_pos: 0,
                variant_count: 0,
            });

        entry.min_pos = entry.min_pos.min(record.position);
        entry.max_pos = entry.max_pos.max(record.position);
        entry.variant_count += 1;
    }

    stats
}

/// Per-chromosome statistics
#[derive(Debug, Clone)]
pub struct ChromStats {
    pub chrom: String,
    pub min_pos: u32,
    pub max_pos: u32,
    pub variant_count: usize,
}

/// Stream all variants in a `.bed` file through a callback in fixed-size
/// batches.
///
/// The caller supplies canonical variant IDs and individual IDs so this
/// helper is decoupled from BIM/FAM parsing and from the chromosome
/// canonicalization policy.
pub fn process_plink_variant_batches(
    bed_path: &Path,
    individual_ids: &[String],
    variant_ids: &[String],
    num_variants_per_batch: usize,
    process_plink_batch_fn: &mut ProcessPlinkBatchFn,
) -> io::Result<()> {
    let mut file = File::open(bed_path)?;

    let mut header = [0u8; 3];
    file.read_exact(&mut header)?;
    if header != PLINK_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid PLINK file header",
        ));
    }

    let total_variants = variant_ids.len();
    let num_individuals = individual_ids.len();
    let bytes_per_variant = num_individuals.div_ceil(4);

    let mut variant_count = 0;
    while variant_count < total_variants {
        let variants_to_read = num_variants_per_batch.min(total_variants - variant_count);
        let batch_size = variants_to_read * bytes_per_variant;
        let batch_variant_ids: &[String] =
            &variant_ids[variant_count..variant_count + variants_to_read];
        let mut batch = vec![0u8; batch_size];
        file.read_exact(&mut batch)?;
        process_plink_batch_fn(&batch, individual_ids, batch_variant_ids);

        variant_count += variants_to_read;
    }

    Ok(())
}

pub fn convert_plink_data_into_etx_roaring_genotypes(
    genotype_bytes: &GenotypeBytes,
    individual_ids: &IndividualIdList,
    variant_ids: &[String], // Using a slice of Strings for compatibility
) -> Vec<ETXRoaringGenotype> {
    let num_variants = variant_ids.len();
    let num_individuals = individual_ids.len();
    let bytes_per_variant = num_individuals.div_ceil(4); // CRITICAL: Each variant stores genotypes for (num_individuals + 3) / 4 bytes
    let mut result = Vec::with_capacity(num_variants);

    // PLINK1 packs 2 bits per sample, low bits first. Spec codes are
    // 00 = hom A1, 10 = het, 11 = hom A2, 01 = missing. No-reference
    // orientation treats A1 as ALT and A2 as REF, so this decoder stores
    // 00 in encoded_homs, 10 in hets, 01 in missings, and leaves 11
    // (hom A2 / hom-ref) out of every bitmap. Export writes those same
    // codes for samples. Unused bits in a partial last byte are not a
    // sample code: export fills 0xFF, then clears them to 00.

    for (var_idx, variant_id) in variant_ids.iter().enumerate() {
        let mut hets = Bitmap::new();
        let mut encoded_homs = Bitmap::new();
        let mut missings = Bitmap::new();

        for ind_idx in 0..num_individuals {
            // CRITICAL FIX: Correct byte indexing that properly accounts for variant block structure
            let byte_idx = var_idx * bytes_per_variant + ind_idx / 4;
            let bit_offset = (ind_idx % 4) * 2;

            if let Some(&byte) = genotype_bytes.get(byte_idx) {
                let genotype = (byte >> bit_offset) & 0b11;

                match genotype {
                    0b10 => hets.add(ind_idx as u32),         // Heterozygous
                    0b00 => encoded_homs.add(ind_idx as u32), // Homozygous alternate (hom A1)
                    0b01 => missings.add(ind_idx as u32),     // Missing
                    _ => {}                                   // Homozygous reference (11, hom A2)
                }
            }
        }

        result.push(ETXRoaringGenotype::from_bitmaps(
            variant_id.clone(),
            hets,
            encoded_homs,
            missings,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        ));
    }

    result
}

pub fn convert_phenotype_to_bitmaps(
    file_path: &Path,
    fam_path: &Path,
) -> io::Result<PhenotypeBitmap> {
    // Read IIDs from FAM file to establish the correct order
    let iids = read_fam_file(fam_path)?;

    // Create a map from IID string to index in the FAM file
    let mut iid_to_index = std::collections::HashMap::new();
    for (index, iid) in iids.iter().enumerate() {
        iid_to_index.insert(iid.clone(), index as u32);
    }

    let file = File::open(file_path)?;
    let reader = io::BufReader::new(file);

    let mut cases = Bitmap::new();
    let mut missing = Bitmap::new();

    for line in reader.lines().skip(1) {
        // Skip header
        let line = line?;
        let parts: Vec<&str> = line.split_whitespace().collect();

        if parts.len() != 3 {
            continue; // Skip malformed lines
        }

        let iid = parts[1].to_string();

        // Look up the index for this IID in our FAM file order
        let index = match iid_to_index.get(&iid) {
            Some(&idx) => idx,
            None => continue, // Skip IIDs not in the FAM file
        };

        match parts[2] {
            "-9" | "0" => missing.add(index),
            "2" => cases.add(index),
            "1" => {} // control
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Unexpected phenotype value '{}' for IID '{}'. \
                         Expected -9 or 0 (missing), 1 (control), or 2 (case).",
                        other, iid
                    ),
                ));
            }
        }
    }

    Ok(PhenotypeBitmap {
        id: "test".to_string(),
        cases,
        missing,
    })
}

#[cfg(test)]
mod fam_line_tests {
    use super::read_fam_file;
    use std::io::Write;

    #[test]
    fn a_one_field_fam_line_names_the_path_and_line() {
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(file, "FAM1 IND1 0 0 1 -9\nONLY_FID\n").expect("write fam");
        let err = read_fam_file(file.path()).expect_err("column 2 is required");
        let msg = err.to_string();
        assert!(msg.contains("line 2"), "{msg}");
        assert!(msg.contains("column 2"), "{msg}");
        assert!(msg.contains(&file.path().display().to_string()), "{msg}");
    }

    #[test]
    fn a_fam_line_keeps_column_two() {
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(file, "FAM1 IND1 0 0 1 -9\n").expect("write fam");
        let ids = read_fam_file(file.path()).expect("two fields");
        assert_eq!(ids, ["IND1"]);
    }

    #[test]
    fn a_repeated_individual_id_names_the_path_line_and_id() {
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(
            file,
            "FAM1 A 0 0 1 -9\nFAM2 B 0 0 1 -9\nFAM3 A 0 0 2 -9\nFAM4 C 0 0 1 -9\nFAM5 D 0 0 1 -9\n"
        )
        .expect("write fam");
        let err = read_fam_file(file.path()).expect_err("a repeated IID is invalid");
        let msg = err.to_string();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(msg.contains("line 3"), "{msg}");
        assert!(msg.contains("'A'"), "{msg}");
        assert!(msg.contains(&file.path().display().to_string()), "{msg}");
    }

    #[test]
    fn a_hash_comment_before_the_first_person_is_invalid_data() {
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(file, "# comment\nFAM1 IND1 0 0 1 -9\n").expect("write fam");
        let err = read_fam_file(file.path()).expect_err("a comment line is not a person");
        let msg = err.to_string();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(msg.contains("line 1"), "{msg}");
        assert!(msg.contains(&file.path().display().to_string()), "{msg}");
        assert!(
            !msg.contains("IND1"),
            "the following person must not be returned: {msg}"
        );
    }

    #[test]
    fn a_slash_comment_before_the_first_person_is_invalid_data() {
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(file, "// note\nFAM1 IND1 0 0 1 -9\n").expect("write fam");
        let err = read_fam_file(file.path()).expect_err("a comment line is not a person");
        let msg = err.to_string();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(msg.contains("line 1"), "{msg}");
        assert!(msg.contains(&file.path().display().to_string()), "{msg}");
        assert!(
            !msg.contains("IND1"),
            "the following person must not be returned: {msg}"
        );
    }
}

/// Read genotype bytes for a specific subset of variants (by index into the
/// caller's variant list) from a `.bed` file, then invoke `callback` once
/// with the concatenated bytes and the subset-labelled IDs.
///
/// Caller owns BIM/FAM parsing; pass in canonical `variant_ids` (one per
/// variant row in the companion BIM) and `individual_ids` (one per FAM row).
pub fn process_plink_specific_variants(
    bed_path: &Path,
    individual_ids: &[String],
    variant_ids: &[String],
    variant_indices: &[usize],
    callback: &mut dyn FnMut(&[u8], &[String], &[String]),
) -> io::Result<()> {
    let num_individuals = individual_ids.len();

    let mut bed_file = File::open(bed_path)?;

    let mut magic = [0u8; 3];
    bed_file.read_exact(&mut magic)?;

    if magic != PLINK_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid BED file format (wrong magic bytes)",
        ));
    }

    let bytes_per_variant = num_individuals.div_ceil(4);

    let batch_variant_ids: Vec<_> = variant_indices
        .iter()
        .map(|&idx| variant_ids[idx].clone())
        .collect();

    let mut genotype_buffer = vec![0u8; bytes_per_variant * variant_indices.len()];
    let mut current_buffer_offset = 0;

    for &variant_idx in variant_indices {
        let variant_position = 3 + (variant_idx * bytes_per_variant) as u64;
        bed_file.seek(SeekFrom::Start(variant_position))?;
        bed_file.read_exact(
            &mut genotype_buffer[current_buffer_offset..current_buffer_offset + bytes_per_variant],
        )?;
        current_buffer_offset += bytes_per_variant;
    }

    callback(&genotype_buffer, individual_ids, &batch_variant_ids);

    Ok(())
}
