//! Memory-mapped FASTA reference lookup for convert-time allele alignment.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::convert::allele_alignment::ReferenceGenome;
use empiroar_core::chromosome;

#[derive(Debug, Clone, PartialEq, Eq)]
struct FastaContigIndex {
    length: u64,
    offset: u64,
    line_bases: u32,
    line_width: u32,
}

/// Indexed FASTA reference backed by a read-only memory map.
pub struct FastaReferenceGenome {
    mmap: Arc<Mmap>,
    contigs: HashMap<String, FastaContigIndex>,
}

impl FastaReferenceGenome {
    pub fn open(fasta_path: impl AsRef<Path>) -> io::Result<Self> {
        let fasta_path = fasta_path.as_ref().to_path_buf();
        let fai_path = fasta_path.with_extension("fai");
        if !fai_path.exists() {
            let mut alt = fasta_path.clone();
            alt.set_extension("fa.fai");
            if alt.exists() {
                return Self::open_with_index(&fasta_path, &alt);
            }
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "FASTA index not found: expected {} or {}",
                    fai_path.display(),
                    alt.display()
                ),
            ));
        }
        Self::open_with_index(&fasta_path, &fai_path)
    }

    fn open_with_index(fasta_path: &Path, fai_path: &Path) -> io::Result<Self> {
        let file = File::open(fasta_path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let contigs = parse_fai(fai_path)?;
        Ok(Self {
            mmap: Arc::new(mmap),
            contigs,
        })
    }

    fn contig_index(&self, chrom: &str) -> Option<&FastaContigIndex> {
        if let Some(idx) = self.contigs.get(chrom) {
            return Some(idx);
        }
        let canonical = chromosome::canonical(chrom)?;
        self.contigs.get(canonical.as_ref())
    }

    /// Uppercased reference byte at a 1-based `pos`, or `None` when out of
    /// range or non-ACGTN. Allocation-free: reads a single mmap byte.
    fn base_from_contig(&self, contig: &FastaContigIndex, pos: u32) -> Option<u8> {
        if pos == 0 {
            return None;
        }
        let seq_index = pos.saturating_sub(1) as u64;
        if seq_index >= contig.length {
            return None;
        }
        let line_number = seq_index / contig.line_bases as u64;
        let offset_in_line = seq_index % contig.line_bases as u64;
        let file_offset = contig.offset + line_number * contig.line_width as u64 + offset_in_line;
        let byte = *self.mmap.get(file_offset as usize)?;
        if !matches!(
            byte,
            b'A' | b'C' | b'G' | b'T' | b'N' | b'a' | b'c' | b'g' | b't' | b'n'
        ) {
            return None;
        }
        Some(byte.to_ascii_uppercase())
    }

    fn span_from_contig(&self, contig: &FastaContigIndex, pos: u32, len: usize) -> Option<String> {
        if pos == 0 || len == 0 {
            return None;
        }
        let start = pos.saturating_sub(1) as u64;
        if start >= contig.length || start + len as u64 > contig.length {
            return None;
        }

        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let seq_index = start + i as u64;
            let line_number = seq_index / contig.line_bases as u64;
            let offset_in_line = seq_index % contig.line_bases as u64;
            let file_offset =
                contig.offset + line_number * contig.line_width as u64 + offset_in_line;
            let byte = *self.mmap.get(file_offset as usize)?;
            if !matches!(
                byte,
                b'A' | b'C' | b'G' | b'T' | b'N' | b'a' | b'c' | b'g' | b't' | b'n'
            ) {
                return None;
            }
            out.push(byte.to_ascii_uppercase() as char);
        }
        Some(out.into_iter().collect())
    }
}

impl ReferenceGenome for FastaReferenceGenome {
    fn reference_span_at(&self, chrom: &str, pos: u32, len: usize) -> Option<String> {
        let contig = self.contig_index(chrom)?;
        self.span_from_contig(contig, pos, len)
    }

    fn reference_base_at(&self, chrom: &str, pos: u32) -> Option<u8> {
        let contig = self.contig_index(chrom)?;
        self.base_from_contig(contig, pos)
    }
}

fn parse_fai(path: &Path) -> io::Result<HashMap<String, FastaContigIndex>> {
    let file = BufReader::new(File::open(path)?);
    let mut contigs = HashMap::new();
    for line in file.lines() {
        let line = line?;
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 5 {
            continue;
        }
        let name = fields[0];
        let length = fields[1].parse::<u64>().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid FAI length for {name}: {e}"),
            )
        })?;
        let offset = fields[2].parse::<u64>().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid FAI offset for {name}: {e}"),
            )
        })?;
        let line_bases = fields[3].parse::<u32>().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid FAI line_bases for {name}: {e}"),
            )
        })?;
        let line_width = fields[4].parse::<u32>().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid FAI line_width for {name}: {e}"),
            )
        })?;

        let index = FastaContigIndex {
            length,
            offset,
            line_bases,
            line_width,
        };
        insert_contig_alias(&mut contigs, name, index.clone())?;
        let canonical = chromosome::canonical(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unrecognised chromosome in FAI: {name}"),
            )
        })?;
        insert_contig_alias(&mut contigs, canonical.as_ref(), index)?;
    }
    Ok(contigs)
}

fn insert_contig_alias(
    contigs: &mut HashMap<String, FastaContigIndex>,
    alias: &str,
    index: FastaContigIndex,
) -> io::Result<()> {
    if let Some(existing) = contigs.get(alias) {
        if existing != &index {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("FAI contig alias collision for '{alias}': conflicting entries in index"),
            ));
        }
        return Ok(());
    }
    contigs.insert(alias.to_string(), index);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    use tempfile::TempDir;

    fn write_fixture(dir: &TempDir) -> PathBuf {
        let fasta_path = dir.path().join("ref.fa");
        let mut fasta = std::fs::File::create(&fasta_path).unwrap();
        writeln!(fasta, ">chr1").unwrap();
        writeln!(fasta, "ACGTACGTAC").unwrap();
        writeln!(fasta, ">chr2").unwrap();
        writeln!(fasta, "NNNNG").unwrap();

        let fai_path = dir.path().join("ref.fa.fai");
        let mut fai = std::fs::File::create(&fai_path).unwrap();
        writeln!(fai, "chr1\t10\t6\t10\t11").unwrap();
        writeln!(fai, "chr2\t5\t23\t5\t6").unwrap();
        fasta_path
    }

    #[test]
    fn span_lookup_and_chrom_canonicalization() {
        let dir = TempDir::new().unwrap();
        let fasta_path = write_fixture(&dir);
        let reference = FastaReferenceGenome::open(&fasta_path).unwrap();

        assert_eq!(reference.reference_span_at("chr1", 1, 1), Some("A".into()));
        assert_eq!(reference.reference_span_at("chr1", 10, 1), Some("C".into()));
        assert_eq!(reference.reference_span_at("chr2", 5, 1), Some("G".into()));
        assert_eq!(reference.reference_span_at("2", 5, 1), Some("G".into()));
        assert_eq!(
            reference.reference_span_at("chr1", 5, 3),
            Some("ACG".into())
        );
    }

    #[test]
    fn out_of_range_returns_none() {
        let dir = TempDir::new().unwrap();
        let fasta_path = write_fixture(&dir);
        let reference = FastaReferenceGenome::open(&fasta_path).unwrap();
        assert!(reference.reference_span_at("chr1", 0, 1).is_none());
        assert!(reference.reference_span_at("chr1", 11, 1).is_none());
        assert!(reference.reference_span_at("chr99", 1, 1).is_none());
    }

    #[test]
    fn reference_base_at_matches_single_base_span() {
        let dir = TempDir::new().unwrap();
        let fasta_path = write_fixture(&dir);
        let reference = FastaReferenceGenome::open(&fasta_path).unwrap();

        // Agrees with the (allocating) span lookup for the 1-base case.
        assert_eq!(reference.reference_base_at("chr1", 1), Some(b'A'));
        assert_eq!(reference.reference_base_at("chr1", 10), Some(b'C'));
        assert_eq!(reference.reference_base_at("chr2", 5), Some(b'G'));
        // Chromosome canonicalization applies to the byte path too.
        assert_eq!(reference.reference_base_at("2", 5), Some(b'G'));

        // Out-of-range and unknown contigs return None, mirroring the span path.
        assert!(reference.reference_base_at("chr1", 0).is_none());
        assert!(reference.reference_base_at("chr1", 11).is_none());
        assert!(reference.reference_base_at("chr99", 1).is_none());
    }

    #[test]
    fn fai_rejects_conflicting_contig_aliases() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("ref.fa");
        std::fs::write(&fasta_path, ">chr1\nACGT\n").unwrap();
        let fai_path = dir.path().join("ref.fa.fai");
        let mut fai = std::fs::File::create(&fai_path).unwrap();
        writeln!(fai, "chr1\t4\t6\t4\t5").unwrap();
        writeln!(fai, "1\t4\t20\t4\t5").unwrap();

        let err = parse_fai(&fai_path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("collision"),
            "unexpected error: {err}"
        );
        assert!(FastaReferenceGenome::open(&fasta_path).is_err());
    }

    #[test]
    fn fai_accepts_duplicate_contig_aliases_with_identical_index() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("ref.fa");
        std::fs::write(&fasta_path, ">chr1\nACGT\n").unwrap();
        let fai_path = dir.path().join("ref.fa.fai");
        let mut fai = std::fs::File::create(&fai_path).unwrap();
        writeln!(fai, "chr1\t4\t6\t4\t5").unwrap();
        writeln!(fai, "1\t4\t6\t4\t5").unwrap();

        let reference = FastaReferenceGenome::open(&fasta_path).unwrap();
        assert_eq!(reference.reference_span_at("1", 1, 1), Some("A".into()));
        assert_eq!(reference.reference_span_at("chr1", 1, 1), Some("A".into()));
    }
}
