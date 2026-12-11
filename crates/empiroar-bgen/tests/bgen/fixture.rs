//! Hand-built BGEN bytes.
//!
//! Deliberately **not** written with [`empiroar_bgen::write`]: a fixture built
//! by the encoder under test cannot catch a bug the encoder and decoder share,
//! and the two most damaging BGEN bugs — a mis-scaled probability and an
//! off-by-four block length — are exactly that shape. Everything here is
//! assembled from the specification's byte tables directly.

#![allow(dead_code)]

use std::io::Write;

/// Raw stored probability values for one sample, already scaled to `bits`.
#[derive(Debug, Clone)]
pub struct SampleProbabilities {
    /// Ploidy, 0..=63.
    pub ploidy: u8,
    /// Whether the missingness bit is set.
    pub missing: bool,
    /// The stored values, in the order the layout defines.
    pub values: Vec<u32>,
}

impl SampleProbabilities {
    /// A diploid sample with two stored values (the third is inferred).
    pub fn diploid(values: [u32; 2]) -> Self {
        Self {
            ploidy: 2,
            missing: false,
            values: values.to_vec(),
        }
    }

    /// A diploid sample the file flags as missing. Its values are stored as
    /// zeroes, which is what the specification asks for.
    pub fn diploid_missing() -> Self {
        Self {
            ploidy: 2,
            missing: true,
            values: vec![0, 0],
        }
    }

    /// A haploid sample: one stored value, the second allele inferred.
    pub fn haploid(value: u32) -> Self {
        Self {
            ploidy: 1,
            missing: false,
            values: vec![value],
        }
    }
}

/// One variant in a fixture.
#[derive(Debug, Clone)]
pub struct FixtureVariant {
    pub id: String,
    pub rsid: String,
    pub chrom: String,
    pub pos: u32,
    pub alleles: Vec<String>,
    pub bits: u8,
    pub phased: bool,
    pub samples: Vec<SampleProbabilities>,
    /// Layout-1 only: three explicit `u16` values per sample.
    pub layout1: Vec<[u16; 3]>,
}

impl FixtureVariant {
    pub fn new(chrom: &str, pos: u32, id: &str, alleles: &[&str]) -> Self {
        Self {
            id: id.to_string(),
            rsid: format!("rs{id}"),
            chrom: chrom.to_string(),
            pos,
            alleles: alleles.iter().map(|a| a.to_string()).collect(),
            bits: 8,
            phased: false,
            samples: Vec::new(),
            layout1: Vec::new(),
        }
    }

    pub fn with_bits(mut self, bits: u8) -> Self {
        self.bits = bits;
        self
    }

    pub fn phased(mut self) -> Self {
        self.phased = true;
        self
    }

    pub fn with_samples(mut self, samples: Vec<SampleProbabilities>) -> Self {
        self.samples = samples;
        self
    }

    pub fn with_layout1(mut self, rows: Vec<[u16; 3]>) -> Self {
        self.layout1 = rows;
        self
    }
}

/// A whole synthetic BGEN.
#[derive(Debug, Clone)]
pub struct BgenFixture {
    pub samples: Vec<String>,
    /// 1 or 2.
    pub layout: u32,
    /// 0 none, 1 zlib, 2 zstd.
    pub compression: u32,
    pub embed_samples: bool,
    /// Layout 1 only: whether to write the per-variant sample-count field.
    pub layout1_leading_count: bool,
    pub variants: Vec<FixtureVariant>,
}

impl BgenFixture {
    pub fn new(samples: &[&str]) -> Self {
        Self {
            samples: samples.iter().map(|s| s.to_string()).collect(),
            layout: 2,
            compression: 0,
            embed_samples: true,
            layout1_leading_count: true,
            variants: Vec::new(),
        }
    }

    pub fn layout1(mut self) -> Self {
        self.layout = 1;
        self
    }

    pub fn compression(mut self, codec: u32) -> Self {
        self.compression = codec;
        self
    }

    pub fn without_embedded_samples(mut self) -> Self {
        self.embed_samples = false;
        self
    }

    pub fn without_leading_sample_count(mut self) -> Self {
        self.layout1_leading_count = false;
        self
    }

    pub fn with_variant(mut self, variant: FixtureVariant) -> Self {
        self.variants.push(variant);
        self
    }

    /// Assemble the file.
    pub fn build(&self) -> Vec<u8> {
        let n = self.samples.len() as u32;

        let mut sample_block = Vec::new();
        if self.embed_samples {
            let body_len: usize = 8 + self.samples.iter().map(|s| 2 + s.len()).sum::<usize>();
            sample_block.extend_from_slice(&(body_len as u32).to_le_bytes());
            sample_block.extend_from_slice(&n.to_le_bytes());
            for id in &self.samples {
                sample_block.extend_from_slice(&(id.len() as u16).to_le_bytes());
                sample_block.extend_from_slice(id.as_bytes());
            }
        }

        let header_len: u32 = 20;
        let offset = header_len as usize + sample_block.len();

        let mut out = Vec::new();
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&(self.variants.len() as u32).to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(b"bgen");
        let mut flags = self.compression | (self.layout << 2);
        if self.embed_samples {
            flags |= 1 << 31;
        }
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&sample_block);
        // `offset` is measured from file byte 4, so the first variant begins at
        // absolute byte `offset + 4`.
        debug_assert_eq!(out.len(), offset + 4);

        for variant in &self.variants {
            self.append_variant(&mut out, variant, n);
        }
        out
    }

    fn append_variant(&self, out: &mut Vec<u8>, variant: &FixtureVariant, n: u32) {
        if self.layout == 1 && self.layout1_leading_count {
            out.extend_from_slice(&n.to_le_bytes());
        }
        push_short(out, &variant.id);
        push_short(out, &variant.rsid);
        push_short(out, &variant.chrom);
        out.extend_from_slice(&variant.pos.to_le_bytes());
        if self.layout == 2 {
            out.extend_from_slice(&(variant.alleles.len() as u16).to_le_bytes());
        }
        for allele in &variant.alleles {
            out.extend_from_slice(&(allele.len() as u32).to_le_bytes());
            out.extend_from_slice(allele.as_bytes());
        }

        let payload = if self.layout == 1 {
            let mut bytes = Vec::with_capacity(variant.layout1.len() * 6);
            for row in &variant.layout1 {
                for value in row {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            bytes
        } else {
            self.layout2_payload(variant, n)
        };

        match self.compression {
            0 => {
                // Layout 1 uncompressed has NO length prefix. Layout 2
                // uncompressed has one.
                if self.layout == 2 {
                    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                }
                out.extend_from_slice(&payload);
            }
            codec => {
                let compressed = match codec {
                    1 => {
                        let mut encoder = flate2::write::ZlibEncoder::new(
                            Vec::new(),
                            flate2::Compression::default(),
                        );
                        encoder.write_all(&payload).unwrap();
                        encoder.finish().unwrap()
                    }
                    2 => zstd::stream::encode_all(payload.as_slice(), 3).unwrap(),
                    other => panic!("unsupported fixture codec {other}"),
                };
                if self.layout == 1 {
                    // Layout 1 compressed: a single `C`, no `D`.
                    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
                    out.extend_from_slice(&compressed);
                } else {
                    // Layout 2 compressed: `C` counts the `D` field it precedes.
                    out.extend_from_slice(&(compressed.len() as u32 + 4).to_le_bytes());
                    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                    out.extend_from_slice(&compressed);
                }
            }
        }
    }

    fn layout2_payload(&self, variant: &FixtureVariant, n: u32) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&n.to_le_bytes());
        payload.extend_from_slice(&(variant.alleles.len() as u16).to_le_bytes());
        let min = variant.samples.iter().map(|s| s.ploidy).min().unwrap_or(2);
        let max = variant.samples.iter().map(|s| s.ploidy).max().unwrap_or(2);
        payload.push(min);
        payload.push(max);
        for sample in &variant.samples {
            payload.push(sample.ploidy | if sample.missing { 0b1000_0000 } else { 0 });
        }
        payload.push(u8::from(variant.phased));
        payload.push(variant.bits);

        let mut writer = FixtureBitWriter::new(&mut payload);
        for sample in &variant.samples {
            for value in &sample.values {
                writer.write(*value as u64, variant.bits);
            }
        }
        writer.finish();
        payload
    }
}

fn push_short(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u16).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// LSB-first, contiguous, no per-value alignment.
struct FixtureBitWriter<'a> {
    out: &'a mut Vec<u8>,
    accumulator: u64,
    held: u32,
}

impl<'a> FixtureBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            accumulator: 0,
            held: 0,
        }
    }
    fn write(&mut self, value: u64, bits: u8) {
        self.accumulator |= value << self.held;
        self.held += u32::from(bits);
        while self.held >= 8 {
            self.out.push((self.accumulator & 0xFF) as u8);
            self.accumulator >>= 8;
            self.held -= 8;
        }
    }
    fn finish(self) {
        if self.held > 0 {
            self.out.push((self.accumulator & 0xFF) as u8);
        }
    }
}

/// The full-scale value at `bits`, i.e. probability 1.0.
pub fn one(bits: u8) -> u32 {
    if bits == 32 {
        u32::MAX
    } else {
        ((1u64 << bits) - 1) as u32
    }
}
