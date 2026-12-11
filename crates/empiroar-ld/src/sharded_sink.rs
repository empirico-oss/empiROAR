//! LD-reporter glue over the two parquet output shapes.
//!
//! The window LD reporter emits pairs from a per-chromosome scan and must be
//! able to write them either as one flat file (the historical default) or as
//! row-bounded `chrom=<C>/part-NNNN.parquet` shards. This module unifies both
//! behind a single [`LdPairWriter`] trait so the pair-emitting scan
//! ([`super::parquet_ld`]) is agnostic to the output shape.
//!
//! The sharding mechanism itself is generic and lives in `empiroar-parquet`
//! ([`PartitionedShardSink`] / [`RollingShardWriter`]); this module only adapts
//! it, and the shared single-file [`ParallelParquetSink`], to the trait.

use std::io;
use std::sync::Arc;

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;

use empiroar_parquet::{CancellationClose, ParallelParquetSink, RollingShardWriter};

#[derive(Debug)]
struct LdOutputError(io::Error);

impl std::fmt::Display for LdOutputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for LdOutputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

pub(crate) fn output_error(error: io::Error) -> io::Error {
    io::Error::new(error.kind(), LdOutputError(error))
}

pub(crate) fn is_output_error(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|source| source.is::<LdOutputError>())
}

pub(crate) fn append_output_batch(
    writer: &mut dyn LdPairWriter,
    batch: &RecordBatch,
) -> io::Result<()> {
    writer.append_batch(batch).map_err(output_error)
}

/// Sink that appends emitted LD pair batches for one chromosome, in one of two
/// shapes.
///
/// Both shapes are driven identically by [`super::parquet_ld`]'s per-chromosome
/// scan: build a batch against [`Self::schema`], then [`Self::append_batch`],
/// and [`Self::finish`] once the chromosome is done. The concrete type decides
/// whether that lands in a single shared file or a rolling per-chromosome shard
/// set.
pub(crate) trait LdPairWriter {
    /// Schema every appended batch must match.
    fn schema(&self) -> &Arc<Schema>;

    /// Append one completed batch.
    fn append_batch(&mut self, batch: &RecordBatch) -> io::Result<()>;

    /// Finalize this writer. For the single-file sink this is a no-op (the
    /// shared sink is closed once by the caller); for a shard writer it closes
    /// the currently-open part file.
    fn finish(self: Box<Self>) -> io::Result<()>;

    /// Stop this writer and close any footer it owns without returning success.
    fn close_for_cancellation(self: Box<Self>) -> io::Result<CancellationClose>;
}

/// A per-chromosome handle over the shared single-file [`ParallelParquetSink`].
///
/// Kept as a thin borrow so the single-file behavior is byte-identical to a
/// direct sink: all chromosomes append into the one file the sink owns, and the
/// caller closes that sink exactly once after every worker finishes.
pub(crate) struct SingleFileWriter<'a> {
    sink: &'a ParallelParquetSink,
}

impl<'a> SingleFileWriter<'a> {
    pub(crate) fn new(sink: &'a ParallelParquetSink) -> Self {
        Self { sink }
    }
}

impl LdPairWriter for SingleFileWriter<'_> {
    fn schema(&self) -> &Arc<Schema> {
        self.sink.schema()
    }

    fn append_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        self.sink.append_batch(batch)
    }

    fn finish(self: Box<Self>) -> io::Result<()> {
        // The shared sink is closed once by the caller after all workers join.
        Ok(())
    }

    fn close_for_cancellation(self: Box<Self>) -> io::Result<CancellationClose> {
        self.sink.stop_accepting()?;
        Ok(CancellationClose::Cancelled)
    }
}

/// Adapts the generic [`RollingShardWriter`] (one chromosome's
/// `chrom=<C>/part-NNNN.parquet` shards) to [`LdPairWriter`].
impl LdPairWriter for RollingShardWriter {
    fn schema(&self) -> &Arc<Schema> {
        RollingShardWriter::schema(self)
    }

    fn append_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        RollingShardWriter::append_batch(self, batch)
    }

    fn finish(self: Box<Self>) -> io::Result<()> {
        RollingShardWriter::finish(*self)
    }

    fn close_for_cancellation(self: Box<Self>) -> io::Result<CancellationClose> {
        RollingShardWriter::close_for_cancellation(*self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Schema;

    struct FailingWriter {
        schema: Arc<Schema>,
    }

    impl LdPairWriter for FailingWriter {
        fn schema(&self) -> &Arc<Schema> {
            &self.schema
        }

        fn append_batch(&mut self, _batch: &RecordBatch) -> io::Result<()> {
            Err(io::Error::other("injected writer failure"))
        }

        fn finish(self: Box<Self>) -> io::Result<()> {
            Ok(())
        }

        fn close_for_cancellation(self: Box<Self>) -> io::Result<CancellationClose> {
            Ok(CancellationClose::Cancelled)
        }
    }

    #[test]
    fn append_errors_are_tagged_as_output_failures() {
        let schema = Arc::new(Schema::empty());
        let batch = RecordBatch::new_empty(Arc::clone(&schema));
        let mut writer = FailingWriter { schema };

        let error = append_output_batch(&mut writer, &batch).expect_err("write must fail");
        assert!(is_output_error(&error));
        assert!(error.to_string().contains("injected writer failure"));
    }
}
