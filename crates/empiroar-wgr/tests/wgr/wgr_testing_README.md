# WGR Testing

## Test Files

### Focused Tests
- **`wgr_test.rs`**: Data structures, configuration, and basic entity tests
- **`eigendecomposition_solver_test.rs`**: Near-singular eigenvalue flooring and buffer compatibility
- **`preprocessing_test.rs`**: Genotype/phenotype preprocessing and residualization
- **`missing_value_test.rs`**: Missing value handling across the pipeline
- **`order_preservation_test.rs`**: Sample and variant ordering guarantees

### Pipeline Tests
- **`loco_oracle.rs`**: End-to-end LOCO offsets checked against the REGENIE fixture
- **`partitioned_export_test.rs`**: Partitioned LOCO offset export and metadata
- **`wgr_write_mode_test.rs`**: Write mode behavior (ErrorIfExists, Overwrite, Append)

### Test Utilities
- **`synthetic_data.rs`**: Controlled synthetic dataset generation with configurable heritability, MAF, and LD structure

## Running Tests

```bash
# All WGR tests
cargo test -p empiroar-wgr

# The LOCO oracle, filtered from the WGR integration test target
cargo test -p empiroar-wgr --test wgr loco_oracle::
```
