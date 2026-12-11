use std::error::Error;

use empiroar_experimental::burden::BurdenConfig;

use crate::cli::args::BurdenArgs;

/// Map the CLI arguments onto the burden run config.
///
/// The config carries no storage policy: the aggregation's remote dataset
/// read consumes the storage policy the composition root accepted, and a
/// local `--input` needs no setup at all.
pub fn burden_config_from_args(
    a: BurdenArgs,
    _threads: &empiroar_settings::Sourced<u32>,
) -> Result<BurdenConfig, Box<dyn Error>> {
    Ok(BurdenConfig {
        dataset_path: a.input,
        burden_path: a.burdens,
        output_path: a.output,
        block_size: a.block_size,
        write_mode: a.write_mode,
    })
}
