#!/usr/bin/env python3
import sys
import os
import argparse


def convert_txt_to_parquet(input_file, output_file=None):
    try:
        import pandas as pd
        import pyarrow.parquet as pq
        import pyarrow as pa
    except ImportError as e:
        print(f"Error: Required library not found: {e}")
        print("Please install: pip install pandas pyarrow")
        sys.exit(1)

    if not os.path.exists(input_file):
        print(f"Error: File '{input_file}' not found")
        sys.exit(1)

    if output_file is None:
        output_file = os.path.splitext(input_file)[0] + ".parquet"

    print(f"Reading {input_file}...")

    chunk_size = 100000
    first_chunk = True
    writer = None
    total_rows = 0

    try:
        for i, chunk in enumerate(
            pd.read_csv(
                input_file,
                sep="\t",
                chunksize=chunk_size,
                low_memory=True,
                dtype={"eid": str},
            )
        ):
            if first_chunk:
                print(f"Columns: {list(chunk.columns)}")
                print(f"Dtypes: {chunk.dtypes.to_dict()}")
                first_chunk = False

            table = pa.Table.from_pandas(chunk, preserve_index=False)

            if writer is None:
                writer = pq.ParquetWriter(
                    output_file, table.schema, compression="snappy"
                )

            writer.write_table(table)
            total_rows += len(chunk)

            if (i + 1) % 5 == 0:
                print(f"Processed {total_rows} rows...")

            del chunk
            del table

        if writer:
            writer.close()

        print(f"Successfully wrote {output_file}")
        print(f"Total rows: {total_rows}")

        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file) / (1024 * 1024)
            print(f"File size: {file_size:.2f} MB")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if writer:
            writer.close()
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert tab-separated text file to Parquet format"
    )
    parser.add_argument("input_file", help="Input text file path")
    parser.add_argument(
        "-o",
        "--output",
        help="Output parquet file path (default: same as input with .parquet extension)",
    )

    args = parser.parse_args()

    convert_txt_to_parquet(args.input_file, args.output)
