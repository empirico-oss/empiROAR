#!/usr/bin/env python3
"""Prepare a small, deterministic GRCh38 1000 Genomes tutorial VCF.

Requires pysam==0.24.1 and a PLINK 2 executable; see README.md.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from itertools import repeat
from pathlib import Path
import subprocess
import time
import urllib.request

import pysam

BASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/"
PANEL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"
LENGTHS = [
    248956422,
    242193529,
    198295559,
    190214555,
    181538259,
    170805979,
    159345973,
    145138636,
    138394717,
    133797422,
    135086622,
    133275309,
    114364328,
    107043718,
    101991189,
    90338345,
    83257441,
    80373285,
    58617616,
    64444167,
    46709983,
    50818468,
]
DENSE = {2: 100_000_000, 8: 80_000_000, 12: 60_000_000, 20: 30_000_000}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url, path):
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, temp)
        temp.replace(path)


def snp(record):
    return len(record.alleles) == 2 and all(
        a in ("A", "C", "G", "T") for a in record.alleles
    )


def fetch_chromosome(chrom, length, cache, samples):
    for attempt in range(3):
        try:
            return fetch_chromosome_once(chrom, length, cache, samples)
        except OSError:
            if attempt == 2:
                raise
            print(f"chr{chrom}: read failed; retrying ({attempt + 1}/2)", flush=True)
            time.sleep(2**attempt)


def fetch_chromosome_once(chrom, length, cache, samples):
    name = f"1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    url = BASE + name
    cached = cache / f"chr{chrom}.json"
    if not cached.exists():
        index = cache / (name + ".tbi")
        download(url + ".tbi", index)
        with pysam.VariantFile(url, index_filename=str(index)) as source:
            order = list(source.header.samples)
            assert len(order) == 3202 and samples <= set(order)
            selected = {}
            count = 37 if chrom <= 8 else 36
            # First biallelic SNP at/after each equally spaced interior target.
            targets = [
                (length * i // (count + 1), 1, "distributed")
                for i in range(1, count + 1)
            ]
            if chrom in DENSE:
                targets.append((DENSE[chrom], 50, "dense"))
            for target, needed, group in targets:
                found = 0

                # Targets use 1-based coordinates; pysam fetch uses 0-based bounds.
                def records_after_target():
                    start = target - 1
                    limit = (
                        min(target + 1_000_000, length) if group == "dense" else length
                    )
                    while start < limit:
                        end = min(start + 1_000_000, limit)
                        yield from source.fetch(f"chr{chrom}", start, end)
                        start = end

                for record in records_after_target():
                    key = (record.pos, record.ref, record.alts)
                    if not snp(record) or key in selected:
                        continue
                    fields = str(record).rstrip("\n").split("\t")
                    gt_index = fields[8].split(":").index("GT")
                    gts = [value.split(":")[gt_index] for value in fields[9:]]
                    identifier = (
                        f"chr{chrom}:{record.pos}:{record.ref}:{record.alts[0]}"
                    )
                    selected[key] = dict(
                        chrom=f"chr{chrom}",
                        pos=record.pos,
                        ref=record.ref,
                        alt=record.alts[0],
                        id=identifier,
                        group=group,
                        target=target,
                        gt=gts,
                    )
                    found += 1
                    if found == needed:
                        break
                print(f"chr{chrom}: {len(selected)} SNPs selected", flush=True)
                if found != needed:
                    raise RuntimeError(
                        f"Not enough SNPs near chr{chrom}:{target}; found {found}/{needed}"
                    )
            payload = dict(
                samples=order,
                variants=sorted(
                    selected.values(), key=lambda r: (r["pos"], r["ref"], r["alt"])
                ),
            )
            temporary = cached.with_suffix(".part")
            temporary.write_text(json.dumps(payload))
            temporary.replace(cached)
    return cached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plink2", default="plink2")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    panel = args.cache / "phase3.panel"
    download(PANEL, panel)
    rows = [line.split() for line in panel.read_text().splitlines()[1:] if line.strip()]
    assert len(rows) == 2504 and len({r[0] for r in rows}) == 2504
    samples = {r[0] for r in rows}
    with (args.output / "samples.tsv").open("w") as out:
        out.write("iid\tpopulation\tsuperpopulation\tsex\n")
        out.writelines("\t".join(r[:4]) + "\n" for r in rows)
    keep = args.cache / "keep.txt"
    keep.write_text("#IID\n" + "\n".join(r[0] for r in rows) + "\n")
    source_manifest = args.cache / "20220804_manifest.txt"
    download(BASE + source_manifest.name, source_manifest)
    source_md5 = dict(line.split() for line in source_manifest.read_text().splitlines())
    selections = []
    sources = []
    sample_order = None
    with ProcessPoolExecutor(max_workers=4) as pool:
        cached_files = list(
            pool.map(
                fetch_chromosome,
                range(1, 23),
                LENGTHS,
                repeat(args.cache),
                repeat(samples),
            )
        )
    for chrom, cached in enumerate(cached_files, 1):
        name = f"1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
        url = BASE + name
        payload = json.loads(cached.read_text())
        if sample_order is None:
            sample_order = payload["samples"]
        assert sample_order == payload["samples"]
        selections.extend(payload["variants"])
        sources.append(
            dict(
                url=url,
                published_md5=source_md5[name],
                selected_records_sha256=digest(cached),
            )
        )
        print(f'chr{chrom}: {len(payload["variants"])} SNPs ready', flush=True)
    assert len(selections) == 1000
    assert Counter(r["group"] for r in selections) == {"distributed": 800, "dense": 200}
    assert len({r["id"] for r in selections}) == 1000
    candidate = args.cache / "selected-3202.vcf"
    with candidate.open("w") as out:
        out.write("##fileformat=VCFv4.2\n##reference=GRCh38\n")
        for chrom, length in enumerate(LENGTHS, 1):
            out.write(f"##contig=<ID=chr{chrom},length={length}>\n")
        out.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        out.write(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(sample_order)
            + "\n"
        )
        for r in selections:
            out.write(
                "\t".join(
                    [
                        r["chrom"],
                        str(r["pos"]),
                        r["id"],
                        r["ref"],
                        r["alt"],
                        ".",
                        ".",
                        ".",
                        "GT",
                    ]
                    + r["gt"]
                )
                + "\n"
            )
    prefix = args.output / "1000g-grch38-2504-1000snps"
    command = [
        args.plink2,
        "--vcf",
        str(candidate.resolve()),
        "--keep",
        str(keep.resolve()),
        "--snps-only",
        "just-acgt",
        "--max-alleles",
        "2",
        "--export",
        "vcf",
        "bgz",
        "id-paste=iid",
        "--output-chr",
        "chrM",
        "--threads",
        "2",
        "--memory",
        "1024",
        "--out",
        str(prefix.resolve()),
    ]
    subprocess.run(command, check=True)
    vcf = Path(str(prefix) + ".vcf.gz")
    pysam.tabix_index(str(vcf), preset="vcf", force=True)
    missing = 0
    allele_counts = []
    with pysam.VariantFile(str(vcf)) as result:
        result_order = list(result.header.samples)
        assert set(result_order) == samples and len(result_order) == 2504
        indices = [sample_order.index(s) for s in result_order]
        observed = 0
        for record, expected in zip(result, selections, strict=True):
            assert (record.chrom, record.pos, record.ref, record.alts[0]) == (
                expected["chrom"],
                expected["pos"],
                expected["ref"],
                expected["alt"],
            )
            ac = an = 0
            for sid, idx in zip(result_order, indices):
                original = expected["gt"][idx]
                alleles = tuple(
                    None if a == "." else int(a)
                    for a in original.replace("|", "/").split("/")
                )
                actual = record.samples[sid]["GT"]
                assert actual == alleles, (record.id, sid, actual, alleles)
                if len(set(alleles)) > 1 and None not in alleles:
                    assert record.samples[sid].phased == ("|" in original)
                missing += int(None in actual)
                ac += sum(a for a in actual if a is not None)
                an += sum(a is not None for a in actual)
            allele_counts.append((ac, an))
            observed += 1
        assert observed == 1000
    with (args.output / "variants.tsv").open("w") as out:
        columns = ["chrom", "pos", "ref", "alt", "id", "group", "target"]
        writer = csv.DictWriter(
            out, fieldnames=columns, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(selections)
    summary = dict(
        samples=2504,
        variants=1000,
        genome_build="GRCh38",
        selection_groups={"distributed": 800, "dense": 200},
        populations=dict(Counter(r[1] for r in rows)),
        superpopulations=dict(Counter(r[2] for r in rows)),
        missing_genotypes=missing,
        monomorphic_variants=sum(ac == 0 or ac == an for ac, an in allele_counts),
        variants_with_mac_at_least_2=sum(
            min(ac, an - ac) >= 2 for ac, an in allele_counts
        ),
        variants_with_maf_at_least_001=sum(
            an > 0 and min(ac, an - ac) / an >= 0.01 for ac, an in allele_counts
        ),
        genotype_validation="All 2,504,000 exported genotypes match the selected source calls; heterozygous phasing checked.",
        plink_version=subprocess.check_output(
            [args.plink2, "--version"], text=True
        ).strip(),
        pysam_version=pysam.__version__,
        command=command,
        sources=sources,
        panel=dict(url=PANEL, sha256=digest(panel)),
        source_checksums_note="Published full-file MD5s recorded for identification, not verified by full-file downloads.",
        output_sha256={
            p.name: digest(p)
            for p in [
                vcf,
                Path(str(vcf) + ".tbi"),
                args.output / "samples.tsv",
                args.output / "variants.tsv",
            ]
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "samples",
                    "variants",
                    "missing_genotypes",
                    "monomorphic_variants",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
