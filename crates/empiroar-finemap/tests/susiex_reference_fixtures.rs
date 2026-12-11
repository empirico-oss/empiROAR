//! The engine against outputs of the SuSiEx reference binary.
//!
//! Each directory under `fixtures/susiex_reference/<case>/<region>/` is one
//! region exported by `finemap-susiex --export-susiex-inputs` together with
//! what SuSiEx (commit 1db2f58, built and run by
//! `tests/susiex_reference_oracle`) wrote for it: `ref.summary`, `ref.cs`,
//! `ref.snp`, and `reference.json` with the flags, status, final `L` and
//! iteration count. The inputs are rebuilt here from the exported files, so
//! this checks the model, not region assembly; regenerate with
//! `run_oracle.py --save-fixtures`.
//!
//! The reference prints six significant digits: probabilities gate at an
//! absolute 1e-5, log Bayes factors at 1e-5 relative to `max(1, |x|)`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use empiroar_finemap::susiex::{fit, FitStatus, SusiexFit, SusiexInputs, SusiexParams};
use serde_json::Value;

const PROB_TOL: f64 = 1e-5;
const LBF_REL_TOL: f64 = 1e-5;

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/susiex_reference")
}

fn region_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for case in fs::read_dir(fixture_root()).expect("fixture root") {
        for region in fs::read_dir(case.unwrap().path()).unwrap() {
            dirs.push(region.unwrap().path());
        }
    }
    dirs.sort();
    dirs
}

fn lines(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

struct Region {
    variants: Vec<String>,
    inputs: SusiexInputs,
}

/// Rebuild the engine inputs the port fitted: the variants with both LD and
/// summary statistics in some ancestry, in position order; a zero LD row and
/// column wherever a variant is outside that ancestry's panel.
fn load_region(dir: &Path, manifest: &Value) -> Region {
    let n_gwas: Vec<u32> = manifest["n_gwas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let k = n_gwas.len();
    let mut panels = Vec::with_capacity(k);
    let mut sumstats = Vec::with_capacity(k);
    let mut positions: HashMap<String, u64> = HashMap::new();
    for a in 1..=k {
        let panel: Vec<String> = lines(&dir.join(format!("pop{a}_ref.bim")))
            .iter()
            .map(|l| l.split('\t').nth(1).unwrap().to_owned())
            .collect();
        let bytes = fs::read(dir.join(format!("pop{a}.ld.bin"))).unwrap();
        let ld: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(ld.len(), panel.len() * panel.len(), "{}", dir.display());
        panels.push((panel, ld));

        let mut rows: HashMap<String, (f64, f64)> = HashMap::new();
        for line in lines(&dir.join(format!("pop{a}.sumstats.tsv")))
            .iter()
            .skip(1)
        {
            let cells: Vec<&str> = line.split('\t').collect();
            positions.insert(cells[1].to_owned(), cells[2].parse().unwrap());
            let z: f64 = cells[5].parse().unwrap();
            let p: f64 = cells[7].parse().unwrap();
            rows.insert(cells[1].to_owned(), (z, p));
        }
        sumstats.push(rows);
    }

    let mut variants: Vec<String> = (0..k)
        .flat_map(|a| {
            let rows = &sumstats[a];
            panels[a]
                .0
                .iter()
                .filter(move |v| rows.contains_key(*v))
                .cloned()
        })
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    variants.sort_by(|x, y| (positions[x], x).cmp(&(positions[y], y)));
    let p = variants.len();
    let index: HashMap<&str, usize> = variants
        .iter()
        .enumerate()
        .map(|(j, v)| (v.as_str(), j))
        .collect();

    let (mut ld, mut beta, mut pval, mut present) = (vec![], vec![], vec![], vec![]);
    for a in 0..k {
        let (panel, panel_ld) = &panels[a];
        let mut matrix = vec![0f32; p * p];
        let slots: Vec<Option<usize>> = panel
            .iter()
            .map(|v| index.get(v.as_str()).copied())
            .collect();
        for (r, si) in slots.iter().enumerate() {
            for (c, sj) in slots.iter().enumerate() {
                if let (Some(i), Some(j)) = (si, sj) {
                    matrix[i * p + j] = panel_ld[r * panel.len() + c];
                }
            }
        }
        let in_panel: HashSet<&str> = panel.iter().map(String::as_str).collect();
        let sqrt_n = f64::from(n_gwas[a]).sqrt();
        let mut b = vec![0.0; p];
        let mut pv = vec![1.0; p];
        let mut has = vec![false; p];
        for (j, v) in variants.iter().enumerate() {
            if let (true, Some(&(z, pvalue))) = (in_panel.contains(v.as_str()), sumstats[a].get(v))
            {
                b[j] = z / sqrt_n;
                pv[j] = pvalue;
                has[j] = true;
            }
        }
        ld.push(matrix);
        beta.push(b);
        pval.push(pv);
        present.push(has);
    }
    Region {
        variants,
        inputs: SusiexInputs::new(ld, beta, pval, present, n_gwas).unwrap(),
    }
}

fn params(flags: &Value) -> SusiexParams {
    let get = |name: &str| flags[name].as_str().unwrap();
    SusiexParams {
        n_sig: get("--n_sig").parse().unwrap(),
        level: get("--level").parse().unwrap(),
        min_purity: get("--min_purity").parse().unwrap(),
        pval_thresh: get("--pval_thresh").parse().unwrap(),
        max_iter: get("--max_iter").parse().unwrap(),
        tol: get("--tol").parse().unwrap(),
        mult_step: get("--mult-step") == "True",
    }
}

struct RefSet {
    length: usize,
    purity: f64,
    max_pip_snp: String,
    max_pip: f64,
    posthoc: Vec<f64>,
    members: BTreeMap<String, (f64, f64)>,
}

fn columns(header: &str) -> HashMap<String, usize> {
    header
        .split('\t')
        .enumerate()
        .map(|(i, name)| (name.to_owned(), i))
        .collect()
}

fn reference_sets(dir: &Path) -> Vec<RefSet> {
    let summary = lines(&dir.join("ref.summary"));
    if matches!(summary[1].as_str(), "FAIL" | "NULL") {
        return Vec::new();
    }
    let col = columns(&summary[1]);
    let posthoc_cols: Vec<usize> = summary[1]
        .split('\t')
        .enumerate()
        .filter(|(_, n)| n.starts_with("POST-HOC_PROB_POP"))
        .map(|(i, _)| i)
        .collect();
    let mut sets: Vec<RefSet> = summary[2..]
        .iter()
        .map(|row| {
            let cells: Vec<&str> = row.split('\t').collect();
            RefSet {
                length: cells[col["CS_LENGTH"]].parse().unwrap(),
                purity: cells[col["CS_PURITY"]].parse().unwrap(),
                max_pip_snp: cells[col["MAX_PIP_SNP"]].to_owned(),
                max_pip: cells[col["MAX_PIP"]].parse().unwrap(),
                posthoc: posthoc_cols
                    .iter()
                    .map(|&i| cells[i].parse().unwrap())
                    .collect(),
                members: BTreeMap::new(),
            }
        })
        .collect();
    let cs = lines(&dir.join("ref.cs"));
    let ccol = columns(&cs[0]);
    for row in &cs[1..] {
        let cells: Vec<&str> = row.split('\t').collect();
        let id: usize = cells[ccol["CS_ID"]].parse().unwrap();
        sets[id - 1].members.insert(
            cells[ccol["SNP"]].to_owned(),
            (
                cells[ccol["CS_PIP"]].parse().unwrap(),
                cells[ccol["OVRL_PIP"]].parse().unwrap(),
            ),
        );
    }
    sets
}

/// `.snp` rows: variant ID to `[cs][1 + k]` (`PIP`, then `LogBF` per ancestry).
fn reference_snp(dir: &Path, k: usize) -> HashMap<String, Vec<Vec<f64>>> {
    let rows = lines(&dir.join("ref.snp"));
    rows[1..]
        .iter()
        .map(|row| {
            let cells: Vec<&str> = row.split('\t').collect();
            let values: Vec<f64> = cells[2..].iter().map(|v| v.parse().unwrap()).collect();
            (
                cells[1].to_owned(),
                values.chunks(k + 1).map(<[f64]>::to_vec).collect(),
            )
        })
        .collect()
}

fn close(what: &str, port: f64, reference: f64, tol: f64) {
    assert!(
        (port - reference).abs() <= tol,
        "{what}: port {port} vs reference {reference} (tol {tol})"
    );
}

fn check_region(dir: &Path) {
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let expected: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("reference.json")).unwrap()).unwrap();
    let region = load_region(dir, &manifest);
    let result: SusiexFit = fit(&region.inputs, &params(&expected["susiex_flags"]));
    let at = dir.display();

    let reference_failed = expected["status"] == "FAIL";
    assert_eq!(
        result.status != FitStatus::Converged,
        reference_failed,
        "{at}: status {:?}",
        result.status
    );
    assert_eq!(
        result.n_sig as u64,
        expected["n_sig"].as_u64().unwrap(),
        "{at}: L"
    );
    assert_eq!(
        result.iterations as u64,
        expected["iterations"].as_u64().unwrap(),
        "{at}: iterations"
    );
    if reference_failed {
        return;
    }

    let sets = reference_sets(dir);
    assert_eq!(
        result.credible_sets.len(),
        sets.len(),
        "{at}: credible sets"
    );
    let k = region.inputs.n_ancestries();
    let snp = reference_snp(dir, k);
    if !sets.is_empty() {
        let ours: HashSet<&str> = region.variants.iter().map(String::as_str).collect();
        let theirs: HashSet<&str> = snp.keys().map(String::as_str).collect();
        assert_eq!(ours, theirs, "{at}: .snp variants");
    }
    for (c, (cs, reference)) in result.credible_sets.iter().zip(&sets).enumerate() {
        let tag = format!("{at} CS{}", c + 1);
        let members: BTreeMap<&str, (f64, f64)> = cs
            .variants
            .iter()
            .zip(&cs.cs_pip)
            .map(|(&j, &pip)| (region.variants[j].as_str(), (pip, result.pip[j])))
            .collect();
        assert_eq!(
            members.keys().copied().collect::<Vec<_>>(),
            reference
                .members
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            "{tag}: membership"
        );
        assert_eq!(cs.variants.len(), reference.length, "{tag}: length");
        assert_eq!(
            region.variants[cs.variants[cs.max_member]], reference.max_pip_snp,
            "{tag}: lead"
        );
        close(
            &format!("{tag} purity"),
            cs.purity,
            reference.purity,
            PROB_TOL,
        );
        close(
            &format!("{tag} max PIP"),
            cs.cs_pip[cs.max_member],
            reference.max_pip,
            PROB_TOL,
        );
        for (vid, (cs_pip, overall)) in &reference.members {
            close(
                &format!("{tag} {vid} CS_PIP"),
                members[vid.as_str()].0,
                *cs_pip,
                PROB_TOL,
            );
            close(
                &format!("{tag} {vid} OVRL_PIP"),
                members[vid.as_str()].1,
                *overall,
                PROB_TOL,
            );
        }
        let posthoc = cs.posthoc.as_deref().unwrap_or(&[]);
        assert_eq!(
            posthoc.len(),
            reference.posthoc.len(),
            "{tag}: post-hoc columns"
        );
        for (a, (&ours, &theirs)) in posthoc.iter().zip(&reference.posthoc).enumerate() {
            close(
                &format!("{tag} post-hoc pop{}", a + 1),
                ours,
                theirs,
                PROB_TOL,
            );
        }
        for (j, vid) in region.variants.iter().enumerate() {
            let row = &snp[vid][c];
            close(&format!("{tag} {vid} alpha"), cs.alpha[j], row[0], PROB_TOL);
            for a in 0..k {
                let tol = LBF_REL_TOL * row[1 + a].abs().max(1.0);
                close(
                    &format!("{tag} {vid} log BF pop{}", a + 1),
                    cs.log_bf[a][j],
                    row[1 + a],
                    tol,
                );
            }
        }
    }
}

#[test]
fn engine_matches_susiex_reference_outputs() {
    let dirs = region_dirs();
    assert!(
        !dirs.is_empty(),
        "no fixtures under {}",
        fixture_root().display()
    );
    for dir in &dirs {
        check_region(dir);
    }
}

#[test]
fn fixtures_cover_the_reference_outcomes() {
    let (mut failed, mut null, mut multi_variant, mut multi_set, mut mult_step) = (0, 0, 0, 0, 0);
    for dir in region_dirs() {
        let expected: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("reference.json")).unwrap()).unwrap();
        if expected["susiex_flags"]["--mult-step"] == "True" {
            mult_step += 1;
        }
        match expected["status"].as_str().unwrap() {
            "FAIL" => failed += 1,
            "NULL" => null += 1,
            _ => {
                let sets = reference_sets(&dir);
                multi_set += usize::from(sets.len() > 1);
                multi_variant += sets.iter().filter(|s| s.length > 1).count();
            }
        }
    }
    assert!(failed > 0, "no non-converged fixture");
    assert!(null > 0, "no fixture without a kept credible set");
    assert!(multi_variant > 0, "no multi-variant credible set");
    assert!(multi_set > 0, "no region with several credible sets");
    assert!(mult_step > 0, "no mult-step fixture");
}
