use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::ParameterReport;

/// Check both directions of the clap-to-report contract. Callers own their
/// renames, intentionally omitted clap ids, and report-only entries.
pub(super) fn assert_alignment(
    command: &clap::Command,
    report: &ParameterReport,
    renamed: &[(&str, &str)],
    allowlist: &[&str],
    documented: &[&str],
    label: &str,
) {
    let report_names: BTreeSet<_> = report.entries().iter().map(|entry| entry.name()).collect();
    let mut missing = Vec::new();
    for arg in command.get_arguments() {
        let id = arg.get_id().as_str();
        if allowlist.contains(&id) {
            continue;
        }
        let report_name = renamed
            .iter()
            .find(|(clap_id, _)| *clap_id == id)
            .map(|(_, report_name)| *report_name)
            .unwrap_or(id);
        if !report_names.contains(report_name) {
            missing.push(format!("{id} -> {report_name}"));
        }
    }
    assert!(
        missing.is_empty(),
        "{label} fields without a report entry: {missing:?}"
    );
    let clap_ids: BTreeSet<_> = command
        .get_arguments()
        .map(|arg| arg.get_id().as_str())
        .collect();
    let orphan: Vec<_> = report_names
        .into_iter()
        .filter(|name| {
            !clap_ids.contains(name)
                && !renamed.iter().any(|(_, report_name)| report_name == name)
                && !documented.contains(name)
        })
        .collect();
    assert!(
        orphan.is_empty(),
        "{label} report names that are not clap fields: {orphan:?}"
    );
}
