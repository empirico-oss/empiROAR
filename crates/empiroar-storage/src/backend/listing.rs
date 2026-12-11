//! Immediate-child names from one delimiter listing page.

pub(super) fn collect_immediate_children(
    result: &object_store::ListResult,
    prefix: &str,
    names: &mut Vec<String>,
) {
    for cp in &result.common_prefixes {
        if let Some(name) = immediate_child_name(cp.as_ref(), prefix) {
            if !names.iter().any(|existing| existing == &name) {
                names.push(name);
            }
        }
    }
    for obj in &result.objects {
        if let Some(name) = immediate_child_name(obj.location.as_ref(), prefix) {
            if !names.iter().any(|existing| existing == &name) {
                names.push(name);
            }
        }
    }
}

/// One path segment after `prefix`, or `None` when `key` is the prefix itself
/// or is nested more than one segment under it.
///
/// `prefix` is the delimiter-bounded directory (`out/`). `out/logs/file` is
/// not an immediate child of `out`; `out/logs` and `out/logs/` are the child
/// `logs`. A nested common prefix kept whole would fail `name == "logs"` and
/// let overwrite delete the root.
pub(super) fn immediate_child_name(key: &str, prefix: &str) -> Option<String> {
    let rest = key.strip_prefix(prefix)?.trim_matches('/');
    if rest.is_empty() || rest.contains('/') {
        return None;
    }
    Some(rest.to_string())
}
