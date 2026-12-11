//! Shared formatting for end-of-run log lines.

/// `label count` for each non-zero entry, comma-joined, in the given order.
/// `None` when every count is zero.
pub(crate) fn join_nonzero<'a>(
    entries: impl IntoIterator<Item = (&'a str, u64)>,
) -> Option<String> {
    let listed: Vec<String> = entries
        .into_iter()
        .filter(|(_, count)| *count > 0)
        .map(|(label, count)| format!("{label} {count}"))
        .collect();
    (!listed.is_empty()).then(|| listed.join(", "))
}

#[cfg(test)]
mod tests {
    use super::join_nonzero;

    #[test]
    fn zero_entries_are_left_out_and_order_is_kept() {
        assert_eq!(
            join_nonzero([("b", 2), ("a", 0), ("c", 1)]).as_deref(),
            Some("b 2, c 1")
        );
        assert_eq!(join_nonzero([("a", 0)]), None);
    }
}
