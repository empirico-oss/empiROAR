// --- parse_chromosomes_from_opt (pure helper) ------------------------------

#[test]
fn parse_chromosomes_none_yields_empty_vec() {
    assert_eq!(
        parse_chromosomes_from_opt(None).expect("ok"),
        Vec::<String>::new()
    );
}

#[test]
fn parse_chromosomes_trims_and_drops_blank_fields() {
    // Leading/trailing spaces are trimmed; the empty field between the two
    // commas is filtered out entirely.
    assert_eq!(
        parse_chromosomes_from_opt(Some("chr1, chr2 ,,chr3".to_string())).expect("ok"),
        vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()]
    );
}

#[test]
fn parse_chromosomes_empty_string_yields_empty_vec() {
    assert_eq!(
        parse_chromosomes_from_opt(Some(String::new())).expect("ok"),
        Vec::<String>::new()
    );
}

#[test]
fn parse_chromosomes_canonicalizes_each_spelling() {
    assert_eq!(
        parse_chromosomes_from_opt(Some("21, chr1,X,1".to_string())).expect("ok"),
        vec!["chr21".to_string(), "chr1".to_string(), "chrX".to_string()]
    );
}

#[test]
fn parse_chromosomes_rejects_an_unrecognised_token() {
    let err = parse_chromosomes_from_opt(Some("chr1,chrUn".to_string())).unwrap_err();
    assert!(err.to_string().contains("'chrUn'"), "{err}");
}

