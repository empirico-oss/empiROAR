// ============================================================================
// SAMPLE FILTERING TESTS
// ============================================================================

#[test]
fn test_filter_samples_preserving_order_include_only() {
    let source = vec![
        "sample_a".to_string(),
        "sample_b".to_string(),
        "sample_c".to_string(),
        "sample_d".to_string(),
        "sample_e".to_string(),
    ];

    let include: HashSet<String> = vec!["sample_c", "sample_a", "sample_e"]
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let result =
        VariantFilterRunner::filter_samples_preserving_order(&source, Some(&include), None);

    // Should preserve source order, not include file order
    assert_eq!(result, vec!["sample_a", "sample_c", "sample_e"]);
}

#[test]
fn test_filter_samples_preserving_order_exclude_only() {
    let source = vec![
        "sample_a".to_string(),
        "sample_b".to_string(),
        "sample_c".to_string(),
        "sample_d".to_string(),
        "sample_e".to_string(),
    ];

    let exclude: HashSet<String> = vec!["sample_b", "sample_d"]
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let result =
        VariantFilterRunner::filter_samples_preserving_order(&source, None, Some(&exclude));

    assert_eq!(result, vec!["sample_a", "sample_c", "sample_e"]);
}

#[test]
fn test_filter_samples_preserving_order_include_then_exclude() {
    let source = vec![
        "sample_a".to_string(),
        "sample_b".to_string(),
        "sample_c".to_string(),
        "sample_d".to_string(),
        "sample_e".to_string(),
    ];

    let include: HashSet<String> = vec!["sample_a", "sample_b", "sample_c", "sample_d"]
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let exclude: HashSet<String> = vec!["sample_b"]
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let result = VariantFilterRunner::filter_samples_preserving_order(
        &source,
        Some(&include),
        Some(&exclude),
    );

    assert_eq!(result, vec!["sample_a", "sample_c", "sample_d"]);
}

#[test]
fn test_filter_samples_no_filters() {
    let source = vec![
        "sample_a".to_string(),
        "sample_b".to_string(),
        "sample_c".to_string(),
    ];

    let result = VariantFilterRunner::filter_samples_preserving_order(&source, None, None);

    assert_eq!(result, source);
}

#[test]
fn test_filter_samples_include_not_in_source() {
    let source = vec!["sample_a".to_string(), "sample_b".to_string()];

    let include: HashSet<String> = vec!["sample_a", "sample_x", "sample_y"]
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let result =
        VariantFilterRunner::filter_samples_preserving_order(&source, Some(&include), None);

    // Only sample_a is in both source and include
    assert_eq!(result, vec!["sample_a"]);
}

/// The interim call-site budget: every fixture path in this file is local,
/// so it is never consulted and no runtime is built.
#[test]
fn test_load_sample_ids_from_file() {
    let temp_dir = TempDir::new().unwrap();
    let file_path = temp_dir.path().join("samples.txt");

    let mut file = File::create(&file_path).unwrap();
    writeln!(file, "sample_1").unwrap();
    writeln!(file, "sample_2").unwrap();
    writeln!(file, "# This is a comment").unwrap();
    writeln!(file).unwrap(); // Empty line
    writeln!(file, "  sample_3  ").unwrap(); // With whitespace
    writeln!(file, "sample_4").unwrap();

    let sample_ids =
        VariantFilterRunner::load_sample_ids_from_file(file_path.to_str().unwrap()).unwrap();

    assert_eq!(sample_ids.len(), 4);
    assert!(sample_ids.contains("sample_1"));
    assert!(sample_ids.contains("sample_2"));
    assert!(sample_ids.contains("sample_3"));
    assert!(sample_ids.contains("sample_4"));
    // Comments and empty lines should be ignored
}

#[test]
fn test_load_sample_ids_missing_file() {
    let result = VariantFilterRunner::load_sample_ids_from_file("/nonexistent/path.txt");
    assert!(result.is_err());
}

#[test]
fn test_load_sample_ids_empty_file() {
    let temp_dir = TempDir::new().unwrap();
    let file_path = temp_dir.path().join("empty.txt");

    // Create empty file
    File::create(&file_path).unwrap();

    let result = VariantFilterRunner::load_sample_ids_from_file(file_path.to_str().unwrap());
    assert!(result.is_err(), "Should error on empty file");
}

#[test]
fn test_load_sample_ids_invalid_utf8_reports_path_and_encoding() {
    // Cohort-defining input must fail loudly on bad bytes rather than silently
    // truncating the sample set. The reader is `read_text_file` plus
    // `fs::read_to_string`: the error names the path and the byte error. It
    // does not cite a line number.
    let temp_dir = TempDir::new().unwrap();
    let file_path = temp_dir.path().join("bad_utf8.txt");

    // Lines 1-2 valid; line 3 contains an invalid UTF-8 continuation byte.
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(b"sample_1\n");
    bytes.extend_from_slice(b"sample_2\n");
    bytes.extend_from_slice(&[b's', b'a', 0xFF, b'm', b'\n']);
    bytes.extend_from_slice(b"sample_4\n");
    std::fs::write(&file_path, &bytes).unwrap();

    let path_str = file_path.to_str().unwrap();
    let err = VariantFilterRunner::load_sample_ids_from_file(path_str)
        .expect_err("invalid UTF-8 must surface as Err, not silent truncation");
    let msg = err.to_string();
    assert!(
        msg.contains(path_str),
        "error must cite the file path; got: {msg}"
    );
    assert!(
        msg.to_ascii_lowercase().contains("utf"),
        "error must name the encoding failure; got: {msg}"
    );
}

