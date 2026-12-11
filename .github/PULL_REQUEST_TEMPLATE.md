## Summary

<!-- What does this change do, and why? -->

## Testing

<!-- How did you verify this change? Include commands run and their results. -->

## Checklist

- [ ] `cargo fmt --check` passes
- [ ] `cargo clippy` passes
- [ ] `cargo test` passes
- [ ] `just py-format` has been run and any formatting fixes committed
- [ ] `just py-test` passes
- [ ] `cargo xtask codegen --check` passes (if CLI args changed)
- [ ] Result schemas and their Python dataclasses are aligned (if a result schema changed)
- [ ] No credentials, private data, or internal identifiers are included
- [ ] Any test data or reproduction is synthetic; no personal data, including real genetic, health, or individual-level data, is included (see CONTRIBUTING.md)
- [ ] Every commit is signed off (`git commit -s`) under the Developer Certificate of Origin
