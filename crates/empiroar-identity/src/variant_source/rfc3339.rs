//! RFC 3339 timestamps as comparable instants.
//!
//! Envelopes and claim markers are ordered by time, not by string: `chrono`'s
//! `to_rfc3339` varies the fraction width and writers may differ in offset
//! spelling (`Z`, `+00:00`). The crate has no `chrono` dependency, and this
//! needs only the one fixed grammar.

/// Seconds since the Unix epoch, then nanoseconds.
pub(super) type Instant = (i64, u32);

/// `None` for anything that is not a real RFC 3339 date-time: impossible
/// calendar dates (`02-30`), out-of-range clock fields, or offsets beyond
/// `±23:59`. Second 60 is accepted, as RFC 3339 allows a leap second.
pub(super) fn parse(text: &str) -> Option<Instant> {
    let bytes = text.trim().as_bytes();
    let digits = |range: std::ops::Range<usize>| -> Option<i64> {
        let field = bytes.get(range)?;
        field
            .iter()
            .all(u8::is_ascii_digit)
            .then(|| field.iter().fold(0i64, |n, d| n * 10 + i64::from(d - b'0')))
    };
    let separator = |at: usize, allowed: &[u8]| bytes.get(at).is_some_and(|b| allowed.contains(b));
    if !(separator(4, b"-")
        && separator(7, b"-")
        && separator(10, b"Tt ")
        && separator(13, b":")
        && separator(16, b":"))
    {
        return None;
    }
    let (year, month, day) = (digits(0..4)?, digits(5..7)?, digits(8..10)?);
    let (hour, minute, second) = (digits(11..13)?, digits(14..16)?, digits(17..19)?);
    if !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let mut at = 19;
    let mut nanos = 0u32;
    if bytes.get(at) == Some(&b'.') {
        at += 1;
        let start = at;
        while bytes.get(at).is_some_and(u8::is_ascii_digit) {
            if at - start < 9 {
                nanos = nanos * 10 + u32::from(bytes[at] - b'0');
            }
            at += 1;
        }
        if at == start {
            return None;
        }
        for _ in (at - start)..9 {
            nanos *= 10;
        }
    }
    let offset_seconds = match bytes.get(at)? {
        b'Z' | b'z' if at + 1 == bytes.len() => 0,
        sign @ (b'+' | b'-') if at + 6 == bytes.len() && bytes[at + 3] == b':' => {
            let (hours, minutes) = (digits(at + 1..at + 3)?, digits(at + 4..at + 6)?);
            if hours > 23 || minutes > 59 {
                return None;
            }
            let magnitude = hours * 3600 + minutes * 60;
            if *sign == b'+' {
                magnitude
            } else {
                -magnitude
            }
        }
        _ => return None,
    };
    let days = days_from_civil(year, month, day);
    let seconds = days * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds;
    Some((seconds, nanos))
}

/// `instant` plus `seconds`; `None` when `seconds` is negative, not finite,
/// or carries the instant past `i64` seconds.
pub(super) fn add_seconds(instant: Instant, seconds: f64) -> Option<Instant> {
    // 2^63 is exact in f64; anything below it truncates to an in-range i64.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if !(0.0..LIMIT).contains(&seconds) {
        return None;
    }
    let whole = seconds.trunc();
    let nanos = u64::from(instant.1) + ((seconds - whole) * 1e9) as u64;
    let carried = instant
        .0
        .checked_add(whole as i64)?
        .checked_add((nanos / 1_000_000_000) as i64)?;
    Some((carried, (nanos % 1_000_000_000) as u32))
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month_from_march = (month + 9) % 12;
    let day_of_year = (153 * month_from_march + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instants_compare_across_offsets_and_fraction_widths() {
        let zulu = parse("2026-01-01T00:00:00Z").unwrap();
        assert_eq!(parse("2026-01-01T00:00:00+00:00"), Some(zulu));
        assert_eq!(parse("2026-01-01T03:00:00+03:00"), Some(zulu));
        assert_eq!(parse("2025-12-31T19:00:00-05:00"), Some(zulu));
        assert!(parse("2026-01-01T00:00:00.5Z") > parse("2026-01-01T00:00:00.123456789Z"));
        assert_eq!(
            parse("2026-01-01T00:00:00.25+00:00"),
            Some((zulu.0, 250_000_000))
        );
        assert_eq!(parse("1970-01-01T00:00:00Z"), Some((0, 0)));
        assert_eq!(parse("2000-03-01T00:00:00Z"), Some((951_868_800, 0)));
    }

    #[test]
    fn calendar_boundaries_follow_month_lengths_and_leap_years() {
        for valid in [
            "2024-02-29T00:00:00Z",
            "2000-02-29T00:00:00Z",
            "2026-01-31T00:00:00Z",
            "2026-04-30T00:00:00Z",
            "2026-12-31T23:59:59Z",
            "2026-06-30T23:59:60Z",
        ] {
            assert!(parse(valid).is_some(), "{valid}");
        }
        for invalid in [
            "2026-02-29T00:00:00Z",
            "1900-02-29T00:00:00Z",
            "2026-02-31T00:00:00Z",
            "2026-04-31T00:00:00Z",
            "2026-00-10T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-01-00T00:00:00Z",
            "2026-01-32T00:00:00Z",
        ] {
            assert_eq!(parse(invalid), None, "{invalid}");
        }
        assert_eq!(
            parse("2024-03-01T00:00:00Z").unwrap().0 - parse("2024-02-29T00:00:00Z").unwrap().0,
            86_400
        );
    }

    #[test]
    fn clock_and_offset_fields_are_range_checked() {
        for valid in [
            "2026-01-01T23:59:59+23:59",
            "2026-01-01T00:00:00-23:59",
            "2026-01-01T00:00:00.000000000Z",
        ] {
            assert!(parse(valid).is_some(), "{valid}");
        }
        for invalid in [
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:60:00Z",
            "2026-01-01T00:00:61Z",
            "2026-01-01T00:00:00+24:00",
            "2026-01-01T00:00:00+99:99",
            "2026-01-01T00:00:00+05:60",
            "2026-01-01T00:00:00-24:00",
        ] {
            assert_eq!(parse(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn malformed_shapes_are_rejected() {
        for bad in [
            "",
            "2026-01-01",
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00.Z",
            "2026-01-01T00:00:00+0100",
            "2026-01-01T00:00:00Zjunk",
            "+026-01-01T00:00:00Z",
            "yesterday",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn adding_seconds_carries_nanoseconds() {
        assert_eq!(
            add_seconds((10, 900_000_000), 1.25),
            Some((12, 150_000_000))
        );
        assert_eq!(add_seconds((10, 0), 0.0), Some((10, 0)));
        assert_eq!(add_seconds((10, 0), -0.0), Some((10, 0)));
    }

    #[test]
    fn adding_seconds_rejects_invalid_and_overflowing_durations() {
        for bad in [
            -1.0,
            -f64::MIN_POSITIVE,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(add_seconds((10, 0), bad), None, "{bad}");
        }
        for huge in [1e300, 9_223_372_036_854_775_808.0, f64::MAX] {
            assert_eq!(add_seconds((0, 0), huge), None, "{huge}");
        }
        assert_eq!(
            add_seconds((i64::MAX - 10, 0), 11.0),
            None,
            "start plus duration overflows"
        );
        assert_eq!(add_seconds((i64::MAX - 10, 0), 10.0), Some((i64::MAX, 0)));
        assert_eq!(
            add_seconds((i64::MAX, 999_999_999), 0.5),
            None,
            "the nanosecond carry overflows"
        );
        assert_eq!(
            add_seconds((0, 0), 9.2e18),
            Some((9_200_000_000_000_000_000, 0))
        );
    }
}
