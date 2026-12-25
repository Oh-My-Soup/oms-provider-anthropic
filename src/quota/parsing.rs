//! Header, JSON payload, currency, and RFC 3339 / Unix timestamp parsing helpers
//! backing [`super::AnthropicQuotaFetcher`].

use std::collections::BTreeMap;

use serde_json::Value;

use super::{
    DEFAULT_QUOTA_WARNING_THRESHOLD, MAX_QUOTA_LIMITS, QuotaLimit, QuotaStatus, QuotaUnit,
    QuotaWindow,
};
use crate::slow_mode::find_header_case_insensitive;

#[derive(Debug, Clone, Copy)]
pub(super) struct ParsedPercentBucket {
    pub(super) utilization_percent: Option<f64>,
    pub(super) resets_at_unix_ms: Option<u64>,
}

pub(super) struct ParsedApiLimitEntry {
    pub(super) kind: String,
    pub(super) bucket: ParsedPercentBucket,
    pub(super) display_name: Option<String>,
}

pub(super) fn parse_counter_header_bucket(
    headers: &BTreeMap<String, String>,
    prefix: &str,
    id: &str,
    window_id: &str,
    label: &str,
    unit: QuotaUnit,
) -> Option<QuotaLimit> {
    let limit_u64 = parse_u64_header(headers, &format!("{prefix}-limit"));
    let remaining_u64 = parse_u64_header(headers, &format!("{prefix}-remaining"));
    let resets_at_unix_ms = find_header_case_insensitive(headers, &format!("{prefix}-reset"))
        .and_then(parse_timestamp_unix_ms);

    if limit_u64.is_none() && remaining_u64.is_none() && resets_at_unix_ms.is_none() {
        return None;
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "rate-limit counts fit cleanly in IEEE-754 double precision for display ratios"
    )]
    let limit = limit_u64.map(|value| value as f64);
    #[expect(
        clippy::cast_precision_loss,
        reason = "rate-limit counts fit cleanly in IEEE-754 double precision for display ratios"
    )]
    let remaining = remaining_u64.map(|value| value as f64);

    let used = match (limit_u64, remaining_u64) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "rate-limit counts fit cleanly in IEEE-754 double precision"
        )]
        (Some(lim), Some(rem)) => Some(lim.saturating_sub(rem) as f64),
        _ => None,
    };

    let (used_fraction, remaining_fraction) = match (limit, remaining) {
        (Some(lim), Some(rem)) if lim > 0.0 => {
            let rem_frac = (rem / lim).clamp(0.0, 1.0);
            let used_frac = (1.0 - rem_frac).clamp(0.0, 1.0);
            (Some(used_frac), Some(rem_frac))
        }
        (Some(lim), Some(rem)) if lim == 0.0 && rem == 0.0 => (Some(1.0), Some(0.0)),
        _ => (None, None),
    };

    let status = QuotaStatus::from_used_fraction(used_fraction, DEFAULT_QUOTA_WARNING_THRESHOLD);

    Some(QuotaLimit {
        id: id.to_owned(),
        label: label.to_owned(),
        unit,
        used,
        limit,
        remaining,
        used_fraction,
        remaining_fraction,
        status,
        shared: true,
        tier: None,
        window: Some(QuotaWindow {
            id: window_id.to_owned(),
            label: label.to_owned(),
            duration_ms: None,
            resets_at_unix_ms,
        }),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "private builder consolidating unified window parameters cleanly"
)]
pub(super) fn parse_unified_header_bucket(
    headers: &BTreeMap<String, String>,
    window_key: &str,
    id: &str,
    label: &str,
    window_label: &str,
    duration_ms: u64,
    shared: bool,
    tier: Option<&str>,
) -> Option<QuotaLimit> {
    let prefix = format!("anthropic-ratelimit-unified-{window_key}-");
    let utilization_fraction = parse_f64_header(headers, &format!("{prefix}utilization"));
    let reset_sec = parse_f64_header(headers, &format!("{prefix}reset"))
        .filter(|value| *value > 0.0)
        .and_then(|value| {
            let millis = (value * 1_000.0).round();
            if !millis.is_finite() || millis <= 0.0 {
                return None;
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss,
                reason = "bounded finite positive epoch ms before clamping to u64"
            )]
            Some(if millis >= (u64::MAX as f64) {
                u64::MAX
            } else {
                millis as u64
            })
        });

    let bucket = ParsedPercentBucket {
        utilization_percent: utilization_fraction.map(|frac| frac * 100.0),
        resets_at_unix_ms: reset_sec,
    };
    build_percent_quota_limit(
        id,
        label,
        window_key,
        window_label,
        duration_ms,
        Some(bucket),
        shared,
        tier,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "private builder unifying header and usage-endpoint percent buckets"
)]
pub(super) fn build_percent_quota_limit(
    id: &str,
    label: &str,
    window_id: &str,
    window_label: &str,
    duration_ms: u64,
    bucket: Option<ParsedPercentBucket>,
    shared: bool,
    tier: Option<&str>,
) -> Option<QuotaLimit> {
    let bucket = bucket?;
    let used_percent = bucket
        .utilization_percent
        .filter(|value| value.is_finite() && *value >= 0.0)?;
    let clamped_percent = used_percent.clamp(0.0, 100.0);
    let used_fraction = clamped_percent / 100.0;
    let remaining_fraction = (1.0 - used_fraction).max(0.0);
    let remaining_percent = (100.0 - clamped_percent).max(0.0);
    let status =
        QuotaStatus::from_used_fraction(Some(used_fraction), DEFAULT_QUOTA_WARNING_THRESHOLD);

    Some(QuotaLimit {
        id: id.to_owned(),
        label: label.to_owned(),
        unit: QuotaUnit::Percent,
        used: Some(clamped_percent),
        limit: Some(100.0),
        remaining: Some(remaining_percent),
        used_fraction: Some(used_fraction),
        remaining_fraction: Some(remaining_fraction),
        status,
        shared,
        tier: tier.map(ToOwned::to_owned),
        window: Some(QuotaWindow {
            id: window_id.to_owned(),
            label: window_label.to_owned(),
            duration_ms: Some(duration_ms),
            resets_at_unix_ms: bucket.resets_at_unix_ms,
        }),
    })
}

pub(super) fn parse_json_bucket(value: Option<&Value>) -> Option<ParsedPercentBucket> {
    let obj = value?.as_object()?;
    let utilization_percent = obj.get("utilization").and_then(json_to_non_negative_f64);
    let resets_at_unix_ms = obj
        .get("resets_at")
        .and_then(Value::as_str)
        .and_then(parse_timestamp_unix_ms);
    if utilization_percent.is_none() && resets_at_unix_ms.is_none() {
        return None;
    }
    Some(ParsedPercentBucket {
        utilization_percent,
        resets_at_unix_ms,
    })
}

pub(super) fn parse_api_limit_entries(value: Option<&Value>) -> Vec<ParsedApiLimitEntry> {
    let Some(arr) = value.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for raw_entry in arr.iter().take(MAX_QUOTA_LIMITS) {
        let Some(obj) = raw_entry.as_object() else {
            continue;
        };
        let Some(kind) = obj.get("kind").and_then(Value::as_str) else {
            continue;
        };
        let utilization_percent = obj.get("percent").and_then(json_to_non_negative_f64);
        let resets_at_unix_ms = obj
            .get("resets_at")
            .and_then(Value::as_str)
            .and_then(parse_timestamp_unix_ms);
        if utilization_percent.is_none() && resets_at_unix_ms.is_none() {
            continue;
        }
        let display_name = raw_entry
            .pointer("/scope/model/display_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(ToOwned::to_owned);
        entries.push(ParsedApiLimitEntry {
            kind: kind.to_owned(),
            bucket: ParsedPercentBucket {
                utilization_percent,
                resets_at_unix_ms,
            },
            display_name,
        });
    }
    entries
}

pub(super) fn parse_extra_usage_limit(obj: &serde_json::Map<String, Value>) -> Option<QuotaLimit> {
    let parsed = match obj.get("spend") {
        Some(spend) if !spend.is_null() => parse_spend_usd(spend),
        _ => obj.get("extra_usage").and_then(parse_legacy_extra_usd),
    }?;

    let (used, limit) = parsed;
    let (remaining, used_fraction, remaining_fraction, status) = match limit {
        Some(cap) if cap > 0.0 => {
            let rem = (cap - used).max(0.0);
            let used_frac = used / cap;
            let rem_frac = (rem / cap).clamp(0.0, 1.0);
            let status = if used >= cap {
                QuotaStatus::Exhausted
            } else {
                QuotaStatus::from_used_fraction(Some(used_frac), DEFAULT_QUOTA_WARNING_THRESHOLD)
            };
            (Some(rem), Some(used_frac), Some(rem_frac), status)
        }
        None => (None, None, None, QuotaStatus::Unknown),
        Some(_) => return None,
    };

    Some(QuotaLimit {
        id: "anthropic:extra".to_owned(),
        label: "Claude Extra Usage".to_owned(),
        unit: QuotaUnit::Usd,
        used: Some(used),
        limit,
        remaining,
        used_fraction,
        remaining_fraction,
        status,
        shared: false,
        tier: None,
        window: Some(QuotaWindow {
            id: "extra".to_owned(),
            label: "Extra Usage".to_owned(),
            duration_ms: None,
            resets_at_unix_ms: None,
        }),
    })
}

fn parse_spend_usd(value: &Value) -> Option<(f64, Option<f64>)> {
    let obj = value.as_object()?;
    if obj.get("enabled").and_then(Value::as_bool) != Some(true) || !obj.contains_key("limit") {
        return None;
    }
    let used_obj = obj.get("used")?.as_object()?;
    let used = parse_minor_usd(
        used_obj.get("amount_minor"),
        used_obj.get("exponent"),
        used_obj.get("currency"),
        true,
    )?;
    match obj.get("limit") {
        Some(Value::Null) => Some((used, None)),
        Some(limit_val) => {
            let lim_obj = limit_val.as_object()?;
            let limit = parse_minor_usd(
                lim_obj.get("amount_minor"),
                lim_obj.get("exponent"),
                lim_obj.get("currency"),
                true,
            )?;
            (limit > 0.0).then_some((used, Some(limit)))
        }
        None => None,
    }
}

fn parse_legacy_extra_usd(value: &Value) -> Option<(f64, Option<f64>)> {
    let obj = value.as_object()?;
    if obj.get("is_enabled").and_then(Value::as_bool) != Some(true)
        || !obj.contains_key("monthly_limit")
    {
        return None;
    }
    let default_exp = Value::from(2u64);
    let exponent = obj.get("decimal_places").unwrap_or(&default_exp);
    let currency = obj.get("currency");
    let used = parse_minor_usd(obj.get("used_credits"), Some(exponent), currency, false)?;
    match obj.get("monthly_limit") {
        None | Some(Value::Null) => Some((used, None)),
        Some(limit_val) => {
            let limit = parse_minor_usd(Some(limit_val), Some(exponent), currency, false)?;
            (limit > 0.0).then_some((used, Some(limit)))
        }
    }
}

fn parse_minor_usd(
    amount_minor: Option<&Value>,
    exponent: Option<&Value>,
    currency: Option<&Value>,
    currency_required: bool,
) -> Option<f64> {
    let minor = amount_minor?.as_u64()?;
    let exp = u32::try_from(exponent?.as_u64()?).ok()?;
    if exp > 12 {
        return None;
    }
    match currency {
        None if currency_required => return None,
        None => {}
        Some(val) => {
            let code = val.as_str()?;
            if !code.eq_ignore_ascii_case("USD") {
                return None;
            }
        }
    }
    let divisor = 10f64.powi(i32::try_from(exp).ok()?);
    #[expect(
        clippy::cast_precision_loss,
        reason = "minor currency amounts fit cleanly in IEEE-754 f64"
    )]
    let dollars = (minor as f64) / divisor;
    dollars.is_finite().then_some(dollars)
}

pub(super) fn parse_inactive_shared_gates(obj: &serde_json::Map<String, Value>) -> Vec<String> {
    let Some(listed) = obj.get("limits").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut inactive = Vec::new();
    for (window_id, field, kind) in [
        ("5h", "five_hour", "session"),
        ("7d", "seven_day", "weekly_all"),
    ] {
        let is_explicit_null = matches!(obj.get(field), Some(Value::Null));
        let listed_present = listed
            .iter()
            .any(|entry| entry.get("kind").and_then(Value::as_str) == Some(kind));
        if is_explicit_null && !listed_present {
            inactive.push(window_id.to_owned());
        }
    }
    inactive
}

pub(super) fn parse_retry_after_header_ms(headers: &BTreeMap<String, String>) -> Option<u64> {
    if let Some(ms) = parse_u64_header(headers, "retry-after-ms") {
        return Some(ms);
    }
    let seconds = parse_f64_header(headers, "retry-after")?;
    let millis = (seconds * 1_000.0).round();
    if !millis.is_finite() || millis < 0.0 {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "bounded non-negative retry-after millis before clamping to u64"
    )]
    Some(if millis >= (u64::MAX as f64) {
        u64::MAX
    } else {
        millis as u64
    })
}

pub(super) fn slugify_ascii(input: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in input.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    slug
}

fn parse_u64_header(headers: &BTreeMap<String, String>, name: &str) -> Option<u64> {
    let trimmed = find_header_case_insensitive(headers, name)?.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn parse_ascii_digits_u32(slice: &str) -> Option<u32> {
    if slice.is_empty() || !slice.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    slice.parse::<u32>().ok()
}

fn parse_f64_header(headers: &BTreeMap<String, String>, name: &str) -> Option<f64> {
    let value: f64 = find_header_case_insensitive(headers, name)?
        .trim()
        .parse()
        .ok()?;
    (value.is_finite() && value >= 0.0).then_some(value)
}

fn json_to_non_negative_f64(value: &Value) -> Option<f64> {
    let parsed = match value {
        Value::Number(num) => num.as_f64()?,
        Value::String(text) => text.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    (parsed.is_finite() && parsed >= 0.0).then_some(parsed)
}

/// Parse an RFC 3339 / ISO-8601 UTC/offset timestamp OR a positive Unix epoch timestamp
/// (seconds or milliseconds) into Unix epoch milliseconds using checked arithmetic (`CS-36`).
pub(super) fn parse_timestamp_unix_ms(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        let epoch = trimmed.parse::<u64>().ok()?;
        if epoch == 0 {
            return None;
        }
        return if epoch < 1_000_000_000_000 {
            epoch.checked_mul(1_000)
        } else {
            Some(epoch)
        };
    }

    parse_rfc3339_unix_ms(trimmed)
}

fn parse_rfc3339_unix_ms(input: &str) -> Option<u64> {
    let bytes = input.as_bytes();
    if bytes.len() < 20 {
        return None;
    }
    if bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return None;
    }
    if !matches!(bytes.get(10), Some(b'T' | b't' | b' ')) {
        return None;
    }
    if bytes.get(13) != Some(&b':') || bytes.get(16) != Some(&b':') {
        return None;
    }

    let year = i64::from(parse_ascii_digits_u32(input.get(0..4)?)?);
    let month = parse_ascii_digits_u32(input.get(5..7)?)?;
    let day = parse_ascii_digits_u32(input.get(8..10)?)?;
    let hour = parse_ascii_digits_u32(input.get(11..13)?)?;
    let minute = parse_ascii_digits_u32(input.get(14..16)?)?;
    let second = parse_ascii_digits_u32(input.get(17..19)?)?;

    if !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day == 0 || day > max_day {
        return None;
    }

    let mut rest = input.get(19..)?;
    let mut millis: u64 = 0;

    if let Some(after_dot) = rest.strip_prefix('.') {
        let digit_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if digit_len == 0 {
            return None;
        }
        let frac_str = after_dot.get(..digit_len)?;
        let mut scale: u64 = 100;
        for byte in frac_str.bytes().take(3) {
            let digit = u64::from(byte.saturating_sub(b'0'));
            millis = millis.saturating_add(digit.saturating_mul(scale));
            scale /= 10;
        }
        rest = after_dot.get(digit_len..)?;
    }

    let offset_seconds: i64 = if rest.eq_ignore_ascii_case("Z") {
        0
    } else if rest.len() == 6 {
        let sign: i64 = match rest.as_bytes().first() {
            Some(b'+') => 1,
            Some(b'-') => -1,
            _ => return None,
        };
        if rest.as_bytes().get(3) != Some(&b':') {
            return None;
        }
        let off_hour = parse_ascii_digits_u32(rest.get(1..3)?)?;
        let off_min = parse_ascii_digits_u32(rest.get(4..6)?)?;
        if off_hour > 23 || off_min > 59 {
            return None;
        }
        sign.checked_mul(
            i64::from(off_hour)
                .checked_mul(3_600)?
                .checked_add(i64::from(off_min).checked_mul(60)?)?,
        )?
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day)?;
    let day_seconds = days.checked_mul(86_400)?;
    let time_seconds = i64::from(hour)
        .checked_mul(3_600)?
        .checked_add(i64::from(minute).checked_mul(60)?)?
        .checked_add(i64::from(second))?;
    let utc_seconds = day_seconds
        .checked_add(time_seconds)?
        .checked_sub(offset_seconds)?;
    if utc_seconds < 0 {
        return None;
    }
    let utc_sec_u64 = u64::try_from(utc_seconds).ok()?;
    utc_sec_u64.checked_mul(1_000)?.checked_add(millis)
}

const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    let adjusted_year = if month <= 2 {
        year.checked_sub(1)?
    } else {
        year
    };
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year.rem_euclid(400);
    let adjusted_month = i64::from(if month > 2 { month - 3 } else { month + 9 });
    let day_of_year = (153i64.checked_mul(adjusted_month)?.checked_add(2)? / 5)
        .checked_add(i64::from(day))?
        .checked_sub(1)?;
    let day_of_era = year_of_era
        .checked_mul(365)?
        .checked_add(year_of_era / 4)?
        .checked_sub(year_of_era / 100)?
        .checked_add(day_of_year)?;
    era.checked_mul(146_097)?
        .checked_add(day_of_era)?
        .checked_sub(719_468)
}

#[cfg(test)]
mod tests {
    use super::parse_timestamp_unix_ms;

    #[test]
    fn rfc3339_timestamp_parser_handles_utc_offsets_leap_years_and_invalid_dates() {
        assert_eq!(parse_timestamp_unix_ms("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_timestamp_unix_ms("2024-02-29T12:30:45.500Z"),
            Some(1_709_209_845_500)
        );
        assert_eq!(
            parse_timestamp_unix_ms("2024-02-29T12:30:45.5Z"),
            Some(1_709_209_845_500)
        );
        assert_eq!(
            parse_timestamp_unix_ms("2024-02-29T14:30:45.50+02:00"),
            Some(1_709_209_845_500)
        );
        assert_eq!(
            parse_timestamp_unix_ms("1780405800"),
            Some(1_780_405_800_000)
        );
        assert_eq!(
            parse_timestamp_unix_ms("1780405800123"),
            Some(1_780_405_800_123)
        );
        assert_eq!(parse_timestamp_unix_ms("2025-02-29T00:00:00Z"), None);
        assert_eq!(parse_timestamp_unix_ms("2025-13-01T00:00:00Z"), None);
        assert_eq!(parse_timestamp_unix_ms("not-a-timestamp"), None);
    }

    #[test]
    fn rfc3339_timestamp_parser_rejects_signed_or_non_digit_fields_and_supports_negative_offsets() {
        for malformed in [
            "2024-02-29T12:30:45+-1:-5",
            "2024-02-29T12:30:45++1:+5",
            "2024-02-29T12:30:45+01:-5",
            "2024-02-29T12:30:45+01:+5",
            "2024-02-29T12:30:45-01:-5",
            "2024-+2-+9T+1:+2:+3Z",
            "+202-02-29T12:30:45Z",
            "-202-02-29T12:30:45Z",
            "2024-02-29T+1:30:45Z",
            "2024-02-29T12:+3:45Z",
            "2024-02-29T12:30:+5Z",
            "2024-02-29T12:30:45.+5Z",
            "2024-02-29T12:30:45.Z",
            "2024-02-29T12:30:45+24:00",
            "2024-02-29T12:30:45+00:60",
            "+1780405800",
            "-1780405800",
        ] {
            assert_eq!(
                parse_timestamp_unix_ms(malformed),
                None,
                "malformed timestamp must fail closed: {malformed}"
            );
        }

        assert_eq!(
            parse_timestamp_unix_ms("2024-02-29T07:00:45-05:30"),
            Some(1_709_209_845_000)
        );
        assert_eq!(
            parse_timestamp_unix_ms("2024-02-29 12:30:45z"),
            Some(1_709_209_845_000)
        );
    }
}
