//! Strict HTTP(S) endpoint URL validation and pre-validation userinfo sanitization
//! (`RFC-0001 R19`, `CS-34`).

use std::net::Ipv6Addr;

use crate::error::AnthropicError;

/// Validated components of an HTTP(S) endpoint URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParsedEndpointUrl<'a> {
    /// Scheme + `"://"` + authority (host + optional `:port`), free of embedded userinfo.
    pub(crate) origin: &'a str,
    /// Path component (`""` or starting with `'/'`), free of traversal and fragments.
    pub(crate) path: &'a str,
}

/// Strictly validate an HTTP(S) endpoint URL without silent WHATWG normalization.
///
/// Rejects:
/// - empty or whitespace-only inputs,
/// - any ASCII control character (`< 0x20` or `0x7F`) or whitespace anywhere in the input,
/// - any scheme other than explicit `https://` or `http://`,
/// - backslashes (`\`) and URL fragments (`#`),
/// - missing/empty host, invalid host/IPv6 literal, invalid port, or embedded userinfo (`@`),
/// - path traversal (`..`, `.` segments, or percent-encoded `.`, `/`, `\`, or control bytes).
///
/// Preserves valid `?query` parameters on endpoint URLs and never echoes the raw URL in error
/// messages because it may contain embedded credentials (`R19`).
pub(crate) fn validate_endpoint_url<'a>(
    raw: &'a str,
    field_name: &str,
) -> Result<ParsedEndpointUrl<'a>, AnthropicError> {
    if raw.trim().is_empty() {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not be empty"
        )));
    }
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) || raw.chars().any(char::is_whitespace) {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain control characters or whitespace"
        )));
    }

    let scheme_len = if raw.starts_with("https://") {
        "https://".len()
    } else if raw.starts_with("http://") {
        "http://".len()
    } else {
        // The URL is not shown, because it can contain a password or a key.
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must start with https:// or http://"
        )));
    };

    if raw.contains('\\') {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain backslashes"
        )));
    }
    if raw.contains('#') {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain a URL fragment"
        )));
    }

    let after_scheme = raw.get(scheme_len..).unwrap_or_default();
    let (authority, path_and_query) = match after_scheme.find(['/', '?']) {
        Some(offset) => (
            after_scheme.get(..offset).unwrap_or_default(),
            after_scheme.get(offset..).unwrap_or_default(),
        ),
        None => (after_scheme, ""),
    };

    validate_authority(authority, field_name)?;

    let (path, query) = match path_and_query.split_once('?') {
        Some((path_part, query_part)) => (path_part, Some(query_part)),
        None => (path_and_query, None),
    };

    validate_path(path, field_name)?;
    if let Some(query_part) = query {
        validate_query(query_part, field_name)?;
    }

    let origin_end = scheme_len.saturating_add(authority.len());
    let origin = raw.get(..origin_end).unwrap_or_default();
    Ok(ParsedEndpointUrl { origin, path })
}

/// Strip any embedded userinfo, URL fragment, or ASCII control characters from `raw`
/// before persisting it into [`oms_contracts::ReplayCompatibilityKey::endpoint`] (`R19`).
///
/// Valid endpoint URLs (which carry no userinfo, fragment, or control characters) are returned
/// unchanged.
pub(crate) fn sanitize_endpoint_for_compatibility_key(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|&ch| {
            let code = u32::from(ch);
            code >= 0x20 && code != 0x7F
        })
        .collect();
    let without_fragment = cleaned
        .split_once('#')
        .map_or(cleaned.as_str(), |(before_hash, _)| before_hash);

    if let Some(scheme_idx) = without_fragment.find("://") {
        let authority_start = scheme_idx.saturating_add(3);
        let prefix = without_fragment.get(..authority_start).unwrap_or_default();
        let rest = without_fragment.get(authority_start..).unwrap_or_default();
        let (authority, suffix) = match rest.find(['/', '?']) {
            Some(offset) => (
                rest.get(..offset).unwrap_or_default(),
                rest.get(offset..).unwrap_or_default(),
            ),
            None => (rest, ""),
        };
        if let Some((_, host_part)) = authority.rsplit_once('@') {
            return format!("{prefix}{host_part}{suffix}");
        }
        return without_fragment.to_owned();
    }

    let (head, tail) = match without_fragment.find(['/', '?']) {
        Some(offset) => (
            without_fragment.get(..offset).unwrap_or_default(),
            without_fragment.get(offset..).unwrap_or_default(),
        ),
        None => (without_fragment, ""),
    };
    if let Some((before_at, host_part)) = head.rsplit_once('@') {
        if let Some((scheme, _)) = before_at.split_once(':') {
            if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
                return format!("{scheme}:{host_part}{tail}");
            }
        }
        return format!("{host_part}{tail}");
    }

    without_fragment.to_owned()
}

fn validate_authority(authority: &str, field_name: &str) -> Result<(), AnthropicError> {
    if authority.is_empty() {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must include a non-empty host"
        )));
    }
    if authority.contains('@') {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain embedded userinfo"
        )));
    }
    if authority.contains('%') {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain percent-encoding in host"
        )));
    }

    if let Some(rest) = authority.strip_prefix('[') {
        let Some((ipv6_text, suffix)) = rest.split_once(']') else {
            return Err(AnthropicError::InvalidConfig(format!(
                "{field_name} contains an unclosed IPv6 host literal"
            )));
        };
        if ipv6_text.parse::<Ipv6Addr>().is_err() {
            return Err(AnthropicError::InvalidConfig(format!(
                "{field_name} contains an invalid IPv6 host literal"
            )));
        }
        if !suffix.is_empty() {
            let Some(port_text) = suffix.strip_prefix(':') else {
                return Err(AnthropicError::InvalidConfig(format!(
                    "{field_name} contains invalid authority characters after IPv6 host"
                )));
            };
            validate_port(port_text, field_name)?;
        }
        return Ok(());
    }

    if authority.contains('[') || authority.contains(']') {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} contains unexpected brackets in host"
        )));
    }

    let (host, port_opt) = match authority.rsplit_once(':') {
        Some((host_part, port_part)) => (host_part, Some(port_part)),
        None => (authority, None),
    };

    if host.contains(':') {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} contains an invalid host"
        )));
    }
    if let Some(port_text) = port_opt {
        validate_port(port_text, field_name)?;
    }

    validate_hostname(host, field_name)
}

fn validate_port(port_text: &str, field_name: &str) -> Result<(), AnthropicError> {
    if port_text.is_empty() || !port_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} contains an invalid port"
        )));
    }
    let port = port_text.parse::<u16>().map_err(|_| {
        AnthropicError::InvalidConfig(format!("{field_name} contains an out-of-range port"))
    })?;
    if port == 0 {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} port must be greater than zero"
        )));
    }
    Ok(())
}

fn validate_hostname(host: &str, field_name: &str) -> Result<(), AnthropicError> {
    if host.is_empty()
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
        || !host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
    {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must include a valid host"
        )));
    }
    for label in host.split('.') {
        if label.is_empty() || label.starts_with('-') || label.ends_with('-') {
            return Err(AnthropicError::InvalidConfig(format!(
                "{field_name} must include a valid host"
            )));
        }
    }
    Ok(())
}

fn validate_path(path: &str, field_name: &str) -> Result<(), AnthropicError> {
    if path.is_empty() {
        return Ok(());
    }
    if path.contains("..") || path.split('/').any(|segment| segment == ".") {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain path traversal segments"
        )));
    }
    let bytes = path.as_bytes();
    let mut idx = 0usize;
    while let Some(&byte) = bytes.get(idx) {
        if byte == b'%' {
            let Some(high) = bytes.get(idx.saturating_add(1)).copied().and_then(hex_val) else {
                return Err(AnthropicError::InvalidConfig(format!(
                    "{field_name} contains malformed percent-encoding"
                )));
            };
            let Some(low) = bytes.get(idx.saturating_add(2)).copied().and_then(hex_val) else {
                return Err(AnthropicError::InvalidConfig(format!(
                    "{field_name} contains malformed percent-encoding"
                )));
            };
            let decoded = (high << 4) | low;
            if decoded < 0x20 || decoded == 0x7F || matches!(decoded, b'.' | b'/' | b'\\') {
                return Err(AnthropicError::InvalidConfig(format!(
                    "{field_name} must not contain encoded traversal or control characters"
                )));
            }
            idx = idx.saturating_add(3);
        } else {
            idx = idx.saturating_add(1);
        }
    }
    Ok(())
}

fn validate_query(query: &str, field_name: &str) -> Result<(), AnthropicError> {
    let bytes = query.as_bytes();
    let mut idx = 0usize;
    while let Some(&byte) = bytes.get(idx) {
        if byte == b'%' {
            let Some(high) = bytes.get(idx.saturating_add(1)).copied().and_then(hex_val) else {
                return Err(AnthropicError::InvalidConfig(format!(
                    "{field_name} contains malformed percent-encoding"
                )));
            };
            let Some(low) = bytes.get(idx.saturating_add(2)).copied().and_then(hex_val) else {
                return Err(AnthropicError::InvalidConfig(format!(
                    "{field_name} contains malformed percent-encoding"
                )));
            };
            let decoded = (high << 4) | low;
            if decoded < 0x20 || decoded == 0x7F {
                return Err(AnthropicError::InvalidConfig(format!(
                    "{field_name} must not contain encoded control characters"
                )));
            }
            idx = idx.saturating_add(3);
        } else {
            idx = idx.saturating_add(1);
        }
    }
    Ok(())
}

const fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{sanitize_endpoint_for_compatibility_key, validate_endpoint_url};

    #[test]
    fn valid_endpoint_urls_preserve_origin_path_and_query() {
        let std_url =
            validate_endpoint_url("https://api.anthropic.com/v1/messages", "endpoint_url").unwrap();
        assert_eq!(std_url.origin, "https://api.anthropic.com");
        assert_eq!(std_url.path, "/v1/messages");

        let query_url = validate_endpoint_url(
            "https://proxy.example:8443/anthropic/v1/messages?api-version=2025-04-01",
            "endpoint_url",
        )
        .unwrap();
        assert_eq!(query_url.origin, "https://proxy.example:8443");
        assert_eq!(query_url.path, "/anthropic/v1/messages");

        let ipv6_url =
            validate_endpoint_url("http://[::1]:8080/v1/messages", "endpoint_url").unwrap();
        assert_eq!(ipv6_url.origin, "http://[::1]:8080");
        assert_eq!(ipv6_url.path, "/v1/messages");
    }

    #[test]
    fn sanitizer_strips_userinfo_fragments_and_controls_without_altering_valid_urls() {
        assert_eq!(
            sanitize_endpoint_for_compatibility_key("https://api.anthropic.com/v1/messages"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            sanitize_endpoint_for_compatibility_key(
                "https://user:topsecret@api.anthropic.com/v1/messages"
            ),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            sanitize_endpoint_for_compatibility_key(
                "https://sk-ant-token@api.anthropic.com/v1/messages#frag_secret"
            ),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            sanitize_endpoint_for_compatibility_key("user:hunter2@llm.example.com/v1/messages"),
            "llm.example.com/v1/messages"
        );
        assert_eq!(
            sanitize_endpoint_for_compatibility_key(
                "https:user:topsecret@api.anthropic.com/v1/messages"
            ),
            "https:api.anthropic.com/v1/messages"
        );
    }
}
