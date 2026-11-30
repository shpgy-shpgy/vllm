// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;
use std::fmt::Write as _;

// The Rust registry encodes OpenMetrics. The Python client additionally serves
// Prometheus text, which puts the suffix on the counter/info descriptor and
// exposes creation timestamps as separate gauge families.
pub(crate) fn exposition(
    text: &str,
    openmetrics: bool,
    names: &HashSet<String>,
    http: &crate::http_sizes::HttpSizes,
) -> String {
    static DISABLE_CREATED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("PROMETHEUS_DISABLE_CREATED_SERIES")
            .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "true" | "1" | "t"))
    });
    let mut out = String::with_capacity(text.len());
    for family in text.trim_start_matches("# HELP ").split("\n# HELP ") {
        let mut lines = family.lines();
        let Some((name, help)) = lines.next().and_then(|l| l.split_once(' ')) else {
            continue;
        };
        let Some(kind) = lines.next().and_then(|l| l.split_whitespace().nth(3)) else {
            continue;
        };
        let start = out.len();
        let (suffix, typ) = match (openmetrics, kind) {
            (false, "counter") => ("_total", "counter"),
            (false, "info") => ("_info", "gauge"),
            (false, "unknown") => ("", "untyped"),
            _ => ("", kind),
        };
        writeln!(
            out,
            "# HELP {name}{suffix} {help}\n# TYPE {name}{suffix} {typ}"
        )
        .unwrap();
        let mut created = Vec::new();
        let mut matched = false;
        let timestamps = http.creation_samples(name);
        for line in lines.flat_map(|line| {
            let extra = line.split_once(' ').and_then(|(key, _)| timestamps.get(key));
            std::iter::once(line).chain(extra.map(String::as_str))
        }) {
            if openmetrics && line.starts_with("# UNIT ") {
                writeln!(out, "{line}").unwrap();
            }
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let sample = line.split(['{', ' ']).next().unwrap_or_default();
            if *DISABLE_CREATED && sample.strip_suffix("_created") == Some(name) {
                continue;
            }
            if !names.is_empty() && !names.contains(sample) {
                continue;
            }
            matched = true;
            if !openmetrics && sample.strip_suffix("_created") == Some(name) {
                created.push(line);
            } else {
                writeln!(out, "{line}").unwrap();
            }
        }
        if !matched && !names.is_empty() {
            out.truncate(start);
            continue;
        }
        if !created.is_empty() {
            writeln!(
                out,
                "# HELP {name}_created {help}\n# TYPE {name}_created gauge"
            )
            .unwrap();
            for line in created {
                writeln!(out, "{line}").unwrap();
            }
        }
    }
    if openmetrics {
        out.push_str("# EOF\n");
    }
    out
}

/// Apply the negotiated dots scheme to metric and label names. Registered
/// names already use the legacy alphabet, so only underscores need escaping.
pub fn escape_dotted_names(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for line in text.lines() {
        if line.starts_with("# ") {
            let mut parts = line.splitn(4, ' ');
            match (parts.next(), parts.next(), parts.next(), parts.next()) {
                (Some("#"), Some(key), Some(name), Some(rest)) => {
                    writeln!(output, "# {key} {} {rest}", name.replace('_', "__")).unwrap()
                }
                _ => writeln!(output, "{line}").unwrap(),
            }
            continue;
        }
        let mut quoted = false;
        let mut escaped = false;
        for c in line.chars() {
            match c {
                _ if escaped => escaped = false,
                '\\' if quoted => escaped = true,
                '"' => quoted = !quoted,
                '_' if !quoted => output.push('_'),
                _ => {}
            }
            output.push(c);
        }
        output.push('\n');
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dots_escapes_names_and_preserves_help_and_label_values() {
        let text = "# HELP a_b help_text\n# TYPE a_b gauge\na_b{model_name=\"a_\\\"b\"} 3\n# EOF\n";
        assert_eq!(
            escape_dotted_names(text),
            "# HELP a__b help_text\n# TYPE a__b gauge\na__b{model__name=\"a_\\\"b\"} 3\n# EOF\n"
        );
    }
}
