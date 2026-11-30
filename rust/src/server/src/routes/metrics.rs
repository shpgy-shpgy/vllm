// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::Write as _;

use axum::extract::RawQuery;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use flate2::{Compression, write::GzEncoder};
use thiserror_ext::AsReport;
use vllm_metrics::METRICS;

const OPENMETRICS: &str = "application/openmetrics-text; version=1.0.0; charset=utf-8";
const PROMETHEUS: &str = "text/plain; version=1.0.0; charset=utf-8";
const LEGACY: &str = "text/plain; version=0.0.4; charset=utf-8";

pub async fn scrape() -> Response {
    render(PROMETHEUS, &HashSet::new(), false)
}

pub async fn runtime_scrape(headers: HeaderMap, RawQuery(query): RawQuery) -> Response {
    let names = url::form_urlencoded::parse(query.as_deref().unwrap_or_default().as_bytes())
        .filter(|(k, value)| k == "name[]" && !value.is_empty())
        .map(|(_, v)| v.into_owned())
        .collect();
    let gzip =
        headers
            .get(header::ACCEPT_ENCODING)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| {
                v.split(',').any(|s| {
                    s.split(';').next().unwrap_or_default().trim().eq_ignore_ascii_case("gzip")
                })
            });
    let mut content_type = LEGACY.to_owned();
    for entry in headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .split(',')
    {
        let mut fields = entry.split(';').map(str::trim);
        let media = fields.next().unwrap_or_default();
        let params: Vec<_> = fields.filter_map(|f| f.split_once('=')).collect();
        let get = |key| params.iter().find(|(k, _)| *k == key).map(|(_, v)| *v);
        let version = get("version");
        if media == "application/openmetrics-text" && version.is_none() {
            content_type = OPENMETRICS.to_owned();
            break;
        }
        if matches!(media, "application/openmetrics-text" | "text/plain")
            && version
                .and_then(|v| v.split('.').next()?.parse::<u32>().ok())
                .is_some_and(|v| v >= 1)
        {
            let escaping = match get("escaping") {
                Some(v @ ("allow-utf-8" | "dots" | "values")) => v,
                _ => "underscores",
            };
            content_type = if media == "text/plain" {
                PROMETHEUS.to_owned()
            } else {
                format!("{media}; version={}; charset=utf-8", version.unwrap())
            };
            write!(content_type, "; escaping={escaping}").unwrap();
            break;
        }
    }
    render(&content_type, &names, gzip)
}

fn render(content_type: &str, names: &HashSet<String>, gzip: bool) -> Response {
    let body = match METRICS.render_filtered(
        content_type.starts_with("application/openmetrics-text"),
        names,
    ) {
        Ok(text) => text,
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to render metrics: {}", error.as_report()),
            )
                .into_response();
        }
    };
    let body = if content_type.ends_with("escaping=dots") {
        vllm_metrics::escape_dotted_names(&body)
    } else {
        body
    };
    if gzip {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        if let Ok(bytes) = encoder.write_all(body.as_bytes()).and_then(|()| encoder.finish()) {
            return (
                [
                    (header::CONTENT_TYPE, content_type),
                    (header::CONTENT_ENCODING, "gzip"),
                ],
                bytes,
            )
                .into_response();
        }
    }
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}
