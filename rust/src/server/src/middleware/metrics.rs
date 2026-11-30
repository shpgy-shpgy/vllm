// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::time::Instant;

use axum::extract::{MatchedPath, Request};
use axum::http::Method;
use axum::middleware::Next;
use axum::response::Response;
use vllm_metrics::{HttpHandlerLabels, HttpRequestLabels, METRICS};

/// Endpoints that will be excluded from HTTP metrics tracking.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/entrypoints/serve/instrumentator/metrics.py#L28-L38>
const EXCLUDED_HANDLERS: &[&str] = &[
    "/metrics",
    "/runtime-metrics",
    "/runtime-metrics/",
    "/runtime-metrics/{*path}",
    "/health",
    "/load",
    "/ping",
    "/version",
    "/server_info",
    // Rust frontend extra:
    "/reset_prefix_cache",
    "/reset_mm_cache",
    "/reset_encoder_cache",
    "/collective_rpc",
];

/// Map the request method to a bounded Prometheus label.
///
/// HTTP parsers accept arbitrary method tokens. Recording the raw token as a
/// label would let unique values create unbounded time series.
pub(crate) fn http_metrics_method(method: &Method) -> &str {
    match *method {
        Method::GET
        | Method::POST
        | Method::PUT
        | Method::PATCH
        | Method::DELETE
        | Method::HEAD
        | Method::OPTIONS
        | Method::CONNECT
        | Method::TRACE => method.as_str(),
        _ => "other",
    }
}

/// Record API-server HTTP metrics with Python-compatible
/// (`PrometheusFastApiInstrumentator` style) family names and labels.
pub async fn track_http_metrics(req: Request, next: Next) -> Response {
    let method = http_metrics_method(req.method()).to_string();
    let handler = req
        .extensions()
        .get::<MatchedPath>()
        .map_or_else(|| "none".to_string(), |path| path.as_str().to_string());
    if EXCLUDED_HANDLERS.contains(&handler.as_str()) {
        return next.run(req).await;
    }
    // Python returns an empty 200 to ASGI on a pre-header disconnect.
    // Keep the observation alive even when the transport drops the handler.
    let mut observation = HttpObservation {
        method,
        handler,
        started_at: Instant::now(),
        status: 200,
        received_bytes: content_length(req.headers()).unwrap_or(0),
        sent_bytes: 0,
    };
    let response = next.run(req).await;

    use axum::body::HttpBody as _;
    observation.status = response.status().as_u16();
    observation.sent_bytes = content_length(response.headers())
        .or_else(|| response.body().size_hint().exact())
        .unwrap_or(0);
    if response.body().size_hint().exact().is_none() {
        return super::load::track_body(response, observation);
    }
    drop(observation);
    response
}

fn content_length(headers: &axum::http::HeaderMap) -> Option<u64> {
    headers.get(axum::http::header::CONTENT_LENGTH)?.to_str().ok()?.parse().ok()
}

struct HttpObservation {
    method: String,
    handler: String,
    started_at: Instant,
    status: u16,
    received_bytes: u64,
    sent_bytes: u64,
}

impl Drop for HttpObservation {
    fn drop(&mut self) {
        let Self {
            method,
            handler,
            started_at,
            ..
        } = self;

        let elapsed = started_at.elapsed().as_secs_f64();
        let status = status_group(self.status);

        let metrics = &METRICS.api_server;

        metrics.http_sizes.observe(
            handler,
            method,
            status,
            self.received_bytes,
            self.sent_bytes,
        );
        metrics
            .http_requests
            .get_or_create(&HttpRequestLabels {
                method: method.clone(),
                status,
                handler: handler.clone(),
            })
            .inc();

        metrics
            .http_request_duration_seconds
            .get_or_create(&HttpHandlerLabels {
                method: std::mem::take(method),
                handler: std::mem::take(handler),
            })
            .observe(elapsed);

        metrics.http_request_duration_highr_seconds.observe(elapsed);
    }
}

fn status_group(status: u16) -> &'static str {
    match status / 100 {
        1 => "1xx",
        2 => "2xx",
        3 => "3xx",
        4 => "4xx",
        5 => "5xx",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_methods_keep_their_names() {
        for (method, expected) in [
            (Method::GET, "GET"),
            (Method::POST, "POST"),
            (Method::PUT, "PUT"),
            (Method::PATCH, "PATCH"),
            (Method::DELETE, "DELETE"),
            (Method::HEAD, "HEAD"),
            (Method::OPTIONS, "OPTIONS"),
            (Method::CONNECT, "CONNECT"),
            (Method::TRACE, "TRACE"),
        ] {
            assert_eq!(http_metrics_method(&method), expected);
        }
    }

    #[test]
    fn unknown_methods_collapse_to_other() {
        let method = Method::from_bytes(b"XVULNCARD000001").expect("valid token");
        assert_eq!(http_metrics_method(&method), "other");
        let other = Method::from_bytes(b"XVULNCARD000002").expect("valid token");
        assert_eq!(http_metrics_method(&other), "other");
    }
}
