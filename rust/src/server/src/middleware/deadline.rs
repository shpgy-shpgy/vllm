// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::time::Duration;

use axum::extract::{FromRequest, OriginalUri, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::IntoResponse;
use axum::routing::{MethodRouter, post};

use crate::routes::openai::utils::validated_json::ValidatedJson;

/// Like Python's with_cancellation, start the deadline after JSON validation
/// and stop it when the handler returns the response (including an SSE head).
pub(crate) fn cancellable_post<S, T, F, Fut, R>(handler: F) -> MethodRouter<S>
where
    S: Clone + Send + Sync + 'static,
    T: Send + 'static,
    ValidatedJson<T>: FromRequest<S>,
    F: Fn(State<S>, HeaderMap, ValidatedJson<T>) -> Fut + Copy + Send + Sync + 'static,
    Fut: Future<Output = R> + Send + 'static,
    R: IntoResponse + 'static,
{
    post(
        move |state: State<S>,
              OriginalUri(uri): OriginalUri,
              headers: HeaderMap,
              body: ValidatedJson<T>| async move {
            let timeout = headers.get("x-upstream-timeout-ms").and_then(|raw| {
                let parsed = parse_timeout(raw.as_bytes());
                if parsed.is_none() {
                    tracing::warn!("Ignoring invalid x-upstream-timeout-ms header");
                }
                parsed
            });
            let mut cancellation = Cancellation {
                uri,
                timeout,
                pending: true,
            };
            let run = handler(state, headers, body);
            let response = if let Some(ms) = timeout.filter(|v| *v > 0) {
                tokio::select! {
                    biased;
                    result = run => result.into_response(),
                    _ = tokio::time::sleep(Duration::from_millis(ms as u64)) => {
                        cancellation.log("upstream_deadline");
                        (StatusCode::GATEWAY_TIMEOUT, [(header::CONTENT_TYPE,"application/json")],
                            r#"{"error":{"message":"Upstream request deadline exceeded","type":"TimeoutError","code":504}}"#).into_response()
                    }
                }
            } else {
                run.await.into_response()
            };
            cancellation.pending = false;
            response
        },
    )
}

fn parse_timeout(raw: &[u8]) -> Option<i32> {
    let text = std::str::from_utf8(raw).ok()?.trim();
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if digits.is_empty() || digits.len() > 4300 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let value = text.parse::<i32>().ok()?;
    (value != i32::MIN).then_some(value)
}

struct Cancellation {
    uri: Uri,
    timeout: Option<i32>,
    pending: bool,
}

impl Cancellation {
    fn log(&self, reason: &str) {
        let timeout = self.timeout.map_or_else(|| "None".to_owned(), |n| n.to_string());
        tracing::warn!(
            "request cancelled: reason={reason} timeout_ms={timeout} path={}",
            self.uri.path()
        );
    }
}

impl Drop for Cancellation {
    fn drop(&mut self) {
        if self.pending {
            self.log("client_disconnect");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::{Body, to_bytes},
        http::Request,
    };
    use serde_json::Value;
    use tower::ServiceExt;

    #[tokio::test]
    async fn deadline_ends_a_pending_validated_request() {
        let app = Router::new().route(
            "/generate",
            cancellable_post(
                |_: State<()>,
                 _: HeaderMap,
                 _: ValidatedJson<crate::routes::openai::CompletionRequest>| {
                    std::future::pending::<StatusCode>()
                },
            ),
        );
        let response = app
            .oneshot(
                Request::post("/generate")
                    .header("content-type", "application/json")
                    .header("x-upstream-timeout-ms", "1")
                    .body(Body::from(r#"{"model":"monitor","prompt":"test"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            serde_json::from_slice::<Value>(&to_bytes(response.into_body(), 1024).await.unwrap())
                .unwrap(),
            serde_json::json!({"error":{"message":"Upstream request deadline exceeded","type":"TimeoutError","code":504}})
        );
    }

    #[test]
    fn upstream_timeout_accepts_only_bounded_signed_integers() {
        for (header, expected) in [
            ("  +001 ", Some(1)),
            ("0", Some(0)),
            ("-123", Some(-123)),
            ("2147483647", Some(i32::MAX)),
            ("-2147483648", None),
            ("++1", None),
            ("2.5", None),
        ] {
            assert_eq!(parse_timeout(header.as_bytes()), expected);
        }
    }
}
