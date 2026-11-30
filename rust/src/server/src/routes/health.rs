// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;

use crate::state::AppState;

pub async fn health(State(state): State<Arc<AppState>>) -> StatusCode {
    if state.llm().is_healthy() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

pub async fn ready(state: State<Arc<AppState>>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let status = health(state).await;
    let mut response = status.into_response();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        *response.body_mut() = axum::body::Body::from("Service Unavailable");
    }
    response
}
