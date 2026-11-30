// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::future::Future;

use parking_lot::Mutex;

use crate::request_metrics::RequestMetricsTracker;

tokio::task_local! {
    static HTTP_LOG_CONTEXT: (String, String);
}

/// Attach the HTTP-visible generate ID and filtered headers only while submitting
/// a request. Neither is sent to the engine or inherited by unrelated requests.
pub async fn with_generation_log_context<T>(
    request_id: String,
    headers: String,
    submit: impl Future<Output = T>,
) -> T {
    HTTP_LOG_CONTEXT.scope((request_id, headers), submit).await
}

/// One Python AsyncLLM.generate lifecycle, including all parallel samples.
pub(crate) struct GenerationLog {
    request_id: String,
    headers: String,
    prompt_len: usize,
    terminal: Mutex<Terminal>,
}

struct Terminal {
    remaining: u32,
    sample: Option<GenerationSample>,
}

pub(crate) struct GenerationSample {
    pub tokens: u32,
    pub ttft: f64,
    pub inference: f64,
    pub queue: f64,
}

impl GenerationLog {
    pub(crate) fn new(id: &str, prompt_len: usize, n: u32) -> Self {
        let (request_id, headers) = HTTP_LOG_CONTEXT
            .try_with(Clone::clone)
            .unwrap_or_else(|_| (id.to_owned(), String::new()));
        Self {
            request_id,
            headers,
            prompt_len,
            terminal: Mutex::new(Terminal {
                remaining: n,
                sample: None,
            }),
        }
    }

    pub(crate) fn finish_child(&self, metrics: &RequestMetricsTracker) {
        let mut terminal = self.terminal.lock();
        terminal.remaining -= 1;
        if terminal.remaining == 0 {
            terminal.sample = metrics.generation_sample();
        }
    }
}

impl Drop for GenerationLog {
    fn drop(&mut self) {
        let (osl, ttft, e2e, queue) =
            self.terminal.get_mut().sample.as_ref().map_or((-1_i64, -1.0, -1.0, -1.0), |s| {
                (i64::from(s.tokens), s.ttft, s.inference, s.queue)
            });
        tracing::warn!(parent: None,
            "metrics {}[ISL:{}][OSL:{}][TTFT:{:.2}][E2E:{:.2}][QUEUE_TIME:{:.2}][req_id:{}]",
            self.headers, self.prompt_len, osl, ttft * 1000.0, e2e * 1000.0,
            queue * 1000.0, self.request_id
        );
    }
}
