// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;

pub struct HttpSizes {
    handlers: Mutex<BTreeMap<String, Sizes>>,
    created: f64,
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64()
}

impl Default for HttpSizes {
    fn default() -> Self {
        Self {
            handlers: Default::default(),
            created: now(),
        }
    }
}

#[derive(Default)]
struct MethodSeries {
    created: f64,
    statuses: BTreeMap<&'static str, f64>,
}

struct Sizes {
    methods: BTreeMap<String, MethodSeries>,
    count: u64,
    received: u64,
    sent: u64,
    created: f64,
}

impl HttpSizes {
    pub fn observe(
        &self,
        handler: &str,
        method: &str,
        status: &'static str,
        received: u64,
        sent: u64,
    ) {
        let mut handlers = self.handlers.lock();
        let sizes = match handlers.get_mut(handler) {
            Some(sizes) => sizes,
            None => handlers.entry(handler.to_owned()).or_insert_with(|| Sizes {
                count: 0,
                received: 0,
                sent: 0,
                created: now(),
                methods: Default::default(),
            }),
        };
        let series = match sizes.methods.get_mut(method) {
            Some(series) => series,
            None => sizes.methods.entry(method.to_owned()).or_insert_with(|| MethodSeries {
                created: now(),
                ..Default::default()
            }),
        };
        series.statuses.entry(status).or_insert_with(now);
        sizes.count += 1;
        sizes.received += received;
        sizes.sent += sent;
    }

    /// Index each creation sample by its corresponding counter or histogram count.
    /// OpenMetrics requires all samples for a label set to appear consecutively.
    pub(crate) fn creation_samples(&self, name: &str) -> HashMap<String, String> {
        let mut samples = HashMap::new();
        let mut add = |suffix: &str, labels: &str, created: f64| {
            samples.insert(
                format!("{name}_{suffix}{labels}"),
                format!("{name}_created{labels} {created}"),
            );
        };
        match name {
            "http_request_duration_highr_seconds" => add("count", "", self.created),
            "http_requests" | "http_request_duration_seconds" => {
                for (handler, sizes) in self.handlers.lock().iter() {
                    for (method, series) in &sizes.methods {
                        if name == "http_requests" {
                            for (status, created) in &series.statuses {
                                let labels = format!(
                                    r#"{{method="{method}",status="{status}",handler="{handler}"}}"#
                                );
                                add("total", &labels, *created);
                            }
                        } else {
                            let labels = format!(r#"{{method="{method}",handler="{handler}"}}"#);
                            add("count", &labels, series.created);
                        }
                    }
                }
            }
            _ => {}
        }
        samples
    }

    // prometheus-client currently has no Summary metric. Python's HTTP size
    // summaries expose the count and sum of Content-Length, without quantiles.
    pub(crate) fn encode(&self, out: &mut String) -> fmt::Result {
        let handlers = self.handlers.lock();
        for (name, direction, incoming) in [
            ("http_request_size_bytes", "incoming requests", true),
            ("http_response_size_bytes", "outgoing responses", false),
        ] {
            writeln!(
                out,
                "# HELP {name} Content length of {direction} by handler. Only value of header is respected. Otherwise ignored. No percentile calculated."
            )?;
            writeln!(out, "# TYPE {name} summary")?;
            for (handler, s) in handlers.iter() {
                // handler is a static matched route template or "none".
                let sum = if incoming { s.received } else { s.sent };
                writeln!(out, "{name}_count{{handler=\"{handler}\"}} {}", s.count)?;
                writeln!(out, "{name}_sum{{handler=\"{handler}\"}} {sum}")?;
                writeln!(out, "{name}_created{{handler=\"{handler}\"}} {}", s.created)?;
            }
        }
        Ok(())
    }
}
