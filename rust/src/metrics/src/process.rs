// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fmt::{self, Write};
use std::fs;
use std::sync::LazyLock;

use rustix::param::{clock_ticks_per_second, page_size};

/// Standard Linux process series exported by Python's ProcessCollector.
/// Read procfs only during a scrape, in the frontend process being measured.
pub(super) fn encode(out: &mut String) -> fmt::Result {
    static BOOT_TIME: LazyLock<Option<f64>> = LazyLock::new(|| {
        fs::read_to_string("/proc/stat")
            .ok()?
            .lines()
            .find_map(|line| line.strip_prefix("btime ")?.parse().ok())
    });
    if let Ok(stat) = fs::read_to_string("/proc/self/stat")
        && let Some((_, fields)) = stat.rsplit_once(')')
    {
        // After the comm field, field 3 (state) is the first word.
        let words: Vec<_> = fields.split_whitespace().collect();
        let field = |n: usize| words.get(n - 3)?.parse::<f64>().ok();
        let ticks = clock_ticks_per_second() as f64;
        for (name, help, value) in [
            (
                "virtual_memory_bytes",
                "Virtual memory size in bytes.",
                field(23),
            ),
            (
                "resident_memory_bytes",
                "Resident memory size in bytes.",
                field(24).map(|v| v * page_size() as f64),
            ),
            (
                "start_time_seconds",
                "Start time of the process since unix epoch in seconds.",
                field(22).zip(*BOOT_TIME).map(|(start, boot)| boot + start / ticks),
            ),
        ] {
            if let Some(v) = value {
                gauge(out, name, help, v)?;
            }
        }
        if let (Some(user), Some(system)) = (field(14), field(15)) {
            writeln!(
                out,
                "# HELP process_cpu_seconds Total user and system CPU time spent in seconds.\n# TYPE process_cpu_seconds counter\nprocess_cpu_seconds_total {}",
                (user + system) / ticks
            )?;
        }
    }
    if let Ok(fds) = fs::read_dir("/proc/self/fd") {
        gauge(
            out,
            "open_fds",
            "Number of open file descriptors.",
            fds.count() as f64,
        )?;
    }
    if let Ok(limits) = fs::read_to_string("/proc/self/limits")
        && let Some(max) = limits.lines().find_map(|line| {
            line.strip_prefix("Max open files ")?
                .split_whitespace()
                .next()?
                .parse::<f64>()
                .ok()
        })
    {
        gauge(
            out,
            "max_fds",
            "Maximum number of open file descriptors.",
            max,
        )?;
    }
    Ok(())
}

fn gauge(out: &mut String, name: &str, help: &str, value: f64) -> fmt::Result {
    writeln!(
        out,
        "# HELP process_{name} {help}\n# TYPE process_{name} gauge\nprocess_{name} {value}"
    )
}
