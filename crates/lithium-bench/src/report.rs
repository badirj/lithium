use std::fmt::Write;

use lithium_core::memory::format_bytes;
use serde_json::Value;

use crate::Report;

/// Render a report for people.
pub fn markdown(r: &Report) -> String {
    let mut o = String::new();
    let w = &r.workload;
    let _ = writeln!(o, "# {} on {}\n", r.model.file, r.hardware.cpu.name);
    let _ = writeln!(
        o,
        "Lithium {} / {} / {} {} / profile {} / {} threads / context {} / {} prompt + {} generated tokens / {} runs after {} warm-up\n",
        r.lithium_version,
        r.backend,
        r.hardware.os,
        r.hardware.arch,
        r.plan.profile.name(),
        r.plan.session.threads,
        r.plan.session.context,
        w.prompt_tokens,
        w.generated_tokens,
        w.repetitions,
        w.warmup
    );
    o.push_str("| Metric | Median | Min | Max | CV |\n|---|---:|---:|---:|---:|\n");
    for (name, s) in [
        ("Time to first token (ms)", &r.first_token_ms),
        ("Prefill (tok/s)", &r.prefill_tok_s),
        ("Decode (tok/s)", &r.decode_tok_s),
    ] {
        let _ = writeln!(
            o,
            "| {name} | {:.1} | {:.1} | {:.1} | {:.1} % |",
            s.median, s.min, s.max, s.cv_percent
        );
    }
    let _ = writeln!(
        o,
        "\n| Memory | |\n|---|---:|\n| Peak resident | {} |\n| Average resident | {} |\n| Weights | {} |\n| KV cache | {} |\n| Compute buffers | {} |\n| Model load | {:.0} ms |",
        format_bytes(r.memory.peak_rss),
        format_bytes(r.memory.average_rss),
        format_bytes(r.buffers.host_weights),
        format_bytes(r.buffers.host_kv),
        format_bytes(r.buffers.host_compute),
        r.load_ms
    );
    if let Some(m) = &r.moe {
        let tokens = f64::from(w.repetitions * (w.prompt_tokens + w.generated_tokens));
        let _ = writeln!(
            o,
            "\n| Expert cache | |\n|---|---:|\n| Budget | {} |\n| Hit rate | {:.1} % |\n| Read per token | {} |\n| Waiting for storage | {:.2} s |",
            format_bytes(m.budget_bytes),
            m.hit_rate() * 100.0,
            format_bytes((m.bytes_read as f64 / tokens) as u64),
            m.io_wait_ns as f64 / 1e9
        );
    }
    if let Some(e) = &r.energy {
        let _ = writeln!(
            o,
            "\n| Energy ({}) | |\n|---|---:|\n| Per token, prompt and generated | {:.3} J |\n| Per token above idle | {:.3} J |\n| Power | {:.1} W |\n| Power when idle | {:.1} W |",
            e.total.source,
            e.joules_per_token,
            e.net_joules_per_token,
            e.total.watts(),
            e.idle_watts
        );
    }
    if let (Some(a), Some(b)) = (r.sustained.first(), r.sustained.last()) {
        let _ = writeln!(
            o,
            "\nSustained: {:.1} tok/s at the start, {:.1} tok/s after {:.0} s ({:+.1} %).",
            a.decode_tok_s,
            b.decode_tok_s,
            b.seconds,
            (b.decode_tok_s / a.decode_tok_s - 1.0) * 100.0
        );
    }
    for n in &r.not_measured {
        let _ = writeln!(o, "\nNot measured: {n}.");
    }
    o
}

/// Compare saved reports with the first one. Differences in setup are listed, because numbers from
/// different setups must not be compared silently.
pub fn compare_markdown(reports: &[(String, Value)]) -> String {
    let mut o = String::from(
        "| Report | Decode tok/s | Prefill tok/s | First token ms | Peak RAM | Decode vs. first |\n|---|---:|---:|---:|---:|---:|\n",
    );
    let num = |v: &Value, p: &str| v.pointer(p).and_then(Value::as_f64).unwrap_or(f64::NAN);
    let Some((_, first)) = reports.first() else {
        return o;
    };
    let base = num(first, "/decode_tok_s/median");
    for (name, r) in reports {
        let d = num(r, "/decode_tok_s/median");
        let _ = writeln!(
            o,
            "| {name} | {d:.1} | {:.1} | {:.1} | {} | {:+.1} % |",
            num(r, "/prefill_tok_s/median"),
            num(r, "/first_token_ms/median"),
            format_bytes(num(r, "/memory/peak_rss") as u64),
            (d / base - 1.0) * 100.0
        );
    }
    for p in [
        "/model/file",
        "/model/sha256",
        "/hardware/cpu/name",
        "/hardware/os",
        "/workload",
        "/backend",
        "/lithium_version",
        "/plan/session/context",
    ] {
        for (name, r) in &reports[1..] {
            if r.pointer(p) != first.pointer(p) {
                let show = |v: &Value| v.pointer(p).unwrap_or(&Value::Null).to_string();
                let _ = writeln!(
                    o,
                    "\nDifferent setup: `{name}` has {} = {}, the first report has {}.",
                    &p[1..],
                    show(r),
                    show(first)
                );
            }
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_flags_different_setups() {
        let r = |tok: f64, ctx: u32| {
            serde_json::json!({
                "decode_tok_s": {"median": tok}, "plan": {"session": {"context": ctx}},
            })
        };
        let same = compare_markdown(&[("a".into(), r(10.0, 1)), ("b".into(), r(12.0, 1))]);
        assert!(same.contains("+20.0 %") && !same.contains("Different setup"));
        let other = compare_markdown(&[("a".into(), r(10.0, 1)), ("b".into(), r(12.0, 2))]);
        assert!(other.contains("Different setup: `b` has plan/session/context = 2"));
    }
}
