use std::error::Error;
use std::fs;
use std::io::{BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lithium_bench::{Tuned, Workload};
use lithium_core::memory::{format_bytes, process_memory};
use lithium_core::registry::{Progress, Registry, RegistryError};
use lithium_core::storage::{Gguf, probe_storage};
use lithium_core::{
    ChatMessage, Engine, EngineConfig, GenerateOptions, Generation, PolicyKind, Request,
    SamplingParams, Session, hardware,
};
use lithium_moe::sim::{Trace, simulate, simulate_optimal, simulate_prediction};
use lithium_server::{ApiServer, ChatsConfig, DocumentsConfig, ServerConfig};
use serde::Serialize;
use serde_json::json;

use crate::{
    BenchArgs, BenchCmd, Cli, Command, ConfigArgs, DeviceCmd, EvalArgs, ModelsCmd, MoeCmd, RunArgs,
    ServeArgs,
};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

struct App {
    json: bool,
    config: EngineConfig,
}

pub fn execute(cli: Cli) -> Result {
    let mut config = EngineConfig::default();
    if let Some(h) = cli.home {
        config.home = h;
    }
    config.memory_limit = cli.memory;
    let app = App {
        json: cli.json,
        config,
    };
    match cli.command {
        Command::Device(DeviceCmd::Inspect) => app.inspect_device(),
        Command::Device(DeviceCmd::Benchmark { file }) => app.benchmark_device(file),
        Command::Models(c) => app.models(c),
        Command::Run(a) => app.run(&a),
        Command::Optimize {
            model,
            rounds,
            config,
        } => app.optimize(&model, rounds, &config),
        Command::Bench(a) => app.bench(&a),
        Command::Eval(a) => app.eval(&a),
        Command::Serve(a) => app.serve(&a),
        Command::Moe(c) => app.moe(c),
    }
}

fn print_json(v: &impl Serialize) -> Result {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

/// Show progress on a terminal, in steps of one percent.
fn progress(label: &str) -> impl FnMut(Progress) -> bool + use<> {
    let label = label.to_owned();
    let mut last = u64::MAX;
    move |p| {
        let percent = p.done * 100 / p.total.max(1);
        if percent != last && std::io::stderr().is_terminal() {
            last = percent;
            eprint!("\r{label}: {percent:3} % of {}   ", format_bytes(p.total));
            if p.done == p.total {
                eprintln!();
            }
        }
        true
    }
}

impl App {
    fn engine(&self) -> Result<Engine> {
        Ok(Engine::new(self.config.clone())?)
    }

    fn tuned_path(&self, model: &str) -> PathBuf {
        let name: String = model
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect();
        self.config.home.join("tuned").join(format!("{name}.json"))
    }

    /// The request from the command line, completed with tuned settings.
    fn request(&self, engine: &Engine, model: &str, c: &ConfigArgs) -> Request {
        let mut req = c.request();
        // Tuning looks for speed, so it does not override profiles with another goal.
        let speed = matches!(c.profile.name(), "auto" | "performance");
        if speed
            && !c.no_tuned
            && let Some(t) = Tuned::load(&self.tuned_path(model), &engine.hardware().fingerprint())
        {
            tracing::info!(
                threads = t.threads,
                threads_batch = t.threads_batch,
                "using tuned settings"
            );
            t.apply(&mut req);
        }
        req
    }

    /// Path of an installed model; a catalog model that is missing is downloaded.
    fn ensure_installed(&self, engine: &Engine, model: &str) -> Result {
        match engine.registry().locate(model) {
            Err(RegistryError::NotFound(_) | RegistryError::BadReference(_)) => {}
            other => return Ok(other.map(drop)?),
        }
        let Some(m) = Registry::catalog()
            .into_iter()
            .find(|m| m.alias.as_deref() == Some(model))
        else {
            return Err(format!(
                "model `{model}` is not installed; see `lithium models list` and `lithium models download`"
            )
            .into());
        };
        engine.registry().download(&m, &mut progress(model))?;
        Ok(())
    }

    fn inspect_device(&self) -> Result {
        let e = self.engine()?;
        let (hw, mem, power) = (
            e.hardware(),
            hardware::memory_now(),
            hardware::power_state(),
        );
        let (devices, caps, profile) = (e.devices(), e.capabilities(), e.profile());
        if self.json {
            return print_json(&json!({
                "hardware": hw, "memory": mem, "power": power, "devices": devices,
                "backend": caps, "budget": e.budget(), "profile": profile,
            }));
        }
        println!("System       {} {}", hw.os, hw.arch);
        println!(
            "CPU          {} ({} cores, {} threads)",
            hw.cpu.name, hw.cpu.physical, hw.cpu.logical
        );
        for c in &hw.cpu.clusters {
            match c.max_mhz {
                0 => println!("  cluster    {} cores", c.cores),
                m => println!("  cluster    {} cores, {m} MHz", c.cores),
            }
        }
        println!("Instructions {}", hw.cpu.features.join(" "));
        println!(
            "Memory       {} total, {} available",
            format_bytes(mem.total),
            format_bytes(mem.available)
        );
        println!("Model budget {}", format_bytes(e.budget().limit));
        for d in &devices {
            println!("Device       {} ({:?})", d.description, d.kind);
        }
        match power.battery {
            Some(b) => println!(
                "Battery      {}{}",
                b.percent.map_or("unknown".into(), |p| format!("{p} %")),
                if b.charging { ", external power" } else { "" }
            ),
            None => println!("Battery      none reported"),
        }
        println!("Thermal      {:?}", power.thermal);
        println!("Backend      {} {}", caps.name, caps.version);
        match profile {
            Some(p) => println!(
                "Measured     {:.1} GB/s memory bandwidth, saturated by {} threads",
                p.memory.peak_gb_s, p.memory.saturating_threads
            ),
            None => println!("Measured     nothing yet; run `lithium device benchmark`"),
        }
        Ok(())
    }

    fn benchmark_device(&self, file: Option<PathBuf>) -> Result {
        let e = self.engine()?;
        let p = e.benchmark_device()?;
        let file = file.or_else(|| {
            let models = e.registry().list().ok()?;
            models.into_iter().max_by_key(|m| m.size).map(|m| m.path)
        });
        let storage = file.as_deref().map(|f| probe_storage(f, 4)).transpose()?;
        if self.json {
            return print_json(&json!({"profile": p, "storage": storage}));
        }
        let m = &p.memory;
        println!(
            "Memory read   {:.1} GB/s with one thread, {:.1} GB/s peak ({} threads)",
            m.single_thread_gb_s, m.peak_gb_s, m.saturating_threads
        );
        match storage {
            Some(s) => {
                println!("Storage       {:.0} MB/s sequential", s.sequential_mb_s);
                println!(
                    "              {:.0} MB/s random 256 KiB, {:.0} MB/s with {} in flight",
                    s.random_256k_qd1_mb_s, s.random_256k_parallel_mb_s, s.queue_depth
                );
                println!(
                    "              {:.0} us per random 4 KiB read",
                    s.random_4k_latency_us
                );
                if !s.direct {
                    println!("              (the file cache could not be bypassed)");
                }
            }
            None => println!("Storage       not measured: install a model or pass --file"),
        }
        Ok(())
    }

    fn models(&self, cmd: ModelsCmd) -> Result {
        let e = self.engine()?;
        let r = e.registry();
        match cmd {
            ModelsCmd::Search { query, limit } => {
                let hits = r.search(&query, limit)?;
                if self.json {
                    return print_json(&hits);
                }
                for h in hits {
                    println!(
                        "{:<60} {:>10} downloads  {}",
                        h.repo,
                        h.downloads,
                        h.license.unwrap_or_else(|| "licence unknown".into())
                    );
                }
            }
            ModelsCmd::Catalog => {
                let c = Registry::catalog();
                if self.json {
                    return print_json(&c);
                }
                for m in c {
                    println!(
                        "{:<16} {:>10}  {:<12} {}",
                        m.id(),
                        format_bytes(m.size),
                        m.license.unwrap_or_default(),
                        m.description.unwrap_or_default()
                    );
                }
            }
            ModelsCmd::Download { model } => {
                let m = r.resolve(&model)?;
                let i = r.download(&m, &mut progress(&m.id()))?;
                if self.json {
                    return print_json(&i);
                }
                let check = if i.verified {
                    "checksum verified"
                } else {
                    "no published checksum"
                };
                println!("Installed `{}` ({}, {check})", i.id, format_bytes(i.size));
                println!("Licence: {}", i.license.as_deref().unwrap_or("unknown"));
            }
            ModelsCmd::Inspect { model } => self.inspect_model(&e, &model)?,
            ModelsCmd::List => {
                let l = r.list()?;
                if self.json {
                    return print_json(&l);
                }
                if l.is_empty() {
                    println!("No models installed. Try `lithium models catalog`.");
                }
                for m in l {
                    println!(
                        "{:<40} {:>10}  {}",
                        m.id,
                        format_bytes(m.size),
                        m.license.unwrap_or_else(|| "licence unknown".into())
                    );
                }
            }
            ModelsCmd::Remove { model } => {
                let m = r.installed(&model)?;
                r.remove(&model)?;
                if !self.json {
                    match m.source {
                        Some(_) => println!("Removed {} ({})", model, format_bytes(m.size)),
                        None => println!("Forgot {model}; {} was not deleted", m.path.display()),
                    }
                }
            }
            ModelsCmd::Import { path, name } => {
                let m = r.import(&path, name.as_deref())?;
                if self.json {
                    return print_json(&m);
                }
                println!("Imported `{}`", m.id);
            }
            ModelsCmd::Verify { model } => {
                r.verify(&model)?;
                if !self.json {
                    println!("{model}: checksum matches");
                }
            }
        }
        Ok(())
    }

    fn inspect_model(&self, e: &Engine, model: &str) -> Result {
        let r = e.registry();
        let gguf = match r.locate(model) {
            Ok(p) => Gguf::open(&p)?,
            Err(_) => r.inspect_remote(&r.resolve(model)?)?,
        };
        let s = gguf.summary();
        let fit = e.compatibility(&gguf);
        let plan = e.plan(&gguf, &Request::default());
        if self.json {
            return print_json(&json!({
                "model": s, "compatibility": fit,
                "plan": plan.as_ref().ok(),
                "problem": plan.as_ref().err().map(ToString::to_string),
            }));
        }
        println!("Name          {}", s.name.as_deref().unwrap_or("-"));
        println!(
            "Architecture  {}, {} layers, {}",
            s.architecture, s.layers, s.quantization
        );
        println!(
            "Licence       {}",
            s.license.as_deref().unwrap_or("not stated in the file")
        );
        println!("File          {}", format_bytes(s.file_size));
        println!("Context       up to {} tokens", s.context_train);
        if s.is_moe() {
            println!(
                "Experts       {} per layer, {} used, {} of weights",
                s.experts,
                s.experts_used,
                format_bytes(s.expert_bytes)
            );
        }
        println!("Compatibility {fit:?}");
        match plan {
            Ok(p) => {
                println!(
                    "Estimated RAM {} (estimate)",
                    format_bytes(p.memory.total())
                );
                if let Some(t) = p.decode_limit_tok_s {
                    println!(
                        "Speed limit   {t:.0} tokens/s from memory bandwidth (estimate, not a benchmark)"
                    );
                }
                println!("Plan");
                for r in p.reasons {
                    println!("  - {r}");
                }
            }
            Err(e) => println!("Not runnable now: {e}"),
        }
        Ok(())
    }

    fn run(&self, a: &RunArgs) -> Result {
        let e = self.engine()?;
        self.ensure_installed(&e, &a.model)?;
        let model = e.load(&a.model, &self.request(&e, &a.model, &a.config))?;
        let mut session = model.session()?;
        let opts = GenerateOptions {
            max_tokens: a.max_tokens,
            sampling: SamplingParams {
                temperature: a.temperature,
                seed: a.seed.unwrap_or_else(|| {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.subsec_nanos())
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let quiet = self.json;
        let mut show = |t: &str| {
            quiet || {
                let mut o = std::io::stdout();
                // A closed pipe ends the generation.
                o.write_all(t.as_bytes()).and_then(|()| o.flush()).is_ok()
            }
        };
        let system: Vec<ChatMessage> = a
            .system
            .iter()
            .map(|s| ChatMessage {
                role: "system".into(),
                content: s.clone(),
            })
            .collect();
        session.set_history(system.clone());
        if let Some(file) = a.session.as_ref().filter(|f| f.exists()) {
            session.restore(file)?;
        }
        let save = |session: &mut Session| match &a.session {
            Some(file) if !session.history().is_empty() => session.save(file),
            _ => Ok(()),
        };
        if let Some(p) = &a.prompt {
            let g = if a.raw {
                session.generate(p, &opts, &mut show)?
            } else {
                session.chat(p, &opts, &mut show)?
            };
            save(&mut session)?;
            if self.json {
                return print_json(&json!({"result": g, "plan": model.plan()}));
            }
            println!();
            if a.stats {
                print_stats(&g);
            }
            return Ok(());
        }
        if self.json {
            return Err("--json needs --prompt".into());
        }
        eprintln!(
            "Profile {}. Type /exit to leave, /reset to start over.",
            model.plan().profile.name()
        );
        let mut changed = false;
        loop {
            eprint!("> ");
            let mut line = String::new();
            let end = std::io::stdin().read_line(&mut line)? == 0;
            match line.trim() {
                "/exit" => break,
                _ if end => break,
                "" => continue,
                "/reset" => {
                    session.reset();
                    session.set_history(system.clone());
                    changed = false;
                }
                text => match session.chat(text, &opts, &mut show) {
                    Ok(g) => {
                        changed = true;
                        println!();
                        if a.stats {
                            print_stats(&g);
                        }
                    }
                    Err(e) => eprintln!("error: {e}. Use /reset to start over."),
                },
            }
        }
        if changed {
            save(&mut session)?;
        }
        Ok(())
    }

    fn optimize(&self, model: &str, rounds: u32, c: &ConfigArgs) -> Result {
        let e = self.engine()?;
        self.ensure_installed(&e, model)?;
        let (tuned, trials) = lithium_bench::tune(&e, model, &c.request(), rounds)?;
        tuned.save(&self.tuned_path(model))?;
        if self.json {
            return print_json(&json!({"tuned": tuned, "trials": trials}));
        }
        println!("Threads   Decode tok/s   Prefill tok/s");
        for t in &trials {
            println!(
                "{:>7}   {:>6.1} ±{:>3.0} %   {:>7.1} ±{:>3.0} %",
                t.threads,
                t.decode_tok_s.median,
                t.decode_tok_s.cv_percent,
                t.prefill_tok_s.median,
                t.prefill_tok_s.cv_percent
            );
        }
        println!(
            "\nSaved: {} threads for generation, {} for prompts. The auto and performance profiles use them.",
            tuned.threads, tuned.threads_batch
        );
        Ok(())
    }

    fn bench(&self, a: &BenchArgs) -> Result {
        if let Some(BenchCmd::Compare { reports }) = &a.compare {
            let loaded = reports
                .iter()
                .map(|p| {
                    let name = p.file_stem().unwrap_or(p.as_os_str()).to_string_lossy();
                    Ok((name.into_owned(), serde_json::from_slice(&fs::read(p)?)?))
                })
                .collect::<Result<Vec<_>>>()?;
            print!("{}", lithium_bench::compare_markdown(&loaded));
            return Ok(());
        }
        let model = a.model.as_deref().expect("required by clap");
        let e = self.engine()?;
        self.ensure_installed(&e, model)?;
        let w = Workload {
            prompt_tokens: a.prompt_tokens,
            generated_tokens: a.generate_tokens,
            repetitions: a.repetitions,
            warmup: a.warmup,
            sustained_seconds: a.sustained,
        };
        let req = self.request(&e, model, &a.config);
        let report = lithium_bench::run(&e, model, &req, &w)?;
        let ppl = a
            .perplexity
            .map(|n| lithium_bench::perplexity(&e, model, &req, n))
            .transpose()?;
        let mut v = serde_json::to_value(&report)?;
        if let Some(p) = ppl {
            v["perplexity"] = json!({"value": p, "tokens": a.perplexity});
        }
        if let Some(o) = &a.output {
            if let Some(d) = o.parent().filter(|d| *d != Path::new("")) {
                fs::create_dir_all(d)?;
            }
            fs::write(o, serde_json::to_vec_pretty(&v)?)?;
        }
        if self.json {
            return print_json(&v);
        }
        print!("{}", lithium_bench::markdown(&report));
        if let Some(p) = ppl {
            println!("\nPerplexity on the built-in text: {p:.4}");
        }
        Ok(())
    }

    fn eval(&self, a: &EvalArgs) -> Result {
        let e = self.engine()?;
        self.ensure_installed(&e, &a.model)?;
        let req = self.request(&e, &a.model, &a.config);
        let text = match &a.text {
            Some(p) => Some(lithium_bench::score_text(
                &e,
                &a.model,
                &req,
                &fs::read_to_string(p)?,
                a.tokens,
            )?),
            None => None,
        };
        let questions = match &a.questions {
            Some(p) => {
                let all = fs::read_to_string(p)?
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .take(a.limit.unwrap_or(usize::MAX))
                    .map(serde_json::from_str)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let show = std::io::stderr().is_terminal();
                let score = lithium_bench::score_choices(&e, &a.model, &req, &all, &mut |n| {
                    if show {
                        eprint!("\r{n}/{} questions", all.len());
                    }
                })?;
                if show {
                    eprintln!();
                }
                Some(score)
            }
            None => None,
        };
        if self.json {
            return print_json(&json!({"model": a.model, "text": text, "questions": questions}));
        }
        if let Some(t) = text {
            println!(
                "Text       {:.4} bits per byte, perplexity {:.3} ({} tokens)",
                t.bits_per_byte, t.perplexity, t.tokens
            );
        }
        if let Some(q) = questions {
            println!(
                "Questions  {:.1} % right, ±{:.1} points ({} of {})",
                q.accuracy() * 100.0,
                q.margin() * 100.0,
                q.correct,
                q.questions
            );
        }
        Ok(())
    }

    fn serve(&self, a: &ServeArgs) -> Result {
        let e = Arc::new(self.engine()?);
        self.ensure_installed(&e, &a.model)?;
        let mut req = self.request(&e, &a.model, &a.config);
        req.embeddings = a.embeddings;
        let model = e.load(&a.model, &req)?;
        let home = e.config().home.clone();
        let api_key = std::env::var("LITHIUM_API_KEY")
            .ok()
            .filter(|k| !k.is_empty());
        let with_page = api_key.is_none();
        let local = a.address.starts_with("127.") || a.address.starts_with("localhost");
        if !local && api_key.is_none() {
            eprintln!(
                "warning: anyone who can reach {} can use this server; set LITHIUM_API_KEY",
                a.address
            );
        }
        let server = ApiServer::bind(
            e,
            model,
            &ServerConfig {
                address: a.address.clone(),
                api_key,
                workers: 4,
                documents: a.documents.then(|| DocumentsConfig {
                    dir: home.join("documents"),
                    cache_bytes: a.documents_cache,
                }),
                chats: a.chats_cache.map(|bytes| ChatsConfig {
                    dir: home.join("chats"),
                    bytes,
                }),
            },
        )?;
        println!("API   http://{}/v1", server.address());
        if with_page {
            println!("Demo  http://{}/", server.address());
        }
        server.run();
        Ok(())
    }

    fn moe(&self, cmd: MoeCmd) -> Result {
        match cmd {
            MoeCmd::Trace {
                model,
                text,
                output,
                tokens,
                chats,
                routing_only,
                config,
            } => {
                let e = self.engine()?;
                self.ensure_installed(&e, &model)?;
                let text = text.map(fs::read_to_string).transpose()?;
                let mut n = if let Some(path) = chats {
                    let chats = read_chats(&path)?;
                    lithium_bench::record_chats(&e, &model, &config.request(), &chats)?
                } else {
                    let req = config.request();
                    lithium_bench::record_trace(&e, &model, &req, tokens, text.as_deref())?
                };
                if routing_only {
                    n.visits.iter_mut().for_each(|v| v.scores.clear());
                    n.batches.clear();
                }
                n.write(std::io::BufWriter::new(fs::File::create(&output)?))?;
                println!(
                    "{} layer visits written to {}",
                    n.visits.len(),
                    output.display()
                );
                Ok(())
            }
            MoeCmd::Chats {
                model,
                chats,
                config,
            } => {
                let e = self.engine()?;
                self.ensure_installed(&e, &model)?;
                let chats = read_chats(&chats)?;
                let m = e.load(&model, &config.request())?;
                let mut printed = Ok(());
                lithium_bench::hold_chats(&m, &chats, &mut |c, g| {
                    let line = json!({"label": c.label, "text": g.text, "stats": g.stats});
                    if printed.is_ok() {
                        printed = writeln!(std::io::stdout(), "{line}");
                    }
                })?;
                Ok(printed?)
            }
            MoeCmd::Simulate { trace, sizes } => {
                let t = Trace::read(BufReader::new(fs::File::open(trace)?))?;
                self.simulate(&t, &sizes)
            }
        }
    }

    fn simulate(&self, t: &Trace, sizes: &[u32]) -> Result {
        let total = t.capacity();
        let warmup = t.visits.len() / 5;
        let layer_max = t.visits.iter().map(|v| v.experts.len()).max().unwrap_or(0);
        let mut rows = Vec::new();
        for &size in sizes {
            let slots = (total * size as usize / 100).max(layer_max);
            let mut row = json!({"cache_percent": size, "slots": slots});
            for p in PolicyKind::ALL {
                row[p.name()] = json!(simulate(t, p, slots, warmup).hit_rate());
            }
            row["optimal"] = json!(simulate_optimal(t, slots, warmup).hit_rate());
            let pred = simulate_prediction(t, PolicyKind::Lfru, slots, warmup);
            row["next_layer_miss_recall"] = json!(pred.recall_misses);
            rows.push(row);
        }
        if self.json {
            return print_json(
                &json!({"experts": total, "experts_seen": t.distinct_experts(), "rows": rows}),
            );
        }
        let mut columns: Vec<&str> = PolicyKind::ALL.iter().map(|p| p.name()).collect();
        columns.extend(["optimal", "next_layer_miss_recall"]);
        println!(
            "{total} experts, {} of them used, {} visits, hit rate in percent\n",
            t.distinct_experts(),
            t.visits.len()
        );
        println!("| cache | {} |", columns.join(" | "));
        println!("|---:|{}", "---:|".repeat(columns.len()));
        for r in rows {
            let cells: Vec<String> = columns
                .iter()
                .map(|c| format!("{:.1}", r[*c].as_f64().unwrap_or(0.0) * 100.0))
                .collect();
            println!("| {} % | {} |", r["cache_percent"], cells.join(" | "));
        }
        Ok(())
    }
}

fn print_stats(g: &Generation) {
    let s = &g.stats;
    eprintln!(
        "[{} prompt tokens ({} cached) at {:.1}/s, first token {:.0} ms, {} tokens at {:.1}/s, {} resident]",
        s.prompt_tokens,
        s.cached_tokens,
        s.prefill_tok_s(),
        s.first_token.as_secs_f64() * 1e3,
        s.generated_tokens,
        s.decode_tok_s(),
        process_memory().map_or("?".into(), |m| format_bytes(m.rss)),
    );
    if s.drafted_tokens > 0 {
        eprintln!(
            "[drafts: {} of {} tokens were right]",
            s.accepted_tokens, s.drafted_tokens
        );
    }
    if let Some(m) = &s.moe {
        eprintln!(
            "[expert cache: {:.1} % hits, {} read, {:.2} s waiting for storage]",
            m.hit_rate() * 100.0,
            format_bytes(m.bytes_read),
            m.io_wait_ns as f64 / 1e9
        );
    }
}

fn read_chats(path: &Path) -> Result<Vec<lithium_bench::Chat>> {
    let chats = fs::read_to_string(path)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    Ok(chats)
}
