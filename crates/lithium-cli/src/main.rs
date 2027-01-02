//! The `lithium` command line tool.

mod commands;

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use lithium_core::{KvType, PolicyKind, Profile, Request};

#[derive(Parser)]
#[command(name = "lithium", version, about = "More intelligence. Less hardware.")]
struct Cli {
    /// Print machine-readable JSON instead of text.
    #[arg(long, global = true)]
    json: bool,
    /// Log level: error, warn, info, debug or trace. LITHIUM_LOG accepts full filters.
    #[arg(long, global = true, default_value = "warn")]
    log: String,
    /// Directory for models and profiles [default: $LITHIUM_HOME or ~/.lithium].
    #[arg(long, global = true)]
    home: Option<PathBuf>,
    /// Memory limit for all models, for example 900M or 2.5G [default: what is free, minus a
    /// reserve].
    #[arg(long, global = true, value_parser = parse_bytes)]
    memory: Option<u64>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect or benchmark this device.
    #[command(subcommand)]
    Device(DeviceCmd),
    /// Find, download and manage models.
    #[command(subcommand)]
    Models(ModelsCmd),
    /// Chat with a model, or answer one prompt.
    Run(RunArgs),
    /// Measure which thread counts work best for a model and remember them.
    Optimize {
        model: String,
        /// Measurements per setting.
        #[arg(long, default_value_t = 3)]
        rounds: u32,
        #[command(flatten)]
        config: ConfigArgs,
    },
    /// Benchmark a model, or compare saved results.
    Bench(BenchArgs),
    /// Measure quality: how well a model predicts a text, and how many questions it gets right.
    Eval(EvalArgs),
    /// Start an OpenAI-compatible server.
    Serve(ServeArgs),
    /// Analyse expert routing of mixture-of-experts models.
    #[command(subcommand)]
    Moe(MoeCmd),
}

#[derive(Subcommand)]
enum DeviceCmd {
    /// Show hardware, memory, power state and compute devices.
    Inspect,
    /// Measure memory bandwidth, and storage speed if a model file is available.
    Benchmark {
        /// File of at least 64 MiB on the storage to test [default: the largest installed model].
        #[arg(long)]
        file: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// Search Hugging Face for GGUF models.
    Search {
        query: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// List the built-in catalog.
    Catalog,
    /// Download a model: a catalog alias, org/repo or org/repo:quantization.
    Download { model: String },
    /// Show a model's facts and how it would run here. Reads only the header of remote models.
    Inspect { model: String },
    /// List installed models.
    List,
    /// Delete a downloaded model, or forget an imported one.
    Remove { model: String },
    /// Register a local GGUF file without copying it.
    Import {
        path: PathBuf,
        #[arg(long)]
        name: Option<String>,
    },
    /// Check an installed model against its checksum.
    Verify { model: String },
}

#[derive(Clone, Copy, ValueEnum)]
enum KvArg {
    F16,
    Q8,
}

#[derive(Args, Clone, Default)]
struct ConfigArgs {
    /// auto, performance, balanced, battery-saver, low-memory or maximum-capacity.
    #[arg(long, default_value = "auto")]
    profile: Profile,
    /// Context size in tokens.
    #[arg(long)]
    context: Option<u32>,
    #[arg(long)]
    threads: Option<u32>,
    /// How long idle threads spin before they sleep, 0 to 100.
    #[arg(long, value_parser = clap::value_parser!(u32).range(..=100))]
    poll: Option<u32>,
    /// Layers on the GPU, -1 for all.
    #[arg(long, allow_hyphen_values = true)]
    gpu_layers: Option<i32>,
    /// Element type of the KV cache.
    #[arg(long)]
    kv: Option<KvArg>,
    /// Prompt tokens to compute at once. More is faster and needs more memory.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=8192))]
    micro_batch: Option<u32>,
    /// Stream experts through a cache of at least this size, for example 300M. It also uses memory that the
    /// conversation does not need yet.
    #[arg(long, value_parser = parse_bytes)]
    expert_cache: Option<u64>,
    /// forecast, lfru, lfu, lru, layer-lfru or layer-lru [default: forecast].
    #[arg(long)]
    expert_policy: Option<PolicyKind>,
    /// Guess up to this many tokens from the text itself and check them together. Helps when
    /// answers repeat their prompt. The text can differ where two tokens are almost equally likely.
    #[arg(long, value_parser = clap::value_parser!(u32).range(..=32))]
    speculate: Option<u32>,
    /// Ignore results saved by `lithium optimize`.
    #[arg(long)]
    no_tuned: bool,
}

impl ConfigArgs {
    fn request(&self) -> Request {
        Request {
            profile: self.profile,
            context: self.context,
            threads: self.threads,
            poll: self.poll,
            gpu_layers: self.gpu_layers,
            kv_type: self.kv.map(|k| match k {
                KvArg::F16 => KvType::F16,
                KvArg::Q8 => KvType::Q8,
            }),
            micro_batch: self.micro_batch,
            expert_cache: self.expert_cache,
            expert_policy: self.expert_policy,
            speculate: self.speculate,
            ..Default::default()
        }
    }
}

#[derive(Args)]
struct RunArgs {
    model: String,
    /// Answer this prompt and exit. Without it, an interactive chat starts.
    #[arg(short, long)]
    prompt: Option<String>,
    /// System message.
    #[arg(long)]
    system: Option<String>,
    /// Pass the prompt to the model as it is, without the chat template.
    #[arg(long, requires = "prompt")]
    raw: bool,
    #[arg(short = 'n', long, default_value_t = 1024)]
    max_tokens: u32,
    /// 0 always picks the most likely token.
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    #[arg(long)]
    seed: Option<u32>,
    /// Continue the conversation in this file if it exists, and save it there at the end. The file
    /// contains the conversation in readable form.
    #[arg(long, conflicts_with = "raw")]
    session: Option<PathBuf>,
    /// Print speed and memory after each answer.
    #[arg(long)]
    stats: bool,
    #[command(flatten)]
    config: ConfigArgs,
}

#[derive(Args)]
#[command(args_conflicts_with_subcommands = true)]
struct BenchArgs {
    #[command(subcommand)]
    compare: Option<BenchCmd>,
    #[arg(required = true)]
    model: Option<String>,
    #[arg(long, default_value_t = 128)]
    prompt_tokens: u32,
    #[arg(long, default_value_t = 64)]
    generate_tokens: u32,
    #[arg(long, default_value_t = 5)]
    repetitions: u32,
    #[arg(long, default_value_t = 1)]
    warmup: u32,
    /// Also generate for this many seconds and report the speed over time.
    #[arg(long, default_value_t = 0)]
    sustained: u32,
    /// Also compute perplexity on this many tokens of the built-in text.
    #[arg(long)]
    perplexity: Option<u32>,
    /// Save the JSON report to a file.
    #[arg(short, long)]
    output: Option<PathBuf>,
    #[command(flatten)]
    config: ConfigArgs,
}

#[derive(Subcommand)]
enum BenchCmd {
    /// Compare saved JSON reports with the first one.
    Compare {
        #[arg(required = true, num_args = 2..)]
        reports: Vec<PathBuf>,
    },
}

#[derive(Args)]
struct EvalArgs {
    model: String,
    /// UTF-8 text to predict.
    #[arg(long, required_unless_present = "questions")]
    text: Option<PathBuf>,
    /// Predict at most this many tokens of the text.
    #[arg(long, default_value_t = 4096)]
    tokens: usize,
    /// Multiple-choice questions, one JSON object per line:
    /// {"question": "...", "choices": ["...", "..."], "answer": 0}
    #[arg(long)]
    questions: Option<PathBuf>,
    /// Ask only the first questions of the file.
    #[arg(long)]
    limit: Option<usize>,
    #[command(flatten)]
    config: ConfigArgs,
}

#[derive(Args)]
struct ServeArgs {
    model: String,
    /// Address to listen on. Other machines can only connect if you change it.
    #[arg(long, default_value = "127.0.0.1:8088")]
    address: String,
    /// Serve /v1/embeddings (the model then needs to be an embedding model).
    #[arg(long)]
    embeddings: bool,
    /// Answer questions about your documents (.pdf, .docx, .txt, .md) on a page of their own. Text and
    /// prepared states stay in `documents` in Lithium's directory until you delete them there.
    #[arg(long, conflicts_with = "embeddings")]
    documents: bool,
    /// Most disk space for prepared states of documents.
    #[arg(long, value_parser = parse_bytes, default_value = "8G", requires = "documents")]
    documents_cache: u64,
    /// Keep the states of chats on the disk, up to this size (for example 2G), so that chats that take
    /// turns are not read again. They contain the chats in readable form and stay in `chats` in
    /// Lithium's directory, also after the server has stopped.
    #[arg(long, value_parser = parse_bytes, conflicts_with_all = ["embeddings", "documents"])]
    chats_cache: Option<u64>,
    #[command(flatten)]
    config: ConfigArgs,
}

#[derive(Subcommand)]
enum MoeCmd {
    /// Record which experts a model uses on a text.
    Trace {
        model: String,
        /// UTF-8 text file [default: the benchmark text].
        #[arg(long)]
        text: Option<PathBuf>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 512)]
        tokens: u32,
        /// Record chats instead of a text: a file with one {"label", "messages": [user messages],
        /// "tokens": length of an answer} per line. The model answers; the cache is kept between chats.
        #[arg(long, conflicts_with_all = ["text", "tokens"])]
        chats: Option<PathBuf>,
        /// Leave out the router's scores, which are most of the file, and the tokens, from which the text
        /// could be read.
        #[arg(long)]
        routing_only: bool,
        #[command(flatten)]
        config: ConfigArgs,
    },
    /// Hold recorded chats and print the text, speed and cache use of every answer, one JSON object
    /// per line. For comparing cache settings on realistic loads.
    Chats {
        model: String,
        /// File as for `trace --chats`.
        chats: PathBuf,
        #[command(flatten)]
        config: ConfigArgs,
    },
    /// Compare cache policies on a recorded trace.
    Simulate {
        trace: PathBuf,
        /// Cache sizes in percent of all experts.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "10,20,30,40,50,60,70,80,90"
        )]
        sizes: Vec<u32>,
    },
}

fn parse_bytes(s: &str) -> Result<u64, String> {
    let t = s.trim().to_ascii_uppercase();
    let t = t.trim_end_matches("IB").trim_end_matches('B');
    let (num, unit) = match t.char_indices().last() {
        Some((i, 'K')) => (&t[..i], 1u64 << 10),
        Some((i, 'M')) => (&t[..i], 1 << 20),
        Some((i, 'G')) => (&t[..i], 1 << 30),
        _ => (t, 1),
    };
    match num.trim().parse::<f64>() {
        Ok(v) if v >= 0.0 && v.is_finite() => Ok((v * unit as f64) as u64),
        _ => Err(format!("`{s}` is not a size; use for example 900M or 2.5G")),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let filter = tracing_subscriber::EnvFilter::try_from_env("LITHIUM_LOG")
        .or_else(|_| tracing_subscriber::EnvFilter::try_new(&cli.log))
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let logs = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(std::io::stderr().is_terminal())
        .with_writer(std::io::stderr);
    if cli.json {
        logs.json().init();
    } else {
        logs.init();
    }
    let json = cli.json;
    match commands::execute(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if json {
                eprintln!("{}", serde_json::json!({"error": e.to_string()}));
            } else {
                eprintln!("error: {e}");
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn arguments_are_consistent() {
        Cli::command().debug_assert();
        for ok in [
            "lithium bench m --json",
            "lithium eval m --questions q.jsonl --limit 5",
            "lithium bench compare a b",
            "lithium run m --profile low-memory --memory 900M",
            "lithium device inspect",
        ] {
            assert!(Cli::try_parse_from(ok.split(' ')).is_ok(), "{ok}");
        }
        for bad in [
            "lithium bench",
            "lithium eval m",
            "lithium bench compare a",
            "lithium run m --profile x",
        ] {
            assert!(Cli::try_parse_from(bad.split(' ')).is_err(), "{bad}");
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_bytes("900M"), Ok(900 << 20));
        assert_eq!(parse_bytes("1.5GiB"), Ok(3 << 29));
        assert_eq!(parse_bytes("42"), Ok(42));
        assert!(
            parse_bytes("-1G").is_err() && parse_bytes("x").is_err() && parse_bytes("").is_err()
        );
    }
}
