//! GGUF metadata reader.
//!
//! Model files come from the network, so every length is checked against what is left of the file
//! before anything is allocated.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use serde::Serialize;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("cannot read model file: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a GGUF file")]
    BadMagic,
    #[error("GGUF version {0} is not supported")]
    BadVersion(u32),
    #[error("corrupt GGUF file: {0}")]
    Corrupt(&'static str),
}

type Result<T> = std::result::Result<T, GgufError>;

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    /// Arrays can hold a whole vocabulary, so only their length is kept, plus the values if they
    /// are a short list of integers (some models store per-layer head counts this way).
    Array {
        len: u64,
        ints: Vec<u64>,
    },
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::I64(v) => u64::try_from(*v).ok(),
            Self::Array { ints, .. } => ints.iter().copied().max(),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Absolute offset in the file.
    pub offset: u64,
    /// Size in bytes, derived from the distance to the next tensor when the type is unknown.
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct Gguf {
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub file_size: u64,
}

/// One weight tensor that holds every expert of a layer, stored contiguously by expert.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ExpertTensor {
    pub name: String,
    pub layer: u32,
    pub offset: u64,
    pub stride: u64,
    pub experts: u32,
}

/// The facts about a model that planning needs.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ModelSummary {
    pub architecture: String,
    pub name: Option<String>,
    pub quantization: String,
    pub license: Option<String>,
    pub file_size: u64,
    pub weight_bytes: u64,
    pub expert_bytes: u64,
    /// Size of [`Gguf::lookup_tensor`].
    pub lookup_bytes: u64,
    pub layers: u32,
    /// Layers with a KV cache. The others, in hybrid models, keep a state of fixed size.
    pub attention_layers: u32,
    /// Bytes of the fixed-size state.
    pub recurrent_bytes: u64,
    pub embedding: u32,
    pub heads: u32,
    pub heads_kv: u32,
    pub head_dim: u32,
    pub context_train: u32,
    pub experts: u32,
    pub experts_used: u32,
    /// Largest total expert size of one layer.
    pub max_layer_expert_bytes: u64,
    pub shards: u32,
    pub has_chat_template: bool,
}

impl ModelSummary {
    pub fn is_moe(&self) -> bool {
        self.expert_bytes > 0
    }
    /// Elements in one of the two KV tensors, for `ctx` tokens over all layers.
    pub fn kv_elements(&self, ctx: u32) -> u64 {
        u64::from(self.attention_layers)
            * u64::from(self.heads_kv)
            * u64::from(self.head_dim)
            * u64::from(ctx)
    }
    /// Weight bytes read to generate one token: all dense weights and the routed experts.
    pub fn bytes_per_token(&self) -> u64 {
        let dense = self.weight_bytes - self.expert_bytes;
        if self.experts == 0 {
            return self.weight_bytes;
        }
        dense + self.expert_bytes / u64::from(self.experts) * u64::from(self.experts_used)
    }
}

/// (elements per block, bytes per block) of a ggml type.
pub fn type_layout(t: u32) -> Option<(u64, u64)> {
    Some(match t {
        0 | 26 => (1, 4),
        1 | 25 | 30 => (1, 2),
        24 | 43 => (1, 1),
        27 | 28 => (1, 8),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        29 => (256, 56),
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        143 => (128, 28),
        _ => return None,
    })
}

fn file_type_name(ftype: u64) -> &'static str {
    match ftype {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        30 => "IQ4_XS",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        143 => "PTQ1_0",
        _ => "unknown",
    }
}

const MAX_STRING: u64 = 16 << 20;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_KV: u64 = 1 << 16;

struct Reader<R> {
    inner: R,
    pos: u64,
    len: u64,
}

impl<R: Read + Seek> Reader<R> {
    fn need(&self, n: u64) -> Result<()> {
        if n > self.len - self.pos {
            return Err(GgufError::Corrupt("length exceeds file size"));
        }
        Ok(())
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.need(N as u64)?;
        let mut b = [0; N];
        self.inner.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_STRING {
            return Err(GgufError::Corrupt("string too long"));
        }
        self.need(n)?;
        let mut b = vec![0; n as usize];
        self.inner.read_exact(&mut b)?;
        self.pos += n;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        self.need(n)?;
        // Unlike `seek`, this keeps the read buffer; `need` bounds n by the file size, which fits i64.
        self.inner.seek_relative(n as i64)?;
        self.pos += n;
        Ok(())
    }
    fn scalar(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U64(self.bytes::<1>()?[0].into()),
            1 => Value::I64(i8::from_le_bytes(self.bytes()?).into()),
            2 => Value::U64(u16::from_le_bytes(self.bytes()?).into()),
            3 => Value::I64(i16::from_le_bytes(self.bytes()?).into()),
            4 => Value::U64(self.u32()?.into()),
            5 => Value::I64(i32::from_le_bytes(self.bytes()?).into()),
            6 => Value::F64(f32::from_le_bytes(self.bytes()?).into()),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.bytes()?)),
            12 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            _ => return Err(GgufError::Corrupt("unknown value type")),
        })
    }
    fn value(&mut self) -> Result<Value> {
        let ty = self.u32()?;
        if ty != 9 {
            return self.scalar(ty);
        }
        let (elem, len) = (self.u32()?, self.u64()?);
        let width = match elem {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                self.need(
                    len.checked_mul(8)
                        .ok_or(GgufError::Corrupt("array overflow"))?,
                )?;
                for _ in 0..len {
                    let n = self.u64()?;
                    self.skip(n)?;
                }
                return Ok(Value::Array { len, ints: vec![] });
            }
            _ => return Err(GgufError::Corrupt("unsupported array type")),
        };
        let total = len
            .checked_mul(width)
            .ok_or(GgufError::Corrupt("array overflow"))?;
        self.need(total)?;
        let is_int = matches!(elem, 0..=5 | 10 | 11);
        if !is_int || len > 1024 {
            self.skip(total)?;
            return Ok(Value::Array { len, ints: vec![] });
        }
        let mut ints = Vec::with_capacity(len as usize);
        for _ in 0..len {
            ints.push(self.scalar(elem)?.as_u64().unwrap_or(0));
        }
        Ok(Value::Array { len, ints })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Self::parse(BufReader::with_capacity(1 << 16, file), len)
    }

    pub fn parse<R: Read + Seek>(inner: R, len: u64) -> Result<Self> {
        let mut r = Reader { inner, pos: 0, len };
        if &r.bytes::<4>().map_err(|_| GgufError::BadMagic)? != b"GGUF" {
            return Err(GgufError::BadMagic);
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(GgufError::BadVersion(version));
        }
        let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
        if n_tensors > MAX_TENSORS || n_kv > MAX_KV {
            return Err(GgufError::Corrupt("implausible item count"));
        }
        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            metadata.insert(key, r.value()?);
        }
        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 4 {
                return Err(GgufError::Corrupt("tensor has more than 4 dimensions"));
            }
            let dims = (0..n_dims).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let (ggml_type, offset) = (r.u32()?, r.u64()?);
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                size: 0,
            });
        }
        let align = metadata
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32);
        if !align.is_power_of_two() || align > 1 << 20 {
            return Err(GgufError::Corrupt("bad alignment"));
        }
        let base = r.pos.next_multiple_of(align);
        for t in &mut tensors {
            t.offset = t
                .offset
                .checked_add(base)
                .ok_or(GgufError::Corrupt("tensor offset overflow"))?;
        }
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_by_key(|&i| tensors[i].offset);
        let mut end = len;
        for &i in order.iter().rev() {
            let t = &mut tensors[i];
            let gap = end
                .checked_sub(t.offset)
                .ok_or(GgufError::Corrupt("tensor data outside file"))?;
            let exact = match type_layout(t.ggml_type) {
                Some((block, bytes)) => Some(
                    t.dims
                        .iter()
                        .try_fold(1u64, |a, &d| a.checked_mul(d))
                        .and_then(|n| (n / block).checked_mul(bytes))
                        .ok_or(GgufError::Corrupt("tensor size overflow"))?,
                ),
                None => None,
            };
            t.size = exact.unwrap_or(gap);
            if t.size > gap {
                return Err(GgufError::Corrupt("tensor data truncated or overlapping"));
            }
            end = t.offset;
        }
        Ok(Self {
            version,
            metadata,
            tensors,
            file_size: len,
        })
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key)?.as_str()
    }

    pub fn architecture(&self) -> &str {
        self.str("general.architecture").unwrap_or("unknown")
    }

    fn arch_u32(&self, key: &str) -> Option<u32> {
        let full = format!("{}.{key}", self.architecture());
        u32::try_from(self.metadata.get(&full)?.as_u64()?).ok()
    }

    /// Weight tensors that can be cached expert by expert.
    pub fn expert_tensors(&self) -> Vec<ExpertTensor> {
        self.tensors
            .iter()
            .filter_map(|t| {
                let rest = t.name.strip_prefix("blk.")?;
                let (layer, rest) = rest.split_once('.')?;
                if !matches!(
                    rest,
                    "ffn_up_exps.weight"
                        | "ffn_down_exps.weight"
                        | "ffn_gate_exps.weight"
                        | "ffn_gate_up_exps.weight"
                ) {
                    return None;
                }
                let &[_, _, experts] = t.dims.as_slice() else {
                    return None;
                };
                if experts == 0 || t.size % experts != 0 {
                    return None;
                }
                Some(ExpertTensor {
                    name: t.name.clone(),
                    layer: layer.parse().ok()?,
                    offset: t.offset,
                    stride: t.size / experts,
                    experts: u32::try_from(experts).ok()?,
                })
            })
            .collect()
    }

    /// The table with a row for each token of the vocabulary, if an evaluation reads only the rows of
    /// its own tokens. Then the table need not be in memory: the OS can read the rows from a file
    /// mapping. Models without an output matrix of their own read the whole table for every token.
    pub fn lookup_tensor(&self) -> Option<&TensorInfo> {
        let find = |name: &str| self.tensors.iter().find(|t| t.name == name);
        find("output.weight")?;
        find("token_embd.weight").filter(|t| cfg!(unix) && t.size > 0)
    }

    /// Memory per token of a batch that ggml's threads need to multiply with experts, apart from the
    /// buffers that llama.cpp reports: a list of rows for each expert, and the input in 8 bits.
    pub fn expert_work_bytes(&self) -> u64 {
        let used = u64::from(self.summary().experts_used);
        let input = self.tensors.iter().filter(|t| t.name.contains("_exps."));
        let bytes = |t: &TensorInfo| {
            let row = t.dims.first().copied().unwrap_or(0);
            let all = t.dims.iter().product::<u64>().max(1);
            // The output matrix works on the result of each chosen expert.
            let rows = if t.name.contains("ffn_down") { used } else { 1 };
            let experts = t.dims.last().copied().unwrap_or(0);
            // Blocks of 256 values have 292 bytes. Weights that are not quantized keep their type.
            let row = (row.saturating_mul(292) / 256).max(row.saturating_mul(t.size / all));
            let list = experts.saturating_mul(used).saturating_mul(8);
            rows.saturating_mul(row).saturating_add(list)
        };
        input.map(bytes).max().unwrap_or(0)
    }

    /// State of one linear-attention layer: a matrix per head and the tail of a convolution.
    fn state_bytes(&self) -> u64 {
        let ssm = |k: &str| u64::from(self.arch_u32(&format!("ssm.{k}")).unwrap_or(0));
        let (key, inner) = (ssm("state_size"), ssm("inner_size"));
        let tail = ssm("conv_kernel").saturating_sub(1);
        4 * (key * inner + tail * (inner + 2 * key * ssm("group_count")))
    }

    pub fn summary(&self) -> ModelSummary {
        let weight_bytes = self.tensors.iter().map(|t| t.size).sum();
        let experts = self.expert_tensors();
        let mut per_layer: BTreeMap<u32, u64> = BTreeMap::new();
        for t in &experts {
            *per_layer.entry(t.layer).or_default() += t.stride * u64::from(t.experts);
        }
        let embedding = self.arch_u32("embedding_length").unwrap_or(0);
        let heads = self.arch_u32("attention.head_count").unwrap_or(0);
        let layers = self.arch_u32("block_count").unwrap_or(0);
        // Hybrid models of the Qwen family use attention in every n-th layer.
        let attention_layers = match self.arch_u32("full_attention_interval") {
            Some(n) if n > 1 => layers / n,
            _ => layers,
        };
        ModelSummary {
            architecture: self.architecture().to_owned(),
            name: self.str("general.name").map(str::to_owned),
            quantization: self
                .metadata
                .get("general.file_type")
                .and_then(Value::as_u64)
                .map_or("unknown", file_type_name)
                .to_owned(),
            license: self.str("general.license").map(str::to_owned),
            file_size: self.file_size,
            weight_bytes,
            expert_bytes: per_layer.values().sum(),
            lookup_bytes: self.lookup_tensor().map_or(0, |t| t.size),
            layers,
            attention_layers,
            recurrent_bytes: u64::from(layers - attention_layers) * self.state_bytes(),
            embedding,
            heads,
            heads_kv: self.arch_u32("attention.head_count_kv").unwrap_or(heads),
            head_dim: self
                .arch_u32("attention.key_length")
                .unwrap_or(embedding / heads.max(1)),
            context_train: self.arch_u32("context_length").unwrap_or(0),
            experts: self.arch_u32("expert_count").unwrap_or(0),
            experts_used: self.arch_u32("expert_used_count").unwrap_or(0),
            max_layer_expert_bytes: per_layer.values().copied().max().unwrap_or(0),
            shards: self
                .metadata
                .get("split.count")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .clamp(1, 1 << 16) as u32,
            has_chat_template: self.metadata.contains_key("tokenizer.chat_template"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, SeekFrom};

    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend((v.len() as u64).to_le_bytes());
        out.extend(v.as_bytes());
    }

    fn sample() -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "toy");
        for (k, v) in [("toy.expert_count", 4u32), ("toy.expert_used_count", 2)] {
            s(&mut b, k);
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        s(&mut b, "a");
        s(&mut b, "bc");
        for (name, dims, off) in [
            ("blk.3.ffn_up_exps.weight", vec![8u64, 2, 4], 0u64),
            ("output.weight", vec![8, 2], 256),
        ] {
            s(&mut b, name);
            b.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(0u32.to_le_bytes());
            b.extend(off.to_le_bytes());
        }
        b.resize(b.len().next_multiple_of(32) + 256 + 64, 0);
        b
    }

    fn parse(b: &[u8]) -> Result<Gguf> {
        Gguf::parse(Cursor::new(b), b.len() as u64)
    }

    /// A vocabulary has a hundred thousand strings to skip. Each one must not cost a read of the file.
    #[test]
    fn skipping_strings_keeps_the_buffer() {
        struct Counted<'a>(Cursor<&'a [u8]>, &'a std::cell::Cell<u32>);
        impl Read for Counted<'_> {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                self.1.set(self.1.get() + 1);
                self.0.read(b)
            }
        }
        impl Seek for Counted<'_> {
            fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
                self.0.seek(to)
            }
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(10_000u64.to_le_bytes());
        (0..10_000).for_each(|_| s(&mut b, "word"));
        let reads = std::cell::Cell::new(0);
        let file = Counted(Cursor::new(&b), &reads);
        let r = std::io::BufReader::with_capacity(1 << 16, file);
        Gguf::parse(r, b.len() as u64).unwrap();
        assert!(reads.get() <= 4, "{} reads", reads.get());
    }

    /// Model files come from strangers: whatever they contain, the reader must return, not panic.
    #[test]
    fn mutations_never_panic() {
        let good = sample();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 16) as usize % n
        };
        let extremes = [0, 1, 0x7f, 0x80, 0xff];
        let mut accepted = 0;
        for _ in 0..200_000 {
            let mut b = good.clone();
            for _ in 0..=random(3) {
                let at = random(b.len());
                // Whole fields of one value reach the limits of lengths, counts and offsets.
                let width = [1, 4, 8][random(3)].min(b.len() - at);
                let value = if random(2) == 0 {
                    extremes[random(extremes.len())]
                } else {
                    random(256) as u8
                };
                b[at..at + width].fill(value);
            }
            if random(8) == 0 {
                b.truncate(random(b.len()));
            }
            if let Ok(g) = parse(&b) {
                accepted += 1;
                g.expert_tensors();
                g.expert_work_bytes();
                let s = g.summary();
                s.kv_elements(4096);
            }
        }
        assert!(accepted > 1000, "{accepted}");
    }

    #[test]
    fn reads_experts_and_sizes() {
        let g = parse(&sample()).unwrap();
        let e = g.expert_tensors();
        assert_eq!(
            (e.len(), e[0].layer, e[0].stride, e[0].experts),
            (1, 3, 64, 4)
        );
        let m = g.summary();
        assert_eq!((m.weight_bytes, m.expert_bytes), (320, 256));
        assert_eq!(m.bytes_per_token(), 64 + 128);
        assert!(m.is_moe());
        // An input row of 8 floats, and a list for 4 experts, 2 of which are used.
        assert_eq!(g.expert_work_bytes(), 8 * 4 + 4 * 2 * 8);
    }

    #[test]
    fn only_an_untied_table_can_stay_in_the_file() {
        let mut g = parse(&sample()).unwrap();
        assert_eq!(g.summary().lookup_bytes, 0);
        g.tensors.push(TensorInfo {
            name: "token_embd.weight".into(),
            dims: vec![8, 3],
            ggml_type: 0,
            offset: 0,
            size: 96,
        });
        assert_eq!(g.summary().lookup_bytes, if cfg!(unix) { 96 } else { 0 });
        g.tensors.retain(|t| t.name != "output.weight");
        assert_eq!(g.summary().lookup_bytes, 0);
    }

    #[test]
    fn every_truncation_is_an_error() {
        let b = sample();
        for n in 0..b.len() {
            assert!(parse(&b[..n]).is_err(), "accepted {n} of {} bytes", b.len());
        }
    }
}
