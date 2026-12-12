//! Model anatomy: a model's tensors grouped into the subsystems the placement
//! UI shows (attention, routed experts, embeddings, ...), with their sizes per
//! layer, plus the shape needed to size the KV cache.
//!
//! Grouping goes by llama.cpp's tensor naming, which is shared across
//! architectures (`token_embd`, `blk.N.attn_*`, `blk.N.ffn_*_exps`, ...), so it
//! works beyond the MVP's Qwen3 families. [`Anatomy::is_supported`] says
//! whether the architecture is one we've checked.

#![forbid(unsafe_code)]

use aie_gguf::{GgmlType, Gguf};
use std::collections::BTreeMap;
use std::fmt;

/// Architectures whose anatomy has been checked against real files.
pub const SUPPORTED_ARCHITECTURES: &[&str] = &["qwen3", "qwen3moe"];

/// A placeable part of a model.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Subsystem {
    /// Token embeddings (`token_embd`).
    Embeddings,
    /// Attention projections (`attn_q/k/v/output`).
    Attention,
    /// Normalisation weights inside layers (`attn_norm`, `ffn_norm`, `attn_q_norm`, ...).
    Norms,
    /// The MoE router (`ffn_gate_inp`, `exp_probs_b`).
    Router,
    /// Routed experts (`ffn_*_exps`).
    RoutedExperts,
    /// Shared experts (`ffn_*_shexp`).
    SharedExperts,
    /// The feed-forward block of a dense layer (`ffn_gate/up/down`).
    DenseFfn,
    /// Final norm and output projection (`output_norm`, `output`).
    OutputHead,
    /// Anything else (rope tables, unknown tensors).
    Other,
}

impl Subsystem {
    pub const ALL: [Subsystem; 9] = [
        Subsystem::Embeddings,
        Subsystem::Attention,
        Subsystem::Norms,
        Subsystem::Router,
        Subsystem::RoutedExperts,
        Subsystem::SharedExperts,
        Subsystem::DenseFfn,
        Subsystem::OutputHead,
        Subsystem::Other,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Subsystem::Embeddings => "embeddings",
            Subsystem::Attention => "attention",
            Subsystem::Norms => "norms",
            Subsystem::Router => "router",
            Subsystem::RoutedExperts => "routed experts",
            Subsystem::SharedExperts => "shared experts",
            Subsystem::DenseFfn => "dense ffn",
            Subsystem::OutputHead => "output head",
            Subsystem::Other => "other",
        }
    }
}

impl fmt::Display for Subsystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Which subsystem a tensor belongs to, and its layer if it's inside one.
pub fn classify(name: &str) -> (Subsystem, Option<u32>) {
    if let Some(rest) = name.strip_prefix("blk.") {
        let mut parts = rest.splitn(2, '.');
        let layer = parts.next().and_then(|l| l.parse().ok());
        let base = parts.next().unwrap_or("");
        let s = if base.contains("_exps") {
            Subsystem::RoutedExperts
        } else if base.contains("_shexp") {
            Subsystem::SharedExperts
        } else if base.starts_with("ffn_gate_inp") || base.starts_with("exp_probs") {
            Subsystem::Router
        } else if base.contains("norm") {
            Subsystem::Norms
        } else if base.starts_with("attn_") {
            Subsystem::Attention
        } else if base.starts_with("ffn_") {
            Subsystem::DenseFfn
        } else {
            Subsystem::Other
        };
        return (s, layer);
    }
    let s = if name.starts_with("token_embd") {
        Subsystem::Embeddings
    } else if name.starts_with("output") {
        Subsystem::OutputHead
    } else {
        Subsystem::Other
    };
    (s, None)
}

/// One tensor, placed in the anatomy.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: String,
    pub subsystem: Subsystem,
    pub layer: Option<u32>,
    pub ty: GgmlType,
    pub bytes: u64,
}

/// What the KV cache's size depends on.
///
/// `layers` counts only the layers with attention K/V. Hybrid models
/// (Qwen3-Next, Qwen 4, LFM2, Nemotron-H, Granite hybrid) have K/V in a few
/// layers and a fixed-size recurrent state in the rest ([`RecurrentShape`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KvShape {
    /// Layers with a KV cache.
    pub layers: u32,
    /// KV heads of those layers (the largest, if they differ).
    pub kv_heads: u32,
    pub key_len: u32,
    pub value_len: u32,
}

impl KvShape {
    /// Bytes of KV cache per token of context, for a cache element type of
    /// `elem_bytes` (2 for f16, the default).
    pub fn bytes_per_token(&self, elem_bytes: u64) -> u64 {
        u64::from(self.layers)
            * u64::from(self.kv_heads)
            * u64::from(self.key_len + self.value_len)
            * elem_bytes
    }

    /// Bytes of KV cache for a context of `n_ctx` tokens.
    pub fn bytes(&self, n_ctx: u64, elem_bytes: u64) -> u64 {
        self.bytes_per_token(elem_bytes) * n_ctx
    }
}

/// The recurrent (SSM / linear-attention / short-convolution) state of a
/// hybrid model's other layers: a fixed size per sequence, not per token,
/// and kept in f32 by llama.cpp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RecurrentShape {
    /// Layers with recurrent state instead of a KV cache.
    pub layers: u32,
    /// Bytes of state per layer for one sequence.
    pub bytes_per_layer: u64,
}

/// Mixture-of-experts shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MoeShape {
    pub experts: u32,
    pub experts_used: u32,
}

/// Errors building an anatomy.
#[derive(Debug, PartialEq)]
pub enum Error {
    NoArchitecture,
    MissingKey(String),
    /// A tensor names a layer at or beyond `block_count`.
    LayerOutOfRange {
        tensor: String,
        layer: u32,
        layers: u32,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NoArchitecture => write!(f, "general.architecture is missing"),
            Error::MissingKey(k) => write!(f, "metadata key {k} is missing"),
            Error::LayerOutOfRange {
                tensor,
                layer,
                layers,
            } => {
                write!(
                    f,
                    "tensor {tensor} is in layer {layer}, but the model has {layers} layers"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

/// A model broken into placeable parts.
#[derive(Clone, Debug)]
pub struct Anatomy {
    pub architecture: String,
    pub layers: u32,
    pub embedding_len: Option<u64>,
    pub context_train: Option<u64>,
    pub moe: Option<MoeShape>,
    /// `None` if the metadata doesn't describe attention heads.
    pub kv: Option<KvShape>,
    /// KV heads per layer (index = layer); 0 where a layer has no KV cache.
    /// Empty when `kv` is `None`.
    pub kv_heads_by_layer: Vec<u32>,
    /// Hybrid models: the state of the layers without a KV cache.
    pub recurrent: Option<RecurrentShape>,
    /// Every tensor, in file order.
    pub parts: Vec<Part>,
}

impl Anatomy {
    pub fn from_gguf(g: &Gguf) -> Result<Anatomy, Error> {
        let arch = g.architecture().ok_or(Error::NoArchitecture)?.to_string();
        let key = |s: &str| g.arch_u64(s);
        let layers = key("block_count")
            .ok_or_else(|| Error::MissingKey(format!("{arch}.block_count")))?
            as u32;

        let moe = match (key("expert_count"), key("expert_used_count")) {
            (Some(e), Some(u)) if e > 0 => Some(MoeShape {
                experts: e as u32,
                experts_used: u as u32,
            }),
            _ => None,
        };

        let mut parts = Vec::with_capacity(g.tensors.len());
        for t in &g.tensors {
            let (subsystem, layer) = classify(&t.name);
            if let Some(l) = layer
                && l >= layers
            {
                return Err(Error::LayerOutOfRange {
                    tensor: t.name.clone(),
                    layer: l,
                    layers,
                });
            }
            parts.push(Part {
                name: t.name.clone(),
                subsystem,
                layer,
                ty: t.ty,
                bytes: t.size,
            });
        }

        let (kv, kv_heads_by_layer) = match kv_layout(g, layers, &parts) {
            Some((shape, by_layer)) => (Some(shape), by_layer),
            None => (None, Vec::new()),
        };
        let recurrent = kv.and_then(|kv| {
            let layers = layers - kv.layers;
            let bytes_per_layer = recurrent_state_bytes(g)?;
            (layers > 0).then_some(RecurrentShape {
                layers,
                bytes_per_layer,
            })
        });

        Ok(Anatomy {
            architecture: arch,
            layers,
            embedding_len: key("embedding_length"),
            context_train: key("context_length"),
            moe,
            kv,
            kv_heads_by_layer,
            recurrent,
            parts,
        })
    }

    /// Bytes of KV cache that `layer` needs for `n_ctx` tokens with a cache
    /// element of `elem_bytes`; 0 for a layer without one.
    pub fn kv_bytes(&self, layer: u32, n_ctx: u64, elem_bytes: u64) -> u64 {
        let (Some(kv), Some(&heads)) = (self.kv, self.kv_heads_by_layer.get(layer as usize)) else {
            return 0;
        };
        u64::from(heads) * u64::from(kv.key_len + kv.value_len) * elem_bytes * n_ctx
    }

    /// Bytes of recurrent state that `layer` needs for one sequence; 0 for a
    /// layer with a KV cache instead.
    pub fn recurrent_bytes(&self, layer: u32) -> u64 {
        match (self.recurrent, self.kv_heads_by_layer.get(layer as usize)) {
            (Some(r), Some(0)) => r.bytes_per_layer,
            _ => 0,
        }
    }

    pub fn is_supported(&self) -> bool {
        SUPPORTED_ARCHITECTURES.contains(&self.architecture.as_str())
    }

    pub fn is_moe(&self) -> bool {
        self.moe.is_some()
    }

    /// Total weight bytes.
    pub fn total_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.bytes).sum()
    }

    /// Bytes per subsystem (subsystems with no tensors are left out).
    pub fn subsystem_bytes(&self) -> BTreeMap<Subsystem, u64> {
        let mut m = BTreeMap::new();
        for p in &self.parts {
            *m.entry(p.subsystem).or_insert(0) += p.bytes;
        }
        m
    }

    /// Bytes of one subsystem in each layer (index = layer). Zero where a layer
    /// has none of it.
    pub fn layer_bytes(&self, s: Subsystem) -> Vec<u64> {
        let mut v = vec![0; self.layers as usize];
        for p in self.parts.iter().filter(|p| p.subsystem == s) {
            if let Some(l) = p.layer {
                v[l as usize] += p.bytes;
            }
        }
        v
    }

    /// Bytes of one expert in one layer: the layer's routed-expert bytes
    /// divided by the expert count. `None` for dense models.
    pub fn bytes_per_expert(&self, layer: u32) -> Option<u64> {
        let moe = self.moe?;
        let b = *self
            .layer_bytes(Subsystem::RoutedExperts)
            .get(layer as usize)?;
        Some(b / u64::from(moe.experts))
    }

    /// The parts of one subsystem.
    pub fn parts_of(&self, s: Subsystem) -> impl Iterator<Item = &Part> {
        self.parts.iter().filter(move |p| p.subsystem == s)
    }
}

/// Whether a layer's tensors include attention K/V projections. Qwen3-Next's
/// linear-attention layers have a fused `attn_qkv` too, so a fused projection
/// counts only in a layer without recurrent (`ssm_*`, `shortconv`) tensors.
fn layer_has_kv(names: &[&str]) -> bool {
    let recurrent = names
        .iter()
        .any(|n| n.starts_with("ssm_") || n.starts_with("shortconv") || n.starts_with("time_mix"));
    names.iter().any(|n| {
        n.starts_with("attn_k.")
            || n.starts_with("attn_v.")
            || n.starts_with("attn_k_b")
            || n.starts_with("attn_kv_a_mqa")
            || (n.starts_with("attn_qkv") && !recurrent)
    })
}

/// The KV cache's shape, and KV heads per layer. Per-layer `head_count_kv`
/// arrays (LFM2 writes 0 for its convolution layers) are used as given.
/// Otherwise every layer has the scalar count, except, when the tensor
/// table shows K/V projections in only some layers, the others.
fn kv_layout(g: &Gguf, layers: u32, parts: &[Part]) -> Option<(KvShape, Vec<u32>)> {
    let key = |s: &str| g.arch_u64(s);
    let arch = g.architecture()?;
    let heads = key("attention.head_count")?;
    let head_dim = key("embedding_length").map(|e| e / heads.max(1));
    let kv_key = g.get(&format!("{arch}.attention.head_count_kv"));
    let mut by_layer: Vec<u32> = match kv_key.and_then(|v| v.as_array()) {
        Some(a) => (0..layers as usize)
            .map(|l| a.get(l).and_then(|v| v.as_u64()).unwrap_or(0) as u32)
            .collect(),
        None => {
            let n = kv_key.and_then(|v| v.as_u64()).unwrap_or(heads) as u32;
            vec![n; layers as usize]
        }
    };
    if kv_key.and_then(|v| v.as_array()).is_none() {
        let mut names: Vec<Vec<&str>> = vec![Vec::new(); layers as usize];
        for p in parts {
            if let Some(l) = p.layer {
                let base = p.name.splitn(3, '.').nth(2).unwrap_or("");
                names[l as usize].push(base);
            }
        }
        let with_kv: Vec<bool> = names.iter().map(|n| layer_has_kv(n)).collect();
        // A header without a tensor table (or an unknown naming) says
        // nothing: keep every layer rather than estimate no cache at all.
        if with_kv.iter().any(|&b| b) {
            for (h, kv) in by_layer.iter_mut().zip(with_kv) {
                if !kv {
                    *h = 0;
                }
            }
        }
    }
    Some((
        KvShape {
            layers: by_layer.iter().filter(|&&h| h > 0).count() as u32,
            kv_heads: by_layer.iter().copied().max().unwrap_or(0),
            key_len: key("attention.key_length").or(head_dim).unwrap_or(0) as u32,
            value_len: key("attention.value_length").or(head_dim).unwrap_or(0) as u32,
        },
        by_layer,
    ))
}

/// Bytes of recurrent state per layer for one sequence, in f32, as
/// llama.cpp's `n_embd_r() + n_embd_s()` computes it for Mamba-style SSMs
/// (and the gated delta nets of Qwen3-Next and Qwen 4, which use the same
/// keys) and for LFM2's short convolutions. `None` if the model has neither.
fn recurrent_state_bytes(g: &Gguf) -> Option<u64> {
    let key = |s: &str| g.arch_u64(s);
    if let Some(l_cache) = key("shortconv.l_cache") {
        return Some(key("embedding_length")? * l_cache.saturating_sub(1) * 4);
    }
    let inner = key("ssm.inner_size")?;
    let state = key("ssm.state_size").unwrap_or(0);
    let conv = key("ssm.conv_kernel").unwrap_or(0).saturating_sub(1);
    let groups = key("ssm.group_count").unwrap_or(0);
    let r = conv * (inner + 2 * groups * state);
    let s = state * inner;
    Some((r + s) * 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification() {
        use Subsystem::*;
        let cases = [
            ("token_embd.weight", Embeddings, None),
            ("blk.3.attn_q.weight", Attention, Some(3)),
            ("blk.3.attn_output.weight", Attention, Some(3)),
            ("blk.3.attn_q_norm.weight", Norms, Some(3)),
            ("blk.3.attn_norm.weight", Norms, Some(3)),
            ("blk.12.ffn_norm.weight", Norms, Some(12)),
            ("blk.0.ffn_gate_inp.weight", Router, Some(0)),
            ("blk.0.exp_probs_b.bias", Router, Some(0)),
            ("blk.0.ffn_up_exps.weight", RoutedExperts, Some(0)),
            ("blk.0.ffn_gate_inp_shexp.weight", SharedExperts, Some(0)),
            ("blk.0.ffn_down_shexp.weight", SharedExperts, Some(0)),
            ("blk.0.ffn_gate.weight", DenseFfn, Some(0)),
            ("output.weight", OutputHead, None),
            ("output_norm.weight", OutputHead, None),
            ("rope_freqs.weight", Other, None),
        ];
        for (name, s, l) in cases {
            assert_eq!(classify(name), (s, l), "{name}");
        }
    }

    #[test]
    fn kv_bytes() {
        let kv = KvShape {
            layers: 48,
            kv_heads: 4,
            key_len: 128,
            value_len: 128,
        };
        assert_eq!(kv.bytes_per_token(2), 48 * 4 * 256 * 2);
        assert_eq!(kv.bytes(4096, 2), 384 << 20);
    }
}
