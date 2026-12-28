use criterion::{
    Criterion, Throughput,
    measurement::{Measurement, ValueFormatter},
};
use fearless_simd::{Level, Simd, dispatch, prelude::*};
use rand::RngExt;
use rayon::prelude::*;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::process;
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

static SIMD_LEVEL: OnceLock<Level> = OnceLock::new();

struct TokenMeasurement;
struct TokenFormatter;

static TOKEN_FORMATTER: TokenFormatter = TokenFormatter;

impl Measurement for TokenMeasurement {
    type Intermediate = Instant;
    type Value = Duration;

    fn start(&self) -> Self::Intermediate {
        Instant::now()
    }

    fn end(&self, start: Self::Intermediate) -> Self::Value {
        start.elapsed()
    }

    fn add(&self, left: &Self::Value, right: &Self::Value) -> Self::Value {
        *left + *right
    }

    fn zero(&self) -> Self::Value {
        Duration::ZERO
    }

    fn to_f64(&self, value: &Self::Value) -> f64 {
        value.as_nanos() as f64
    }

    fn formatter(&self) -> &dyn ValueFormatter {
        &TOKEN_FORMATTER
    }
}

impl ValueFormatter for TokenFormatter {
    fn scale_values(&self, typical_value: f64, values: &mut [f64]) -> &'static str {
        let (scale, unit) = if typical_value >= 1_000_000_000.0 {
            (1_000_000_000.0, "s")
        } else if typical_value >= 1_000_000.0 {
            (1_000_000.0, "ms")
        } else if typical_value >= 1_000.0 {
            (1_000.0, "us")
        } else {
            (1.0, "ns")
        };
        values.iter_mut().for_each(|value| *value /= scale);
        unit
    }

    // Convert throughput to tokens/s
    fn scale_throughputs(
        &self,
        _typical_value: f64,
        throughput: &Throughput,
        values: &mut [f64],
    ) -> &'static str {
        let (count, unit) = match throughput {
            Throughput::Bits(count) => (*count as f64, "bit/s"),
            Throughput::Bytes(count) | Throughput::BytesDecimal(count) => (*count as f64, "B/s"),
            Throughput::Elements(count)
            | Throughput::ElementsAndBytes {
                elements: count, ..
            } => (*count as f64, "tok/s"),
        };
        values
            .iter_mut()
            .for_each(|value| *value = count * 1_000_000_000.0 / *value);
        unit
    }

    fn scale_for_machines(&self, _values: &mut [f64]) -> &'static str {
        "ns"
    }
}

// One table of numbers from a safetensors file.
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

// Model configuration parameters
// GPT-2 config also has "vocab_size" but we don't need it for inference.
// Since these are all usize, cloning is fine
#[derive(Copy, Clone)]
struct GPT2Config {
    num_heads: usize,
    num_embeddings: usize,
    num_layers: usize,
    num_positions: usize,
}

// Basic KV-cache to avoid recomputing keys and values for previous tokens (since they stay the same)
// This is essential for efficient inference
// Layout: [layer][head][position][head_dimension].
struct KVCache {
    keys: Vec<Vec<Vec<f32>>>,
    values: Vec<Vec<Vec<f32>>>,
    lengths: Vec<Vec<usize>>,
    head_dim: usize,
}

impl KVCache {
    fn new(
        num_layers: usize,
        num_heads: usize,
        num_embeddings: usize,
        num_positions: usize,
    ) -> Self {
        let head_dim = num_embeddings / num_heads;
        Self {
            keys: (0..num_layers)
                .map(|_| {
                    (0..num_heads)
                        .map(|_| Vec::with_capacity(num_positions * head_dim))
                        .collect()
                })
                .collect(),
            values: (0..num_layers)
                .map(|_| {
                    (0..num_heads)
                        .map(|_| Vec::with_capacity(num_positions * head_dim))
                        .collect()
                })
                .collect(),
            lengths: vec![vec![0; num_heads]; num_layers],
            head_dim,
        }
    }

    fn push(&mut self, layer: usize, head: usize, key: &[f32], value: &[f32]) {
        assert_eq!(key.len(), self.head_dim);
        assert_eq!(value.len(), self.head_dim);
        self.keys[layer][head].extend_from_slice(key);
        self.values[layer][head].extend_from_slice(value);
        self.lengths[layer][head] += 1;
    }

    fn key(&self, layer: usize, head: usize, position: usize) -> &[f32] {
        let start = position * self.head_dim;
        &self.keys[layer][head][start..start + self.head_dim]
    }

    fn value(&self, layer: usize, head: usize, position: usize) -> &[f32] {
        let start = position * self.head_dim;
        &self.values[layer][head][start..start + self.head_dim]
    }

    fn len(&self, layer: usize, head: usize) -> usize {
        self.lengths[layer][head]
    }
}

/*
   Helpers
*/

// Reads every tensor in a safetensors file, with all of its numbers.
fn load_tensors(path: &str) -> HashMap<String, Tensor> {
    let file = fs::read(path).unwrap_or_else(|err| {
        eprintln!("failed to read {path}: {err}");
        process::exit(1);
    });
    if file.len() < 8 {
        eprintln!("invalid safetensors file: missing header length");
        process::exit(1);
    }
    let header_len = u64::from_le_bytes(file[0..8].try_into().unwrap()) as usize;
    if header_len > file.len().saturating_sub(8) {
        eprintln!("invalid safetensors file: header extends past end of file");
        process::exit(1);
    }
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&file[8..8 + header_len]).unwrap();
    let data = &file[8 + header_len..];

    let mut tensors = HashMap::new();
    for (name, info) in &header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"].as_str().unwrap().to_string();
        let shape: Vec<u64> = info["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|dim| dim.as_u64().unwrap())
            .collect();
        let offsets = info["data_offsets"].as_array().unwrap();
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;

        let values: Vec<f32> = data[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| {
                let bits = u32::from_le_bytes(*chunk);
                match dtype.as_str() {
                    "F32" => f32::from_bits(bits),
                    "I32" => bits as i32 as f32,
                    _ => {
                        eprintln!("unsupported dtype {dtype}");
                        process::exit(1);
                    }
                }
            })
            .collect();
        tensors.insert(
            name.clone(),
            Tensor {
                dtype,
                shape,
                values,
            },
        );
    }
    tensors
}

fn parse_config(path: &str) -> GPT2Config {
    let config_json = fs::read_to_string(path).unwrap_or_else(|err| {
        eprintln!("failed to read {path}: {err}");
        process::exit(1);
    });
    let config: serde_json::Value = serde_json::from_str(&config_json).unwrap_or_else(|err| {
        eprintln!("failed to parse {path}: {err}");
        process::exit(1);
    });

    let num_heads = config["n_head"].as_u64().unwrap_or_else(|| {
        eprintln!("failed to get n_heads from {path}");
        process::exit(1);
    }) as usize;

    let num_embeddings = config["n_embd"].as_u64().unwrap_or_else(|| {
        eprintln!("failed to get n_embd from {path}");
        process::exit(1);
    }) as usize;

    let num_layers = config["n_layer"].as_u64().unwrap_or_else(|| {
        eprintln!("failed to get n_layer from {path}");
        process::exit(1);
    }) as usize;

    // n_ctx is the legacy GPT-2 parameter
    // n_positions is the newer parameter used in HuggingFace Transformers
    let num_positions = config["n_ctx"]
        .as_u64()
        .or_else(|| config["n_positions"].as_u64())
        .unwrap_or_else(|| {
            eprintln!("failed to get n_ctx or n_positions from {path}");
            process::exit(1);
        }) as usize;

    GPT2Config {
        num_heads,
        num_embeddings,
        num_layers,
        num_positions,
    }
}

fn parse_layer_num(layer_num_str: &str) -> usize {
    layer_num_str.parse::<usize>().unwrap_or_else(|err| {
        eprintln!("failed to parse layer number: {err}");
        process::exit(1);
    })
}

fn parse_input(path: &str) -> Vec<Vec<f32>> {
    let input_json = fs::read_to_string(path).unwrap_or_else(|err| {
        eprintln!("failed to read {path}: {err}");
        process::exit(1);
    });

    let input: Vec<Vec<f32>> = serde_json::from_str(&input_json).unwrap_or_else(|err| {
        eprintln!("failed to parse {path}: {err}");
        process::exit(1);
    });

    input
}

fn parse_ids(path: &str) -> Vec<usize> {
    let ids_json = fs::read_to_string(path).unwrap_or_else(|err| {
        eprintln!("failed to read {path}: {err}");
        process::exit(1);
    });

    let ids: Vec<usize> = serde_json::from_str(&ids_json).unwrap_or_else(|err| {
        eprintln!("failed to parse {path}: {err}");
        process::exit(1);
    });

    ids
}

// Turn each token into an embedding
fn embed(ids: &[usize], tensors: &HashMap<String, Tensor>) -> Vec<Vec<f32>> {
    embed_from_position(ids, tensors, 0)
}

// Turn each token into an embedding, starting at a given position (for positional embeddings)
fn embed_from_position(
    ids: &[usize],
    tensors: &HashMap<String, Tensor>,
    start_position: usize,
) -> Vec<Vec<f32>> {
    // Get wte and wpe from model.safetensors
    let wte = tensors.get("wte.weight").unwrap();
    let wpe = tensors.get("wpe.weight").unwrap();

    // For the ID at position i in ids.json, take row id of wte.weight, take row i of wpe.weight, and add them
    let embeddings: Vec<Vec<f32>> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let wte_row =
                &wte.values[(id * wte.shape[1] as usize)..((id + 1) * wte.shape[1] as usize)];
            let position = start_position + i;
            let wpe_row = &wpe.values
                [(position * wpe.shape[1] as usize)..((position + 1) * wpe.shape[1] as usize)];
            wte_row
                .iter()
                .zip(wpe_row.iter())
                .map(|(a, b)| a + b)
                .collect()
        })
        .collect();

    embeddings
}

/*
   Multi-head attention and MLP implementation.
*/

// Can set n_heads = 1 in config to get single-head attention but all LLMs use multi-head attention.
fn multi_head_attention(
    layer_num: usize,
    num_heads: usize,
    num_embeddings: usize,
    model_tensors: &HashMap<String, Tensor>,
    input: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let mut cache = KVCache::new(layer_num + 1, num_heads, num_embeddings, input.len());
    multi_head_attention_cached(
        layer_num,
        num_heads,
        num_embeddings,
        model_tensors,
        input,
        &mut cache,
    )
}

fn multi_head_attention_cached(
    layer_num: usize,
    num_heads: usize,
    num_embeddings: usize,
    model_tensors: &HashMap<String, Tensor>,
    input: &[Vec<f32>],
    cache: &mut KVCache,
) -> Vec<Vec<f32>> {
    // Weights and biases
    let attn_weight = model_tensors
        .get(&format!("h.{layer_num}.attn.c_attn.weight"))
        .unwrap();
    let attn_bias = model_tensors
        .get(&format!("h.{layer_num}.attn.c_attn.bias"))
        .unwrap();
    let proj_weight = model_tensors
        .get(&format!("h.{layer_num}.attn.c_proj.weight"))
        .unwrap();
    let proj_bias = model_tensors
        .get(&format!("h.{layer_num}.attn.c_proj.bias"))
        .unwrap();

    // Validate shapes
    let input_dim = attn_weight.shape[0] as usize;
    let qkv_dim = attn_weight.shape[1] as usize;
    assert_eq!(input_dim, num_embeddings);
    assert_eq!(qkv_dim, 3 * num_embeddings);
    assert_eq!(num_embeddings % num_heads, 0);
    assert_eq!(proj_weight.shape[0] as usize, num_embeddings);
    assert_eq!(proj_bias.values.len(), proj_weight.shape[1] as usize);

    let head_dim = num_embeddings / num_heads;

    let mut output_rows = Vec::with_capacity(input.len());

    for input_vector in input {
        assert_eq!(input_vector.len(), input_dim);
        let qkv = matrix_vector(
            input_vector,
            &attn_weight.values,
            qkv_dim,
            &attn_bias.values,
        );

        // Q, K, V vectors for each position in the input
        let per_section = qkv_dim / 3;
        let (q, qkv_rest) = qkv.split_at(per_section);
        let (k, v) = qkv_rest.split_at(per_section);

        let mut concatenated = Vec::with_capacity(num_embeddings);

        // Attention formula: attention = softmax(Q * K^T / sqrt(d_k)) * V
        // Compute the attention weights for each position
        for head in 0..num_heads {
            let head_start = head * head_dim;

            // Append this row's key and value before scoring this row's query.
            cache.push(
                layer_num,
                head,
                &k[head_start..head_start + head_dim],
                &v[head_start..head_start + head_dim],
            );

            let mut scores = Vec::with_capacity(cache.len(layer_num, head));
            for position in 0..cache.len(layer_num, head) {
                let key = cache.key(layer_num, head, position);
                let score = dot_product(&q[head_start..head_start + head_dim], key);
                scores.push(score / (head_dim as f32).sqrt());
            }

            let weights = softmax(scores);

            (0..head_dim).for_each(|dim| {
                let mut sum = 0.0f32;
                for (position, &weight) in weights.iter().enumerate() {
                    sum += weight * cache.value(layer_num, head, position)[dim];
                }
                concatenated.push(sum);
            });
        }

        // Line up heads and project back to embedding space
        let projected = project_to_embedding_space(
            proj_weight.shape[1] as usize,
            num_embeddings,
            proj_weight,
            proj_bias,
            &concatenated,
        );

        output_rows.push(projected);
    }

    output_rows
}

fn mlp(
    layer_num: usize,
    num_embeddings: usize,
    model_tensors: &HashMap<String, Tensor>,
    input: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let fc_weight = model_tensors
        .get(&format!("h.{layer_num}.mlp.c_fc.weight"))
        .unwrap();
    let fc_bias = model_tensors
        .get(&format!("h.{layer_num}.mlp.c_fc.bias"))
        .unwrap();
    let proj_weight = model_tensors
        .get(&format!("h.{layer_num}.mlp.c_proj.weight"))
        .unwrap();
    let proj_bias = model_tensors
        .get(&format!("h.{layer_num}.mlp.c_proj.bias"))
        .unwrap();

    assert_eq!(fc_weight.shape[0] as usize, num_embeddings);
    let wide_dim = fc_weight.shape[1] as usize;
    assert_eq!(wide_dim, 4 * num_embeddings);
    assert_eq!(fc_bias.values.len(), wide_dim);
    assert_eq!(proj_weight.shape[0] as usize, wide_dim);
    assert_eq!(proj_weight.shape[1] as usize, num_embeddings);
    assert_eq!(proj_bias.values.len(), num_embeddings);

    input
        .par_iter()
        .map(|row| {
            assert_eq!(row.len(), num_embeddings);

            // MLP part
            let wide = matrix_vector_with_activation(
                row,
                &fc_weight.values,
                wide_dim,
                &fc_bias.values,
                gelu,
            );

            // Project back to embedding space
            project_to_embedding_space(num_embeddings, wide_dim, proj_weight, proj_bias, &wide)
        })
        .collect()
}

fn block(
    tensors: &HashMap<String, Tensor>,
    input: &[Vec<f32>],
    layer_num: usize,
    num_heads: usize,
    num_embeddings: usize,
) -> Vec<Vec<f32>> {
    let mut cache = KVCache::new(layer_num + 1, num_heads, num_embeddings, input.len());
    block_cached(
        tensors,
        input,
        layer_num,
        num_heads,
        num_embeddings,
        &mut cache,
    )
}

fn block_cached(
    tensors: &HashMap<String, Tensor>,
    input: &[Vec<f32>],
    layer_num: usize,
    num_heads: usize,
    num_embeddings: usize,
    cache: &mut KVCache,
) -> Vec<Vec<f32>> {
    /*
        * GPT-2 block diagram
        * row ─┬─► ln_1 ─► attention ─► + ─┬─► ln_2 ─► MLP ─► + ─► output
            │                        ▲  │                  ▲
            └────────────────────────┘  └──────────────────┘
    */

    // Layer norm a copy of each row
    let layer_norm_1_weight = tensors.get(&format!("h.{layer_num}.ln_1.weight")).unwrap();
    let layer_norm_1_bias = tensors.get(&format!("h.{layer_num}.ln_1.bias")).unwrap();

    let normalized_input: Vec<Vec<f32>> = input
        .iter()
        .map(|row| layer_norm(row, &layer_norm_1_weight.values, &layer_norm_1_bias.values))
        .collect();

    // Compute attention output on normalized input
    let attention = multi_head_attention_cached(
        layer_num,
        num_heads,
        num_embeddings,
        tensors,
        &normalized_input,
        cache,
    );

    let mut attention_output = Vec::with_capacity(attention.len());

    input.iter().enumerate().for_each(|(i, row)| {
        let row_len = row.len();
        let mut new_row = Vec::with_capacity(row_len);
        (0..row_len).for_each(|j| {
            new_row.push(row[j] + attention[i][j]);
        });
        attention_output.push(new_row);
    });

    // Compute MLP output on the attention output
    let layer_norm_2_weight = tensors.get(&format!("h.{layer_num}.ln_2.weight")).unwrap();
    let layer_norm_2_bias = tensors.get(&format!("h.{layer_num}.ln_2.bias")).unwrap();

    let normalized_input_2: Vec<Vec<f32>> = attention_output
        .iter()
        .map(|row| layer_norm(row, &layer_norm_2_weight.values, &layer_norm_2_bias.values))
        .collect();

    let mlp_projected_output = mlp(layer_num, num_embeddings, tensors, &normalized_input_2);

    for (i, row) in attention_output.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value += mlp_projected_output[i][j];
        }
    }

    attention_output
}

fn logits(
    tensors: &HashMap<String, Tensor>,
    num_layers: usize,
    num_heads: usize,
    num_embeddings: usize,
    ids: &[usize],
) -> Vec<f32> {
    let mut cache = KVCache::new(num_layers, num_heads, num_embeddings, ids.len());
    logits_with_cache(
        tensors,
        num_layers,
        num_heads,
        num_embeddings,
        ids,
        &mut cache,
    )
}

fn logits_with_cache(
    tensors: &HashMap<String, Tensor>,
    num_layers: usize,
    num_heads: usize,
    num_embeddings: usize,
    ids: &[usize],
    cache: &mut KVCache,
) -> Vec<f32> {
    logits_with_cache_from_position(
        tensors,
        num_layers,
        num_heads,
        num_embeddings,
        ids,
        0,
        cache,
    )
}

fn logits_with_cache_from_position(
    tensors: &HashMap<String, Tensor>,
    num_layers: usize,
    num_heads: usize,
    num_embeddings: usize,
    ids: &[usize],
    start_position: usize,
    cache: &mut KVCache,
) -> Vec<f32> {
    /*
     * Compute the logits for the given input.
     * Pseudocode:
     *    rows = embedding of ids.json
     *    for each layer from 0 to n_layer - 1:
     *         rows = block(rows)
     *
     *    last = layer_norm(last_row, ln_f.weight, ln_f.bias)
     *
     *    for each token t:
     *      logit[t] = dot(last, wte.weight[t])
     */
    let last = hidden_state_with_cache_from_position(
        tensors,
        num_layers,
        num_heads,
        num_embeddings,
        ids,
        start_position,
        cache,
    );

    let wte = tensors.get("wte.weight").unwrap();
    let mut logits = vec![0.0f32; wte.shape[0] as usize];
    let level = *SIMD_LEVEL.get_or_init(Level::new);

    // Compute logits with SIMD and multi-threading
    dispatch!(level, simd => {
        logits.par_iter_mut().enumerate().for_each(|(t, logit)| {
            *logit = dot_product_simd(
                simd,
                &last,
                &wte.values[t * num_embeddings..(t + 1) * num_embeddings],
            );
        });
    });

    logits
}

// Compute hidden state with cache
fn hidden_state_with_cache_from_position(
    tensors: &HashMap<String, Tensor>,
    num_layers: usize,
    num_heads: usize,
    num_embeddings: usize,
    ids: &[usize],
    start_position: usize,
    cache: &mut KVCache,
) -> Vec<f32> {
    let final_ln_weight = tensors.get("ln_f.weight").unwrap();
    let final_ln_bias = tensors.get("ln_f.bias").unwrap();

    assert_eq!(final_ln_weight.values.len(), num_embeddings);
    assert_eq!(final_ln_bias.values.len(), num_embeddings);

    let mut rows = embed_from_position(ids, tensors, start_position);
    for layer in 0..num_layers {
        rows = block_cached(tensors, &rows, layer, num_heads, num_embeddings, cache);
    }

    // Final layer norm on the last row
    let last_row = rows.last().unwrap();
    layer_norm(last_row, &final_ln_weight.values, &final_ln_bias.values)
}

// Fast greedy token selection
fn greedy_token_with_cache_from_position(
    tensors: &HashMap<String, Tensor>,
    num_layers: usize,
    num_heads: usize,
    num_embeddings: usize,
    ids: &[usize],
    start_position: usize,
    cache: &mut KVCache,
) -> usize {
    let last = hidden_state_with_cache_from_position(
        tensors,
        num_layers,
        num_heads,
        num_embeddings,
        ids,
        start_position,
        cache,
    );
    let wte = tensors.get("wte.weight").unwrap();
    let vocab_size = wte.shape[0] as usize;
    let level = *SIMD_LEVEL.get_or_init(Level::new);

    dispatch!(level, simd => {
        wte.values[..vocab_size * num_embeddings]
            .par_chunks_exact(num_embeddings)
            .enumerate()
            .map(|(token, row)| (token, dot_product_simd(simd, &last, row)))
            .reduce_with(|best, candidate| {
                if candidate.1.total_cmp(&best.1).is_gt()
                    || (candidate.1.total_cmp(&best.1).is_eq() && candidate.0 < best.0)
                {
                    candidate
                } else {
                    best
                }
            })
    })
    .expect("vocabulary must contain at least one token")
    .0
}

fn sample_token(logits: &[f32], temperature: f32, top_p: f32, rng: &mut impl rand::Rng) -> usize {
    let scores = softmax(logits.iter().map(|&x| x / temperature).collect());
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

    let mut cumulative = 0.0;
    let kept_len = order
        .iter()
        .position(|&id| {
            cumulative += scores[id];
            cumulative >= top_p
        })
        .map(|index| index + 1)
        .unwrap_or(order.len().max(1)); // Should not hit the or case
    let kept = &order[..kept_len];
    let kept_p_sum: f32 = kept.iter().map(|&id| scores[id]).sum();

    let r = rng.random::<f32>();
    let mut cumulative_kept = 0.0;
    kept.iter()
        .copied()
        .find(|&id| {
            cumulative_kept += scores[id] / kept_p_sum;
            cumulative_kept >= r
        })
        .unwrap_or(kept[kept.len() - 1]) // Should not hit the or case
}

fn generate(
    tensors: &HashMap<String, Tensor>,
    model_config: GPT2Config,
    initial_ids: &[usize],
    count: usize,
    temperature: f32,
    top_p: f32,
) -> Vec<usize> {
    generate_with_rng(
        tensors,
        model_config,
        initial_ids,
        count,
        temperature,
        top_p,
        &mut rand::rng(), // Use the default random number generator in actual use, but allow for a custom RNG in tests for reproducibility
    )
}

fn generate_with_rng(
    tensors: &HashMap<String, Tensor>,
    model_config: GPT2Config,
    initial_ids: &[usize],
    count: usize,
    temperature: f32,
    top_p: f32,
    rng: &mut impl rand::Rng, // Allow for a custom RNG in tests for reproducibility
) -> Vec<usize> {
    let mut ids = initial_ids.to_vec();
    let mut new_ids = Vec::with_capacity(count);
    let cache_positions = initial_ids
        .len()
        .saturating_add(count)
        .min(model_config.num_positions);
    let mut cache = KVCache::new(
        model_config.num_layers,
        model_config.num_heads,
        model_config.num_embeddings,
        cache_positions,
    );
    let mut last_generated: Option<usize> = None;

    /*
     * Generate new tokens using top-p sampling.
     * Use greedy decode when top_p = 0.0 (mainly for testing)
     * GPT-2 technically did top-k sampling but top-p is more common now.
     *
     * Pseudocode:
     * repeat count times:
     *     p = softmax(logits / temperature)
     *     order = token ids sorted by p in descending order, the lower id on a tie
     *     kept = shortest start of order whose p adds up to >= top_p
     *     divide = each kept p by the sum of kept p's (normalization)
     *
     *     r = rand(0, 1)
     *     total = 0
     *     for each id in kept (in order):
     *        total += p[id]
     *        if total > r:
     *           best = id
     *           break
     *
     *     append best to ids, and to the new ids
     */

    for _ in 0..count {
        let best = if top_p == 0.0 {
            if let Some(last) = last_generated {
                greedy_token_with_cache_from_position(
                    tensors,
                    model_config.num_layers,
                    model_config.num_heads,
                    model_config.num_embeddings,
                    &[last],
                    ids.len() - 1,
                    &mut cache,
                )
            } else {
                greedy_token_with_cache_from_position(
                    tensors,
                    model_config.num_layers,
                    model_config.num_heads,
                    model_config.num_embeddings,
                    &ids,
                    0,
                    &mut cache,
                )
            }
        } else {
            let logits = if let Some(last) = last_generated {
                logits_with_cache_from_position(
                    tensors,
                    model_config.num_layers,
                    model_config.num_heads,
                    model_config.num_embeddings,
                    &[last],
                    ids.len() - 1,
                    &mut cache,
                )
            } else {
                logits_with_cache(
                    tensors,
                    model_config.num_layers,
                    model_config.num_heads,
                    model_config.num_embeddings,
                    &ids,
                    &mut cache,
                )
            };
            sample_token(&logits, temperature, top_p, rng)
        };

        ids.push(best); // Need to keep track of the full sequence for the next logits calculation
        new_ids.push(best);
        last_generated = Some(best);
    }

    new_ids
}

fn project_to_embedding_space(
    outer_index: usize,
    inner_index: usize,
    proj_weight: &Tensor,
    proj_bias: &Tensor,
    input: &[f32],
) -> Vec<f32> {
    assert_eq!(input.len(), inner_index);
    matrix_vector(input, &proj_weight.values, outer_index, &proj_bias.values)
}

fn matrix_vector(input: &[f32], weights: &[f32], output_dim: usize, bias: &[f32]) -> Vec<f32> {
    matrix_vector_with_activation(input, weights, output_dim, bias, |value| value)
}

fn matrix_vector_with_activation(
    input: &[f32],
    weights: &[f32],
    output_dim: usize,
    bias: &[f32],
    activation: impl Fn(f32) -> f32,
) -> Vec<f32> {
    assert_eq!(weights.len(), input.len() * output_dim);
    assert_eq!(bias.len(), output_dim);

    let mut output = vec![0.0f32; output_dim];
    // Chunk matrices across threads for large inputs
    if input.len().saturating_mul(output_dim) >= 32_768 {
        let chunk_size = input.len().div_ceil(rayon::current_num_threads());
        let partials: Vec<Vec<f32>> = input
            .par_chunks(chunk_size)
            .zip(weights.par_chunks(chunk_size * output_dim))
            .map(|(input_rows, weight_rows)| {
                let mut partial = vec![0.0f32; output_dim];
                for (&input_value, weight_row) in
                    input_rows.iter().zip(weight_rows.chunks_exact(output_dim))
                {
                    for (sum, &weight) in partial.iter_mut().zip(weight_row) {
                        *sum += input_value * weight;
                    }
                }
                partial
            })
            .collect();
        for partial in partials {
            for (sum, value) in output.iter_mut().zip(partial) {
                *sum += value;
            }
        }
    } else {
        for (&input_value, weight_row) in input.iter().zip(weights.chunks_exact(output_dim)) {
            for (sum, &weight) in output.iter_mut().zip(weight_row) {
                *sum += input_value * weight;
            }
        }
    }

    // Apply activation with matrix-vector product to avoid extra allocations
    for (value, &bias) in output.iter_mut().zip(bias) {
        *value = activation(*value + bias);
    }
    output
}

/*
    Math functions
*/

fn softmax(mut x: Vec<f32>) -> Vec<f32> {
    // Subtract max for numerical stability
    // Perform all operations in-place to avoid extra allocations
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    for value in &mut x {
        *value = (*value - max).exp();
    }
    let sum: f32 = x.iter().sum();
    for value in &mut x {
        *value /= sum;
    }
    x
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let level = *SIMD_LEVEL.get_or_init(Level::new);
    dispatch!(level, simd => dot_product_simd(simd, a, b))
}

#[inline(always)]
fn dot_product_simd<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let lanes = S::f32s::LEN;
    let block_size = lanes * 4;
    let mut sums = [S::f32s::splat(simd, 0.0); 4];
    let mut a_blocks = a.chunks_exact(block_size);
    let mut b_blocks = b.chunks_exact(block_size);

    // Process full blocks first
    for (a_block, b_block) in a_blocks.by_ref().zip(b_blocks.by_ref()) {
        for (index, sum) in sums.iter_mut().enumerate() {
            let start = index * lanes;
            let a_values = S::f32s::from_slice(simd, &a_block[start..start + lanes]);
            let b_values = S::f32s::from_slice(simd, &b_block[start..start + lanes]);
            *sum += a_values * b_values;
        }
    }
    // Handle remaining elements (leftovers)
    let mut sum = ((sums[0] + sums[1]) + sums[2] + sums[3]).reduce_sum();
    let mut a_vectors = a_blocks.remainder().chunks_exact(lanes);
    let mut b_vectors = b_blocks.remainder().chunks_exact(lanes);
    for (a_values, b_values) in a_vectors.by_ref().zip(b_vectors.by_ref()) {
        let a_values = S::f32s::from_slice(simd, a_values);
        let b_values = S::f32s::from_slice(simd, b_values);
        sum += (a_values * b_values).reduce_sum();
    }
    for (&a_value, &b_value) in a_vectors.remainder().iter().zip(b_vectors.remainder()) {
        sum += a_value * b_value;
    }
    sum
}

// GPT-2 layer norm formula: layer_norm(x) = (x - mean) / sqrt(variance + 0.00001) * weight + bias
fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32;
    let std = (variance + 1e-5).sqrt(); // I think GPT-2 uses 1e-5 to avoid division by 0
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v - mean) / (std) * weight[i] + bias[i])
        .collect()
}

fn gelu(x: f32) -> f32 {
    // GELU formula: gelu(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    0.5 * x * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3))).tanh())
}

fn main() {
    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

    // Set the number of threads for Rayon based on the RAYON_NUM_THREADS environment variable, or
    // default to floor(4/3 * num_threads).
    let default_threads = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let thread_count = env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| default_threads.saturating_add(default_threads / 3));
    rayon::ThreadPoolBuilder::new()
        .num_threads(thread_count)
        .build_global()
        .ok();

    let args: Vec<String> = env::args().collect();

    match args[1].as_str() {
        "inspect" => {
            if args.len() < 3 {
                eprintln!("Usage: {} inspect <model.safetensors>", args[0]);
                process::exit(1);
            }

            let tensors = load_tensors(&args[2]);
            let mut names: Vec<&String> = tensors.keys().collect();
            names.sort();
            let summaries: Vec<serde_json::Value> = names
                .iter()
                .map(|name| {
                    let tensor = &tensors[*name];
                    let first = &tensor.values[..tensor.values.len().min(4)];
                    let values: Vec<serde_json::Value> = first
                        .iter()
                        .map(|value| {
                            if tensor.dtype == "I32" {
                                serde_json::json!(value.round() as i32)
                            } else {
                                serde_json::json!(value)
                            }
                        })
                        .collect();
                    serde_json::json!({
                        "name": name,
                        "dtype": tensor.dtype,
                        "shape": tensor.shape,
                        "first": values,
                    })
                })
                .collect();
            println!("{}", serde_json::to_string(&summaries).unwrap());
        }
        "embed" => {
            if args.len() < 4 {
                eprintln!("Usage: {} embed <model.safetensors> <id_path>", args[0]);
                process::exit(1);
            }
            let tensors = load_tensors(&args[2]);
            let ids = parse_ids(&args[3]);
            let embeddings = embed(&ids, &tensors);
            println!("{}", serde_json::to_string(&embeddings).unwrap());
        }
        "attn" => {
            // Multi-head attention:

            if args.len() < 6 {
                eprintln!(
                    "Usage: {} attn <model.safetensors> <config.json> <layer_num> <input.json>",
                    args[0]
                );
                process::exit(1);
            }

            let tensors = load_tensors(&args[2]);

            // Parse all relevant stuff from files
            let model_config = parse_config(&args[3]);
            let layer_num = parse_layer_num(&args[4]);
            let input = parse_input(&args[5]);

            // Compute attention output
            let output = multi_head_attention(
                layer_num,
                model_config.num_heads,
                model_config.num_embeddings,
                &tensors,
                &input,
            );
            println!("{}", serde_json::to_string(&output).unwrap());
        }
        "block" => {
            if args.len() < 6 {
                eprintln!(
                    "Usage: {} block <model.safetensors> <config.json> <layer_num> <input.json>",
                    args[0]
                );
                process::exit(1);
            }

            let tensors = load_tensors(&args[2]);

            // Parse all relevant stuff from files
            let model_config = parse_config(&args[3]);
            let layer_num = parse_layer_num(&args[4]);
            let input = parse_input(&args[5]);

            // Returns the output of the block
            let output = block(
                &tensors,
                &input,
                layer_num,
                model_config.num_heads,
                model_config.num_embeddings,
            );
            println!("{}", serde_json::to_string(&output).unwrap());
        }
        "logits" => {
            if args.len() < 5 {
                eprintln!(
                    "Usage: {} logits <model.safetensors> <config.json> <ids.json>",
                    args[0]
                );
                process::exit(1);
            }

            let tensors = load_tensors(&args[2]);

            // Parse all relevant stuff from files
            let model_config = parse_config(&args[3]);

            let ids = parse_ids(&args[4]);
            let logits = logits(
                &tensors,
                model_config.num_layers,
                model_config.num_heads,
                model_config.num_embeddings,
                &ids,
            );

            println!("{}", serde_json::to_string(&logits).unwrap());
        }
        "generate" => {
            if args.len() < 6 {
                eprintln!(
                    "Usage: {} generate <model.safetensors> <config.json> <ids.json> <tokens.json>",
                    args[0]
                );
                process::exit(1);
            }

            let tensors = load_tensors(&args[2]);

            // Parse all relevant stuff from files
            let model_config = parse_config(&args[3]);

            let token_json = fs::read_to_string(&args[5]).unwrap_or_else(|err| {
                eprintln!("failed to read {}: {err}", args[5]);
                process::exit(1);
            });
            let tokens: serde_json::Value =
                serde_json::from_str(&token_json).unwrap_or_else(|err| {
                    eprintln!("failed to parse {}: {err}", args[5]);
                    process::exit(1);
                });

            // Check if token contains temperature (it may not, so don't fail if it doesn't)
            let temperature = tokens["temperature"].as_f64().unwrap_or(1.0) as f32;

            let top_p = tokens["top_p"].as_f64().unwrap_or(1.0) as f32; // Default to 1 b/c 1 filters nothing out, so it's a no-op

            let count = tokens["count"].as_u64().unwrap_or_else(|| {
                eprintln!("failed to get n_heads from {}", args[5]);
                process::exit(1);
            }) as usize;

            let ids = parse_ids(&args[4]);
            let generated = generate(&tensors, model_config, &ids, count, temperature, top_p);
            println!("{}", serde_json::to_string(&generated).unwrap());
        }
        "benchmark" => {
            if args.len() < 5 {
                eprintln!(
                    "Usage: {} benchmark <model.safetensors> <config.json> <ids.json> [count]",
                    args[0]
                );
                process::exit(1);
            }

            let tensors = load_tensors(&args[2]);
            let model_config = parse_config(&args[3]);
            let ids = parse_ids(&args[4]);
            let count = args
                .get(5)
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(20);

            let mut criterion = Criterion::default()
                .with_measurement(TokenMeasurement)
                .sample_size(10);
            let mut prefill = criterion.benchmark_group("prefill");
            prefill.confidence_level(0.95);
            prefill.throughput(Throughput::Elements(ids.len() as u64));
            prefill.bench_function(format!("{}_tokens", ids.len()), |b| {
                b.iter_custom(|iterations| {
                    let start = Instant::now();
                    for _ in 0..iterations {
                        black_box(logits(
                            black_box(&tensors),
                            model_config.num_layers,
                            model_config.num_heads,
                            model_config.num_embeddings,
                            black_box(&ids),
                        ));
                    }
                    start.elapsed()
                })
            });
            prefill.finish();

            let mut decode = criterion.benchmark_group("decode");
            decode.confidence_level(0.95);
            decode.throughput(Throughput::Elements(count as u64));
            decode.bench_function(format!("{count}_tokens"), |b| {
                b.iter_custom(|iterations| {
                    let mut elapsed = Duration::ZERO;
                    for _ in 0..iterations {
                        let mut cache = KVCache::new(
                            model_config.num_layers,
                            model_config.num_heads,
                            model_config.num_embeddings,
                            ids.len()
                                .saturating_add(count)
                                .min(model_config.num_positions),
                        );
                        let prefill_logits = logits_with_cache(
                            black_box(&tensors),
                            model_config.num_layers,
                            model_config.num_heads,
                            model_config.num_embeddings,
                            black_box(&ids),
                            &mut cache,
                        );

                        let start = Instant::now();
                        let mut rng = rand::rng();
                        let mut token =
                            sample_token(black_box(&prefill_logits), 1.0, 1.0, &mut rng);
                        for generated_count in 1..count {
                            let logits = logits_with_cache_from_position(
                                black_box(&tensors),
                                model_config.num_layers,
                                model_config.num_heads,
                                model_config.num_embeddings,
                                black_box(&[token]),
                                ids.len() + generated_count - 1,
                                &mut cache,
                            );
                            token = sample_token(black_box(&logits), 1.0, 1.0, &mut rng);
                        }
                        elapsed += start.elapsed();
                        black_box(token);
                    }
                    elapsed
                })
            });
            decode.finish();
            criterion.final_summary();
        }
        _ => {
            eprintln!("Unknown command {}", args[1]);
            process::exit(1);
        }
    }
}

// Tests

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use std::sync::{Mutex, MutexGuard, OnceLock};

    // Test lock to prevent concurrent test execution, since tests create files in the same directory.
    // This is to prevent race condition test failures when running tests in parallel.
    fn test_lock() -> MutexGuard<'static, ()> {
        static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        TEST_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn create_test_model_basic(path: &str) {
        let header = br#"{
            "a_tensor":{"dtype":"I32","shape":[5],"data_offsets":[24,44]},"z_tensor":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let mut padded_header = header.to_vec();
        while !padded_header.len().is_multiple_of(8) {
            padded_header.push(b' ');
        }

        let mut data = Vec::new();
        for value in [1.25f32, -2.5, 3.75, 4.5, 5.25, -6.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        for value in [10i32, -20, 30, -40, 50] {
            data.extend_from_slice(&value.to_le_bytes());
        }

        let mut file = Vec::new();
        file.extend_from_slice(&(padded_header.len() as u64).to_le_bytes());
        file.extend_from_slice(&padded_header);
        file.extend_from_slice(&data);

        fs::create_dir_all("test").unwrap();
        fs::write(path, file).unwrap();
    }

    fn create_test_model_combined(path: &str) {
        let header = br#"{
            "wte.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},
            "wpe.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[16,32]},
            "h.0.attn.c_attn.weight":{"dtype":"F32","shape":[2,6],"data_offsets":[32,80]},
            "h.0.attn.c_attn.bias":{"dtype":"F32","shape":[6],"data_offsets":[80,104]},
            "h.0.attn.c_proj.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[104,120]},
            "h.0.attn.c_proj.bias":{"dtype":"F32","shape":[2],"data_offsets":[120,128]},
            "h.0.ln_1.weight":{"dtype":"F32","shape":[2],"data_offsets":[128,136]},
            "h.0.ln_1.bias":{"dtype":"F32","shape":[2],"data_offsets":[136,144]},
            "h.0.ln_2.weight":{"dtype":"F32","shape":[2],"data_offsets":[144,152]},
            "h.0.ln_2.bias":{"dtype":"F32","shape":[2],"data_offsets":[152,160]},
            "h.0.mlp.c_fc.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[160,224]},
            "h.0.mlp.c_fc.bias":{"dtype":"F32","shape":[8],"data_offsets":[224,256]},
            "h.0.mlp.c_proj.weight":{"dtype":"F32","shape":[8,2],"data_offsets":[256,320]},
            "h.0.mlp.c_proj.bias":{"dtype":"F32","shape":[2],"data_offsets":[320,328]}
            }"#;
        let mut padded_header = header.to_vec();
        while !padded_header.len().is_multiple_of(8) {
            padded_header.push(b' ');
        }

        let mut data = Vec::new();
        for value in [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        for value in [
            1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ] {
            data.extend_from_slice(&value.to_le_bytes());
        }

        let mut file = Vec::new();
        file.extend_from_slice(&(padded_header.len() as u64).to_le_bytes());
        file.extend_from_slice(&padded_header);
        file.extend_from_slice(&data);

        fs::create_dir_all("test").unwrap();
        fs::write(path, file).unwrap();
    }

    fn create_test_model_logits(path: &str) {
        let header = br#"{
            "wte.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},
            "wpe.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[16,48]},
            "h.0.ln_1.weight":{"dtype":"F32","shape":[2],"data_offsets":[48,56]},
            "h.0.ln_1.bias":{"dtype":"F32","shape":[2],"data_offsets":[56,64]},
            "h.0.attn.c_attn.weight":{"dtype":"F32","shape":[2,6],"data_offsets":[64,112]},
            "h.0.attn.c_attn.bias":{"dtype":"F32","shape":[6],"data_offsets":[112,136]},
            "h.0.attn.c_proj.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[136,152]},
            "h.0.attn.c_proj.bias":{"dtype":"F32","shape":[2],"data_offsets":[152,160]},
            "h.0.ln_2.weight":{"dtype":"F32","shape":[2],"data_offsets":[160,168]},
            "h.0.ln_2.bias":{"dtype":"F32","shape":[2],"data_offsets":[168,176]},
            "h.0.mlp.c_fc.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[176,240]},
            "h.0.mlp.c_fc.bias":{"dtype":"F32","shape":[8],"data_offsets":[240,272]},
            "h.0.mlp.c_proj.weight":{"dtype":"F32","shape":[8,2],"data_offsets":[272,336]},
            "h.0.mlp.c_proj.bias":{"dtype":"F32","shape":[2],"data_offsets":[336,344]},
            "ln_f.weight":{"dtype":"F32","shape":[2],"data_offsets":[344,352]},
            "ln_f.bias":{"dtype":"F32","shape":[2],"data_offsets":[352,360]}
        }"#;
        let mut padded_header = header.to_vec();
        while !padded_header.len().is_multiple_of(8) {
            padded_header.push(b' ');
        }

        let mut data = Vec::new();
        let sections: &[&[f32]] = &[
            &[1.0, 1.0, 1.0, -1.0],
            &[0.0; 8],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[0.0; 12],
            &[0.0; 6],
            &[0.0; 4],
            &[0.0; 2],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[0.0; 16],
            &[0.0; 8],
            &[0.0; 16],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[1.0, -1.0],
        ];
        for section in sections {
            for value in *section {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }

        let mut file = Vec::new();
        file.extend_from_slice(&(padded_header.len() as u64).to_le_bytes());
        file.extend_from_slice(&padded_header);
        file.extend_from_slice(&data);

        fs::create_dir_all("test").unwrap();
        fs::write(path, file).unwrap();
    }

    #[test]
    fn test_matrix_vector_parallel_matches_sequential_reference() {
        let rows = 129;
        let columns = 257;
        let input: Vec<f32> = (0..rows).map(|i| (i as f32 - 64.0) / 64.0).collect();
        let weights: Vec<f32> = (0..rows * columns)
            .map(|i| (i as f32 % 31.0 - 15.0) / 31.0)
            .collect();
        let bias: Vec<f32> = (0..columns).map(|i| i as f32 / 100.0).collect();

        let actual = matrix_vector(&input, &weights, columns, &bias);
        let mut expected = bias;
        for (&input_value, row) in input.iter().zip(weights.chunks_exact(columns)) {
            for (sum, &weight) in expected.iter_mut().zip(row) {
                *sum += input_value * weight;
            }
        }

        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn test_load_tensors() {
        let _guard = test_lock();
        create_test_model_basic("test/model.safetensors");
        let tensors = load_tensors("test/model.safetensors");
        assert_eq!(tensors.len(), 2);

        let alpha = &tensors["a_tensor"];
        assert_eq!(alpha.dtype, "I32");
        assert_eq!(alpha.shape, vec![5]);
        assert_eq!(alpha.values, vec![10.0, -20.0, 30.0, -40.0, 50.0]);

        let zeta = &tensors["z_tensor"];
        assert_eq!(zeta.dtype, "F32");
        assert_eq!(zeta.shape, vec![2, 3]);
        assert_eq!(zeta.values, vec![1.25, -2.5, 3.75, 4.5, 5.25, -6.0]);
    }

    #[test]
    fn test_inspect_command() {
        let _guard = test_lock();
        create_test_model_basic("test/model.safetensors");
        let output = process::Command::new("cargo")
            .args(["run", "--quiet", "--", "inspect", "test/model.safetensors"])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());
        let stdout = String::from_utf8_lossy(&output.stdout);
        let summaries: Vec<serde_json::Value> = serde_json::from_str(&stdout).unwrap();
        assert_eq!(summaries.len(), 2);
        assert_eq!(
            summaries[0].get("name").unwrap(),
            &serde_json::json!("a_tensor")
        );
        assert_eq!(
            summaries[0].get("dtype").unwrap(),
            &serde_json::json!("I32")
        );
        assert_eq!(summaries[0].get("shape").unwrap(), &serde_json::json!([5]));
        assert_eq!(
            summaries[0].get("first").unwrap(),
            &serde_json::json!([10, -20, 30, -40])
        );

        assert_eq!(
            summaries[1].get("name").unwrap(),
            &serde_json::json!("z_tensor")
        );
        assert_eq!(
            summaries[1].get("dtype").unwrap(),
            &serde_json::json!("F32")
        );
        assert_eq!(
            summaries[1].get("shape").unwrap(),
            &serde_json::json!([2, 3])
        );
        assert_eq!(
            summaries[1].get("first").unwrap(),
            &serde_json::json!([1.25, -2.5, 3.75, 4.5])
        );
    }

    #[test]
    fn test_embed() {
        let _guard = test_lock();
        create_test_model_combined("test/test_model.safetensors");
        fs::write("test/ids.json", br#"[1, 0]"#).unwrap();
        let output = process::Command::new("cargo")
            .args([
                "run",
                "--quiet",
                "--",
                "embed",
                "test/test_model.safetensors",
                "test/ids.json",
            ])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());
        let stdout = String::from_utf8_lossy(&output.stdout);
        let embeddings: Vec<Vec<f32>> = serde_json::from_str(&stdout).unwrap();
        assert_eq!(embeddings, vec![vec![13.0, 24.0], vec![31.0, 42.0]]);
    }

    #[test]
    fn test_attn() {
        let _guard = test_lock();
        create_test_model_combined("test/test_model.safetensors");
        fs::write("test/attn_input.json", br#"[[1, 0],[0, 1]]"#).unwrap();
        fs::write(
            "test/attn_config.json",
            br#"{"n_embd": 2, "n_head": 2, "n_layer": 1, "n_positions": 4, "vocab_size": 2}"#,
        )
        .unwrap();

        let output = process::Command::new("cargo")
            .args([
                "run",
                "--quiet",
                "--",
                "attn",
                "test/test_model.safetensors",
                "test/attn_config.json",
                "0",
                "test/attn_input.json",
            ])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());

        let stdout = String::from_utf8_lossy(&output.stdout);
        let attention: Vec<Vec<f32>> = serde_json::from_str(&stdout).unwrap();
        assert!(attention[0][0] == 1.0);
        assert!(attention[0][1] == 0.0);

        assert!(attention[1][0] == 0.5);
        assert!((attention[1][1] - 0.731_058_6).abs() < 1e-6);
    }

    #[test]
    fn test_kv_cache_matches_full_attention() {
        let _guard = test_lock();
        create_test_model_combined("test/test_model.safetensors");
        let tensors = load_tensors("test/test_model.safetensors");
        let input = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        let full = multi_head_attention(0, 2, 2, &tensors, &input);
        let mut cache = KVCache::new(1, 2, 2, input.len());
        let mut incremental = Vec::new();
        for row in &input {
            incremental.extend(multi_head_attention_cached(
                0,
                2,
                2,
                &tensors,
                std::slice::from_ref(row),
                &mut cache,
            ));
        }

        assert_eq!(incremental.len(), full.len());
        for (incremental_row, full_row) in incremental.iter().zip(full.iter()) {
            for (&incremental_value, &full_value) in incremental_row.iter().zip(full_row.iter()) {
                assert!((incremental_value - full_value).abs() < 1e-6);
            }
        }
        assert_eq!(cache.len(0, 0), input.len());
        assert_eq!(cache.len(0, 1), input.len());
    }

    #[test]
    fn test_block() {
        let _guard = test_lock();
        create_test_model_combined("test/test_model.safetensors");
        fs::write("test/block_input.json", br#"[[1, 2]]"#).unwrap();
        fs::write(
            "test/block_config.json",
            br#"{"n_embd": 2, "n_head": 2, "n_layer": 1, "n_positions": 4, "vocab_size": 2}"#,
        )
        .unwrap();

        let output = process::Command::new("cargo")
            .args([
                "run",
                "--quiet",
                "--",
                "block",
                "test/test_model.safetensors",
                "test/block_config.json",
                "0",
                "test/block_input.json",
            ])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());

        let stdout = String::from_utf8_lossy(&output.stdout);
        let block: Vec<Vec<f32>> = serde_json::from_str(&stdout).unwrap();

        assert_eq!(block.len(), 1);
        assert_eq!(block[0].len(), 2);
        assert!((block[0][0] - -0.158_788_19).abs() < 1e-4);
        assert!((block[0][1] - 3.841_169_6).abs() < 1e-4);
    }

    #[test]
    fn test_logits() {
        let _guard = test_lock();
        create_test_model_logits("test/logits_model.safetensors");
        fs::write("test/logits_ids.json", br#"[0]"#).unwrap();
        fs::write(
            "test/logits_config.json",
            br#"{"n_embd": 2, "n_head": 2, "n_layer": 1, "n_positions": 1, "vocab_size": 2}"#,
        )
        .unwrap();

        let output = process::Command::new("cargo")
            .args([
                "run",
                "--quiet",
                "--",
                "logits",
                "test/logits_model.safetensors",
                "test/logits_config.json",
                "test/logits_ids.json",
            ])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());

        let stdout = String::from_utf8_lossy(&output.stdout);
        let logits: Vec<f32> = serde_json::from_str(&stdout).unwrap();
        assert_eq!(logits.len(), 2);
        assert_eq!(logits[0], 0.0);
        assert_eq!(logits[1], 2.0);
    }

    #[test]
    fn test_generate_fixed_seed() {
        let _guard = test_lock();
        create_test_model_logits("test/generate_model.safetensors");
        let tensors = load_tensors("test/generate_model.safetensors");
        let mut rng = StdRng::seed_from_u64(42);

        let model_config = GPT2Config {
            num_layers: 1,
            num_heads: 2,
            num_embeddings: 2,
            num_positions: 4,
        };

        let generated = generate_with_rng(&tensors, model_config, &[0], 3, 1.0, 1.0, &mut rng);

        assert_eq!(generated.len(), 3);
        assert_eq!(generated, vec![1, 1, 1]);
    }

    #[test]
    fn test_generate_greedy_top_p_zero() {
        let _guard = test_lock();
        create_test_model_logits("test/generate_model.safetensors");
        let tensors = load_tensors("test/generate_model.safetensors");
        let mut rng = StdRng::seed_from_u64(42);

        let model_config = GPT2Config {
            num_layers: 1,
            num_heads: 2,
            num_embeddings: 2,
            num_positions: 4,
        };

        let generated = generate_with_rng(&tensors, model_config, &[0], 3, 1.0, 0.0, &mut rng);

        assert_eq!(generated, vec![1, 1, 1]);
    }

    #[test]
    fn test_generate_uses_absolute_position_embeddings() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            Tensor {
                dtype: "F32".to_string(),
                shape: vec![2, 2],
                values: vec![1.0, 0.0, 0.0, 1.0],
            },
        );
        tensors.insert(
            "wpe.weight".to_string(),
            Tensor {
                dtype: "F32".to_string(),
                shape: vec![3, 2],
                values: vec![0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            },
        );
        tensors.insert(
            "ln_f.weight".to_string(),
            Tensor {
                dtype: "F32".to_string(),
                shape: vec![2],
                values: vec![1.0, 1.0],
            },
        );
        tensors.insert(
            "ln_f.bias".to_string(),
            Tensor {
                dtype: "F32".to_string(),
                shape: vec![2],
                values: vec![0.0, 0.0],
            },
        );

        let config = GPT2Config {
            num_layers: 0,
            num_heads: 1,
            num_embeddings: 2,
            num_positions: 4,
        };
        let mut rng = StdRng::seed_from_u64(42);
        let generated = generate_with_rng(&tensors, config, &[1], 2, 1.0, 1.0, &mut rng);

        assert_eq!(generated, vec![1, 0]);
    }
}
