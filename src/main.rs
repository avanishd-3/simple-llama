use std::collections::HashMap;
#[allow(unused_imports)]
use std::env;
use std::fs;
use std::process;

/// One table of numbers from a safetensors file.
#[allow(dead_code)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

/// Reads every tensor in a safetensors file, with all of its numbers.
#[allow(dead_code)]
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

// Turn each token into an embedding
fn embed(id_path: &str, tensors: HashMap<String, Tensor>) -> Vec<Vec<f32>> {
    // Load ids from ids.json
    let ids_json = fs::read_to_string(id_path).unwrap_or_else(|err| {
        eprintln!("failed to read {id_path}: {err}");
        process::exit(1);
    });
    let ids: Vec<usize> = serde_json::from_str(&ids_json).unwrap_or_else(|err| {
        eprintln!("failed to parse {id_path}: {err}");
        process::exit(1);
    });

    // Get wte and wpe from model.safetensors
    let wte = tensors.get("wte.weight").unwrap();
    let wpe = tensors.get("wpe.weight").unwrap();

    // For the ID at position i in ids.json, take row id of wte.weight, take row i of wpe.weight, and add them
    let embeddings: Vec<Vec<f32>> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let wte_row = &wte.values[(id * wte.shape[1] as usize)..((id + 1) * wte.shape[1] as usize)];
            let wpe_row = &wpe.values[(i * wpe.shape[1] as usize)..((i + 1) * wpe.shape[1] as usize)];
            wte_row.iter().zip(wpe_row.iter()).map(|(a, b)| a + b).collect()
        })
        .collect();

    embeddings
}

// Single-head attention
fn single_head_attention(
    layer_num: usize,
    model_tensors: HashMap<String, Tensor>,
    input: &Vec<Vec<f32>>,
) -> Vec<Vec<f32>> {

    let attn_weight = model_tensors.get(&format!("h.{layer_num}.attn.c_attn.weight")).unwrap();
    let attn_bias = model_tensors.get(&format!("h.{layer_num}.attn.c_attn.bias")).unwrap();
    let proj_weight = model_tensors.get(&format!("h.{layer_num}.attn.c_proj.weight")).unwrap();
    let proj_bias = model_tensors.get(&format!("h.{layer_num}.attn.c_proj.bias")).unwrap();
    let input_dim = attn_weight.shape[0] as usize;
    let qkv_dim = attn_weight.shape[1] as usize;
    assert_eq!(qkv_dim % 3, 0);
    let head_dim = qkv_dim / 3;
    let mut queries = Vec::new();
    let mut keys = Vec::new();
    let mut values = Vec::new();

    for input_vector in input {
        // Compute Q, K, V for this input vector by multiplying with the attention weight and adding the attention bias
        let mut qkv = vec![0.0f32; qkv_dim];
        for output_idx in 0..qkv_dim {
            for input_idx in 0..input_dim {
                qkv[output_idx] +=
                    input_vector[input_idx]
                        * attn_weight.values[input_idx * qkv_dim + output_idx];
            }
            qkv[output_idx] += attn_bias.values[output_idx];
        }
        queries.push(qkv[0..head_dim].to_vec());
        keys.push(qkv[head_dim..2 * head_dim].to_vec());
        values.push(qkv[2 * head_dim..].to_vec());
    }

    let scale = (head_dim as f32).sqrt();
    let mut output_rows = Vec::new();

    for position in 0..input.len() {
        // Score for this position is the dot product of the query at this position with all keys up to this position, divided by sqrt(head_dim)
        let mut scores = Vec::new();
        for earlier in 0..=position {
            let mut score = 0.0f32;
            for dim in 0..head_dim {
                score += queries[position][dim] * keys[earlier][dim];
            }
            scores.push(score / scale);
        }

        // Softmax the scores to get weights
        let weights = softmax(scores);

        // Compute the attended value for this position as the weighted sum of the values up to this position
        let mut attended = vec![0.0f32; head_dim];
        for dim in 0..head_dim {
            for earlier in 0..=position {
                attended[dim] += weights[earlier] * values[earlier][dim];
            }
        }

        // Multiply the attended value by the projection weight and add the projection bias to get the final output for this position
        let proj_cols = proj_weight.shape[1] as usize;
        let mut projected = vec![0.0f32; proj_cols];
        for output_idx in 0..proj_cols {
            for input_idx in 0..head_dim {
                projected[output_idx] +=
                    attended[input_idx]
                        * proj_weight.values[input_idx * proj_cols + output_idx];
            }
            projected[output_idx] += proj_bias.values[output_idx];
        }
        output_rows.push(projected);
    }

    output_rows
}

// Softmax of a vector
fn softmax(x: Vec<f32>) -> Vec<f32> {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = x.iter().map(|&v| (v - max).exp()).collect(); // Subtract max for numerical stability
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|&v| v / sum).collect()
}



fn main() {
    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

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
            let id_path = &args[3];
            let embeddings = embed(id_path, tensors);
            println!("{}", serde_json::to_string(&embeddings).unwrap());
        }
        "attn" => {
            // Single-head attention:

            if args.len() < 6 {
                eprintln!("Usage: {} attn <model.safetensors> <config.json> <layer_num> <input.json>", args[0]);
                process::exit(1);
            }
            
            let tensors = load_tensors(&args[2]);

            // Layer to use for attention
            let layer_num = &args[4].parse::<usize>().unwrap_or_else(|err| {
                eprintln!("failed to parse layer number: {err}");
                process::exit(1);
            });

            let input_path = &args[5];
            let input_json = fs::read_to_string(input_path).unwrap_or_else(|err| {
                eprintln!("failed to read {input_path}: {err}");
                process::exit(1);
            });

            // 1 row per position, ex: [[1], [2]]
            let input: Vec<Vec<f32>> = serde_json::from_str(&input_json).unwrap_or_else(|err| {
                eprintln!("failed to parse {input_path}: {err}");
                process::exit(1);
            });

            // Compute attention output
            let output = single_head_attention(*layer_num, tensors, &input);
            println!("{}", serde_json::to_string(&output).unwrap());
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

    fn create_test_model_basic(path: &str) {
        let header = br#"{"a_tensor":{"dtype":"I32","shape":[5],"data_offsets":[24,44]},"z_tensor":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let mut padded_header = header.to_vec();
        while padded_header.len() % 8 != 0 {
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

    fn create_test_model_embed(path: &str) {
        let header = br#"{"wte.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"wpe.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[16,32]}}"#;
        let mut padded_header = header.to_vec();
        while padded_header.len() % 8 != 0 {
            padded_header.push(b' ');
        }

        let mut data = Vec::new();
        for value in [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }

        let mut file = Vec::new();
        file.extend_from_slice(&(padded_header.len() as u64).to_le_bytes());
        file.extend_from_slice(&padded_header);
        file.extend_from_slice(&data);

        fs::create_dir_all("test").unwrap();
        fs::write(path, file).unwrap();
        fs::write("test/ids.json", br#"[1, 0]"#).unwrap();
    }

    fn create_test_model_attn(path: &str) {
        let header = br#"{"h.0.attn.c_attn.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]},"h.0.attn.c_attn.bias":{"dtype":"F32","shape":[3],"data_offsets":[12,24]},"h.0.attn.c_proj.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[24,28]},"h.0.attn.c_proj.bias":{"dtype":"F32","shape":[1],"data_offsets":[28,32]}}"#;
        let mut padded_header = header.to_vec();
        while padded_header.len() % 8 != 0 {
            padded_header.push(b' ');
        }

        let mut data = Vec::new();
        for value in [1.0f32, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }

        let mut file = Vec::new();
        file.extend_from_slice(&(padded_header.len() as u64).to_le_bytes());
        file.extend_from_slice(&padded_header);
        file.extend_from_slice(&data);

        fs::create_dir_all("test").unwrap();
        fs::write(path, file).unwrap();
    }

    #[test]
    fn test_load_tensors() {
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
        create_test_model_basic("test/model.safetensors");
        let output = process::Command::new("cargo")
            .args(&["run", "--quiet", "--", "inspect", "test/model.safetensors"])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());
        let stdout = String::from_utf8_lossy(&output.stdout);
        let summaries: Vec<serde_json::Value> = serde_json::from_str(&stdout).unwrap();
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0].get("name").unwrap(), &serde_json::json!("a_tensor"));
        assert_eq!(summaries[0].get("dtype").unwrap(), &serde_json::json!("I32"));
        assert_eq!(summaries[0].get("shape").unwrap(), &serde_json::json!([5]));
        assert_eq!(summaries[0].get("first").unwrap(), &serde_json::json!([10, -20, 30, -40]));

        assert_eq!(summaries[1].get("name").unwrap(), &serde_json::json!("z_tensor"));
        assert_eq!(summaries[1].get("dtype").unwrap(), &serde_json::json!("F32"));
        assert_eq!(summaries[1].get("shape").unwrap(), &serde_json::json!([2, 3]));
        assert_eq!(summaries[1].get("first").unwrap(), &serde_json::json!([1.25, -2.5, 3.75, 4.5]));
    }

    #[test]
    fn test_embed() {
        create_test_model_embed("test/embed_model.safetensors");
        let output = process::Command::new("cargo")
            .args(&["run", "--quiet", "--", "embed", "test/embed_model.safetensors", "test/ids.json"])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());
        let stdout = String::from_utf8_lossy(&output.stdout);
        let embeddings: Vec<Vec<f32>> = serde_json::from_str(&stdout).unwrap();
        assert_eq!(embeddings, vec![vec![13.0, 24.0], vec![31.0, 42.0]]);
    }

    #[test]
    fn test_attn() {
        create_test_model_attn("test/attn_model.safetensors");
        fs::write("test/attn_input.json", br#"[[1],[2]]"#).unwrap();
        fs::write("test/attn_config.json", br#"{}"#).unwrap();

        let output = process::Command::new("cargo")
            .args(&[
                "run",
                "--quiet",
                "--",
                "attn",
                "test/attn_model.safetensors",
                "test/attn_config.json",
                "0",
                "test/attn_input.json",
            ])
            .output()
            .expect("Failed to execute command");
        assert!(output.status.success());

        let stdout = String::from_utf8_lossy(&output.stdout);
        let attention: Vec<Vec<f32>> = serde_json::from_str(&stdout).unwrap();
        assert_eq!(attention[0], vec![1.0]);
        assert!((attention[1][0] - 1.8807971).abs() < 1e-6);
    }

}
