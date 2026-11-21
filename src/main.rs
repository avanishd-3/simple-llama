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

fn main() {
    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} inspect <model.safetensors>", args[0]);
        process::exit(1);
    }

    match args[1].as_str() {
        "inspect" => {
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

    fn create_test_model(path: &str) {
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

    #[test]
    fn test_load_tensors() {
        create_test_model("test/model.safetensors");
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
        create_test_model("test/model.safetensors");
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

}
