# simple-llama

Single-file CPU-only inference server for GPT-2 (no quantization).

Achieves about 390 tok/s prefill and 166 tok/s decode (prefill 5 tokens, decode 20 tokens).

## Running GPT-2

Download the weights into a temp folder (I use /tmp/test). The model.safetensors for GPT-2 is 548 MB,
which is too large to be committed in GitHub.

```sh
mkdir -p /tmp/testing && cd /tmp/testing
curl -L -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
```

Sample config.json
```json
{ "n_embd": 768, "n_head": 12, "n_layer": 12, "n_positions": 1024, "vocab_size": 50257 }
```

Sample ids.json
```json
[464, 3139, 286, 4881, 318]
```

Sample tokens.json
```json
{"count": 6, "temperature": 1.0, "top_p": 0.0}
```

## Benchmarking

Run `./simple_llama.sh benchmark model.safetensors config.json ids.json [count]` to benchmark
the prompt prefill and token decode separately. Decode uses top-p sampling with temperature 1.0
and top_p 1.0.
