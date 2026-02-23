# benchmark_genai_chat

A benchmark tool for chat-based LLM inference with OpenVINO GenAI.

## Features

- **Benchmark Mode**: Measure performance metrics for chat-based LLM inference
- **Interactive Chat Mode**: Have real-time conversations with the model
- **Chat Template Support**: Automatically applies chat templates for proper message formatting
- **Performance Metrics**: Track TTFT, TPOT, throughput, and more
- **Cache Directory Support**: Use compiled model cache for faster loading
- **Ctrl+C Support**: Gracefully exit interactive mode

## Build

```bash
cd <openvino_genai_build_dir>
cmake --build . --target benchmark_genai_chat
```

## Usage

### Benchmark Mode (Default)

Run performance benchmarks on your chat model:

```bash
./benchmark_genai_chat -m <model_path> -p "Hello! How are you?" -n 5
```

**Options:**
- `-m, --model`: Path to model directory (required)
- `-p, --prompt`: Initial user prompt (default: "Hello! How are you?")
- `-pf, --prompt_file`: Read prompt from a file
- `-n, --num_iter`: Number of benchmark iterations (default: 3)
- `-nw, --num_warmup`: Number of warmup iterations (default: 1)
- `-mt, --max_new_tokens`: Maximum tokens to generate (default: 100)
- `-d, --device`: Device to use: CPU, GPU, NPU (default: CPU)
- `--cache_dir`: Directory for compiled model cache
- `--system_prompt`: System prompt for chat context

**Example:**
```bash
./benchmark_genai_chat \
  -m ./llama-2-7b-chat \
  -p "Explain quantum computing in simple terms" \
  -n 10 \
  -mt 200 \
  -d GPU \
  --cache_dir ./.cache
```

### Interactive Chat Mode

Have a conversation with your model:

```bash
./benchmark_genai_chat -m <model_path> --interactive
```

**Example:**
```bash
./benchmark_genai_chat \
  -m ./llama-2-7b-chat \
  --interactive \
  --system_prompt "You are a helpful coding assistant." \
  --cache_dir ./.cache \
  -d GPU
```

In interactive mode:
- Type your message and press Enter
- The assistant will respond with generation metrics
- Press Ctrl+C to exit gracefully

## Output

### Benchmark Mode Output
```
========================================
Benchmark Results
========================================
Output token size: 95
LLM Load time: 2345.67 ms
Generate time: 1234.56 ± 45.67 ms
Tokenization time: 12.34 ± 1.23 ms
Detokenization time: 5.67 ± 0.89 ms
TTFT: 123.45 ± 12.34 ms
TPOT: 12.34 ± 1.23 ms/token
Throughput: 78.90 ± 5.67 tokens/s
========================================

Sample Response:
Hello! I'm doing well, thank you for asking. How can I assist you today?
```

### Interactive Mode Output
```
========================================
Interactive Chat Mode (Press Ctrl+C to exit)
========================================
System: You are a helpful AI assistant.

User: What is the capital of France?
Assistant: The capital of France is Paris.

[Generated in 1234 ms, 12 tokens, 9.73 tokens/s]

User: Tell me more about it
Assistant: Paris is not only the capital but also the largest city in France...

[Generated in 2345 ms, 45 tokens, 19.18 tokens/s]
```

## Differences from benchmark_genai

| Feature | benchmark_genai | benchmark_genai_chat |
|---------|----------------|---------------------|
| Chat Template | Disabled | Enabled |
| Interactive Mode | No | Yes |
| System Prompt | No | Yes |
| Use Case | Raw text generation | Conversational AI |
| Default Tokens | 20 | 100 |

## Tips

1. **Use GPU for better performance**: `-d GPU`
2. **Enable cache for faster reloads**: `--cache_dir ./.cache`
3. **Adjust max_new_tokens** based on your use case:
   - Short responses: 50-100
   - Detailed answers: 200-500
   - Long-form content: 1000+
4. **Use system prompts** to set the model's behavior
5. **Run warmup iterations** to get stable measurements

## Supported Models

Any chat-based model compatible with OpenVINO GenAI, including:
- Llama-2-Chat
- Llama-3-Instruct
- Mistral-Instruct
- Phi-3
- Qwen-Chat
- And more...

## Troubleshooting

**Model doesn't support chat template:**
- Some models may not have chat templates. In this case, use `benchmark_genai` instead.

**Out of memory:**
- Reduce `max_new_tokens`
- Use a smaller model
- Try CPU instead of GPU

**Slow generation:**
- Enable `--cache_dir` for model caching
- Use GPU if available
- Ensure models are properly optimized for OpenVINO
