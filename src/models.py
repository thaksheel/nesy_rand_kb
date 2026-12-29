from .config import ModelConfig

MODELS = {
    "gpt-4o": ModelConfig("GPT-4o", "openai", "gpt-4o", temperature=1.0),
    "gpt-4.1": ModelConfig("GPT-4.1", "openai", "gpt-4.1", temperature=1.0),
    "gpt-5": ModelConfig("GPT-5", "openai", "gpt-5", reasoning_effort="medium"),
    "gpt-5.6-luna": ModelConfig(
        "GPT-5.6-luna", "openai", "gpt-5.6-luna", reasoning_effort="medium"
    ),
    "gpt-6-luna": ModelConfig(
        "GPT-6-luna", "openai", "gpt-6-luna", reasoning_effort="medium"
    ),
    "gpt-6-sol": ModelConfig(
        "GPT-6-sol", "openai", "gpt-6-sol", reasoning_effort="medium"
    ),
    "claude-opus-5-5": ModelConfig(
        "Claude Opus 5.5", "anthropic", "claude-opus-5-5", reasoning_effort="medium"
    ),
    "claude-sonnet-5-5": ModelConfig(
        "Claude Sonnet 5.5", "anthropic", "claude-sonnet-5-5", reasoning_effort="medium"
    ),
    "qwen3-8b": ModelConfig(
        "Qwen3-8B", "hf", "Qwen/Qwen3-8B", temperature=0.6, load_in_4bit=True
    ),
    "qwen3.8-27b": ModelConfig(
        "Qwen3.8-27B", "hf", "Qwen/Qwen3.8-27B", temperature=0.6, load_in_4bit=True
    ),
    "qwen2.5-7b": ModelConfig(
        "Qwen2.5-7B",
        "hf",
        "Qwen/Qwen2.5-7B-Instruct",
        temperature=0.6,
        load_in_4bit=True,
    ),
    "llama3.1-8b": ModelConfig(
        "Llama-3.1-8B",
        "hf",
        "meta-llama/Llama-3.1-8B-Instruct",
        temperature=0.6,
        max_new_tokens=4096,
    ),
    "llama4-scout-17B": ModelConfig(
        "Llama-4-Scout-17B-16E",
        "hf",
        "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        temperature=0.6,
        max_new_tokens=4096,
    ),
    "mock": ModelConfig("Mock", "mock", "mock"),
}
"""Ready-made model settings. Copy one with ``dataclasses.replace`` to change a field."""
