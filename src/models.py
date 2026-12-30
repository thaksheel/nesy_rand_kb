from .config import ModelConfig

MODELS = {
    "gpt-4.1-nano": ModelConfig("GPT-4.1-nano", "openai", "gpt-4.1-nano"),
    "gpt-4.1": ModelConfig("GPT-4.1", "openai", "gpt-4.1"),
    "gpt-5.5-luna": ModelConfig(
        "GPT-5.5-luna", "openai", "gpt-5.5-luna", reasoning=True
    ),
    "gpt-6-luna": ModelConfig("GPT-6-luna", "openai", "gpt-6-luna", reasoning=True),
    "claude-haiku-4-5": ModelConfig(
        "Claude Haiku 4.5", "anthropic", "claude-haiku-4-5", reasoning=True
    ),
    "claude-haiku-5-5": ModelConfig(
        "Claude Haiku 5.5", "anthropic", "claude-haiku-5-5", reasoning=True
    ),
    "qwen2.5-7b": ModelConfig(
        "Qwen2.5-7B",
        "hf",
        "Qwen/Qwen2.5-7B-Instruct",
        temperature=0.7,
        max_new_tokens=4096,
    ),
    "qwen3-8b": ModelConfig(
        "Qwen3-8B",
        "hf",
        "Qwen/Qwen3-8B",
        temperature=0.7,
        reasoning=True,
        load_in_4bit=True,
    ),
    "qwen3.8-27b": ModelConfig(
        "Qwen3.8-27B",
        "hf",
        "Qwen/Qwen3.8-27B",
        temperature=0.7,
        reasoning=True,
        load_in_4bit=True,
    ),
    "gemma-3-12b": ModelConfig(
        "Gemma-3-12B",
        "hf",
        "google/gemma-3-12b-it",
        temperature=0.7,
        max_new_tokens=4096,
        load_in_4bit=True,
    ),
    "llama3.1-8b": ModelConfig(
        "Llama-3.1-8B",
        "hf",
        "meta-llama/Llama-3.1-8B-Instruct",
        temperature=0.6,
        max_new_tokens=4096,
        load_in_4bit=True,
    ),
    "llama4-scout-17B": ModelConfig(
        "Llama-4-Scout-17B-16E",
        "hf",
        "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        temperature=0.6,
        max_new_tokens=4096,
        load_in_4bit=True,
    ),
}
