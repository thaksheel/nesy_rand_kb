import gc
import json
import os
import random
import time
from typing import Dict, List
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
)
from openai import OpenAI
from anthropic import Anthropic
from transformers import LogitsProcessorList

from .config import ModelConfig

TOKEN_ENV = {
    "openai": "OPENAI_TOKEN",
    "anthropic": "ANTHROPIC_TOKEN",
    "hf": "HF_TOKEN",
    "mock": "",
}
CLAUDE_NO_SAMPLING = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-fable-5",
)


class LLM:
    """One interface over the OpenAI, Anthropic and Hugging Face APIs, plus a mock model.

    Calls run one at a time. Each call returns the response text, token
    counts and wall-clock seconds.

    Parameters
    ----------
    cfg : ModelConfig

    Notes
    -----
    Whether a model may think is decided per call by ``invoke(..., thinking=...)``:

    - Hugging Face: ``enable_thinking`` is passed to the chat template, which
        turns Qwen3 thinking off. With thinking on, a logits processor caps the
        ``<think>`` block at ``max_new_tokens - answer_reserve`` tokens.
    - OpenAI reasoning models: ``reasoning_effort`` with thinking,
        ``no_thinking_effort`` without.
    - Anthropic: extended thinking is enabled only with thinking.
    """

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        env = cfg.token_env or TOKEN_ENV[cfg.provider]
        token = os.getenv(env) if env else None
        self.client = self.model = self.tokenizer = self.budget = None
        if cfg.provider == "openai":
            self.client = OpenAI(api_key=token, max_retries=cfg.max_retries)
        elif cfg.provider == "anthropic":
            self.client = Anthropic(api_key=token, max_retries=cfg.max_retries)
        elif cfg.provider == "hf":
            quant = None
            if cfg.load_in_4bit:
                quant = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=token)
            self.model = AutoModelForCausalLM.from_pretrained(
                cfg.model_id,
                quantization_config=quant,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                token=token,
            )
            if cfg.adapter_path:
                self.model = PeftModel.from_pretrained(self.model, cfg.adapter_path)
            self.model.eval()
            vocab = self.tokenizer.get_vocab()
            if "<think>" in vocab and "</think>" in vocab:
                tok, limit = self.tokenizer, cfg.max_new_tokens - cfg.answer_reserve

                class ThinkingBudget(LogitsProcessor):
                    """Forces ``</think>`` once the open thinking block reaches `limit` tokens."""

                    start = tok.convert_tokens_to_ids("<think>")
                    end = tok.convert_tokens_to_ids("</think>")
                    forced = tok.encode(
                        "\n\nConsidering the limited time by the user, I have to give the solution "
                        "based on the thinking directly now.\n",
                        add_special_tokens=False,
                    ) + [tok.convert_tokens_to_ids("</think>")]

                    def __call__(self, input_ids, scores):
                        for b in range(input_ids.shape[0]):
                            ids = input_ids[b].tolist()
                            if self.start not in ids:
                                continue
                            s = len(ids) - 1 - ids[::-1].index(self.start)
                            if self.end in ids[s + 1 :]:
                                continue
                            k = len(ids) - s - 1 - limit
                            if k >= 0:
                                scores[b, :] = float("-inf")
                                scores[b, self.forced[min(k, len(self.forced) - 1)]] = (
                                    0.0
                                )
                        return scores

                self.budget = ThinkingBudget()

    def invoke(self, messages: List[Dict[str, str]], thinking: bool = False) -> Dict:
        """Send chat messages and return the response with its usage.

        Parameters
        ----------
        messages : list of dict
            ``[{"role": "system" | "user", "content": str}, ...]``.
        thinking : bool, default=False
            Let the model reason before answering, if it can.

        Returns
        -------
        dict
            ``response`` (str, with any visible thinking inside ``<think>`` tags),
            ``input_tokens``, ``output_tokens`` (thinking included),
            ``reasoning_tokens`` and ``seconds``.
        """
        c = self.cfg
        start = time.perf_counter()
        reasoning_tokens = 0
        if c.provider == "mock":
            prompt = " ".join(m["content"] for m in messages)
            response = json.dumps(
                {
                    "reasoning": "mock",
                    "steps": random.randint(1, 6),
                    "answer": random.choice([True, False]),
                }
            )
            input_tokens, output_tokens = len(prompt) // 4, len(response) // 4

        elif c.provider == "openai":
            kwargs = dict(
                model=c.model_id, input=messages, max_output_tokens=c.max_new_tokens
            )
            if c.reasoning:
                effort = c.reasoning_effort if thinking else c.no_thinking_effort
                if effort:
                    kwargs["reasoning"] = {"effort": effort}
            else:
                kwargs["temperature"] = c.temperature
            r = self.client.responses.create(**kwargs)
            response = r.output_text
            input_tokens, output_tokens = r.usage.input_tokens, r.usage.output_tokens
            details = getattr(r.usage, "output_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0

        elif c.provider == "anthropic":
            system = "\n\n".join(
                m["content"] for m in messages if m["role"] == "system"
            )
            kwargs = dict(
                model=c.model_id,
                max_tokens=c.max_new_tokens,
                system=system,
                messages=[m for m in messages if m["role"] != "system"],
            )
            if thinking and c.reasoning:
                kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": max(1024, c.max_new_tokens - c.answer_reserve),
                }
            elif not c.model_id.startswith(CLAUDE_NO_SAMPLING):
                kwargs["temperature"] = c.temperature
            r = self.client.messages.create(**kwargs)
            text = "".join(b.text for b in r.content if b.type == "text")
            thoughts = "\n".join(b.thinking for b in r.content if b.type == "thinking")
            response = f"<think>\n{thoughts}\n</think>\n\n{text}" if thoughts else text
            input_tokens, output_tokens = r.usage.input_tokens, r.usage.output_tokens

        else:
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
            except Exception:
                merged = [
                    {
                        "role": "user",
                        "content": "\n\n".join(m["content"] for m in messages),
                    }
                ]
                prompt = self.tokenizer.apply_chat_template(
                    merged,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
            inputs = self.tokenizer(
                prompt, return_tensors="pt", add_special_tokens=False
            ).to(self.model.device)
            gen = dict(
                max_new_tokens=c.max_new_tokens,
                do_sample=c.temperature > 0,
                pad_token_id=(
                    self.tokenizer.eos_token_id
                    if self.tokenizer.pad_token_id is None
                    else self.tokenizer.pad_token_id
                ),
            )
            if c.temperature > 0:
                gen["temperature"] = c.temperature
            if thinking and self.budget is not None:
                gen["logits_processor"] = LogitsProcessorList([self.budget])
            with torch.no_grad():
                out = self.model.generate(**inputs, **gen)
            new = out[0, inputs.input_ids.shape[1] :]
            response = self.tokenizer.decode(new, skip_special_tokens=True)
            input_tokens, output_tokens = int(inputs.input_ids.shape[1]), int(len(new))
            if "</think>" in response:
                reasoning_tokens = len(
                    self.tokenizer(
                        response.split("</think>")[0], add_special_tokens=False
                    ).input_ids
                )

        return dict(
            response=response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            seconds=time.perf_counter() - start,
        )

    def close(self):
        """Free the model, and GPU memory for Hugging Face models."""
        self.client = self.model = self.tokenizer = self.budget = None
        if self.cfg.provider == "hf":
            gc.collect()
            torch.cuda.empty_cache()
