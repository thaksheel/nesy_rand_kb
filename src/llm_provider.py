import gc
import json
import os
import random
from typing import Dict, List

from .config import ModelConfig
from .utils import LLMOut

DEFAULT_TOKEN_ENV = {
    "openai": "OPENAI_TOKEN",
    "anthropic": "ANTHROPIC_TOKEN",
    "hf": "HF_TOKEN",
    "mock": "",
}
OPENAI_REASONING = ("gpt-5", "gpt-6", "o1", "o3", "o4")
CLAUDE_NO_SAMPLING = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-fable-5",
)


def thinking_budget(tokenizer, budget: int):
    """Logits processor that caps Qwen-style ``<think>`` sections inside one generate() call.

    Once thinking reaches `budget` tokens it forces Qwen's stop-thinking phrase
    and ``</think>``, so the rest of ``max_new_tokens`` goes to the final answer.
    """
    from transformers import LogitsProcessor

    class ThinkingBudge(LogitsProcessor):
        STOP = (
            "\n\nConsidering the limited time by the user, I have to give the "
            "solution based on the thinking directly now.\n"
        )

        def __init__(self):
            self.start = tokenizer.convert_tokens_to_ids("<think>")
            self.end = tokenizer.convert_tokens_to_ids("</think>")
            self.forced = tokenizer.encode(self.STOP, add_special_tokens=False) + [
                self.end
            ]

        def __call__(self, input_ids, scores):
            for b in range(input_ids.shape[0]):
                ids = input_ids[b].tolist()
                if self.start not in ids:
                    continue
                s = len(ids) - 1 - ids[::-1].index(self.start)
                if self.end in ids[s + 1 :]:
                    continue
                k = len(ids) - s - 1 - budget
                if k >= 0:
                    scores[b, :] = float("-inf")
                    scores[b, self.forced[min(k, len(self.forced) - 1)]] = 0.0
            return scores

    return ThinkingBudge()


class LLMProvider:
    """One interface over OpenAI, Anthropic, Hugging Face and a mock model.

    Parameters
    ----------
    cfg : ModelConfig
        Model, provider and decoding settings.

    Notes
    -----
    OpenAI reasoning models (GPT-5, GPT-6, o-series) get `reasoning_effort`
    and no temperature; GPT-4 models get the temperature. Claude 5 models get
    `effort` and no temperature. Hugging Face chat models use their chat
    template, and models with ``<think>`` tokens get a thinking budget of
    ``max_new_tokens - answer_reserve``.
    """

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.tokenizer = None
        env = cfg.token_env or DEFAULT_TOKEN_ENV[cfg.provider]
        self.token = os.getenv(env) if env else None
        init = {
            "openai": self.init_openai,
            "anthropic": self.init_anthropic,
            "hf": self.init_hf,
            "mock": lambda: None,
        }
        self.llm = init[cfg.provider]()

    @property
    def parallel(self) -> bool:
        """Whether calls may run in parallel threads."""
        return self.cfg.provider != "hf"

    @staticmethod
    def _text(msg) -> str:
        """Final answer text, with any thinking summary wrapped in ``<think>`` tags."""
        if isinstance(msg.content, str):
            return msg.content
        thinking, text = [], []
        for b in msg.content:
            if not isinstance(b, dict):
                continue
            if b.get("type") in ("text", "output_text"):
                text.append(b.get("text", ""))
            elif b.get("type") == "thinking" and b.get("thinking"):
                thinking.append(b["thinking"])
            elif b.get("type") == "reasoning":
                thinking.extend(
                    s.get("text", "")
                    for s in b.get("summary", [])
                    if isinstance(s, dict)
                )
        answer = "".join(text)
        if not thinking:
            return answer
        return "<think>\n" + "\n".join(thinking) + "\n</think>\n\n" + answer

    def invoke(self, messages: List[Dict[str, str]]) -> LLMOut:
        """Send chat messages and return the response with its token usage.

        Parameters
        ----------
        messages : list of dict
            ``[{"role": "system" | "user" | "assistant", "content": str}, ...]``.

        Returns
        -------
        LLMOut
        """
        c = self.cfg
        if c.provider == "mock":
            return self._mock(messages)
        if c.provider == "hf":
            p = self.build_prompt(messages)
            response = self.llm.invoke(p)
            return LLMOut(
                response=response,
                input_token=len(self.tokenizer(str(p)).input_ids),
                output_token=len(self.tokenizer(response).input_ids),
                model_name=c.model_id,
                provider=c.provider,
            )
        msg = self.llm.invoke(messages)
        usage = msg.usage_metadata or {}
        details = usage.get("output_token_details") or {}
        return LLMOut(
            response=self._text(msg),
            input_token=usage.get("input_tokens", 0),
            output_token=usage.get("output_tokens", 0),
            model_name=c.model_id,
            provider=c.provider,
            reasoning_token=details.get("reasoning", 0),
        )

    def _mock(self, messages: List[Dict[str, str]]) -> LLMOut:
        text = " ".join(m["content"] for m in messages)
        answer = random.choice([True, False])
        response = json.dumps(
            {"reasoning": "mock", "steps": random.randint(1, 6), "answer": answer}
        )
        return LLMOut(
            response, len(text) // 4, len(response) // 4, self.cfg.model_id, "mock"
        )

    def init_openai(self):
        from langchain_openai import ChatOpenAI

        c = self.cfg
        kwargs = {
            "model": c.model_id,
            "api_key": self.token,
            "max_retries": c.max_retries,
            "max_tokens": c.max_new_tokens,
        }
        is_reasoning = c.model_id.startswith(OPENAI_REASONING)
        if is_reasoning and c.reasoning_effort is not None:
            reasoning = {"effort": c.reasoning_effort}
            if c.reasoning_summary:
                reasoning["summary"] = c.reasoning_summary
            kwargs["reasoning"] = reasoning
            kwargs["use_responses_api"] = True
        if not is_reasoning or c.reasoning_effort == "none":
            kwargs["temperature"] = c.temperature
        return ChatOpenAI(**kwargs)

    def init_anthropic(self):
        from langchain_anthropic import ChatAnthropic

        c = self.cfg
        kwargs = {
            "model": c.model_id,
            "api_key": self.token,
            "max_tokens": c.max_new_tokens,
            "max_retries": c.max_retries,
        }
        claude5 = c.model_id.startswith(CLAUDE_NO_SAMPLING)
        if claude5 and c.reasoning_effort is not None:
            kwargs["effort"] = c.reasoning_effort
        if c.reasoning_summary:
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        if not claude5:
            kwargs["temperature"] = c.temperature
        return ChatAnthropic(**kwargs)

    def init_hf(self):
        import torch
        from langchain_huggingface import HuggingFacePipeline
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            LogitsProcessorList,
            pipeline,
        )

        c = self.cfg
        quant = None
        if c.load_in_4bit:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        self.tokenizer = AutoTokenizer.from_pretrained(c.model_id, token=self.token)
        model = AutoModelForCausalLM.from_pretrained(
            c.model_id,
            quantization_config=quant,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=self.token,
        )
        gen_kwargs = {}
        vocab = self.tokenizer.get_vocab()
        if "<think>" in vocab and "</think>" in vocab:
            budget = c.max_new_tokens - c.answer_reserve
            gen_kwargs["logits_processor"] = LogitsProcessorList(
                [thinking_budget(self.tokenizer, budget)]
            )
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
            max_new_tokens=c.max_new_tokens,
            do_sample=c.temperature > 0,
            temperature=c.temperature if c.temperature > 0 else None,
            return_full_text=False,
            **gen_kwargs,
        )
        return HuggingFacePipeline(pipeline=pipe)

    def build_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Apply the tokenizer's chat template, or a plain role-tagged layout."""
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        text = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages)
        return text + "<|assistant|>\n"

    def close(self):
        """Free the model, and GPU memory for Hugging Face models."""
        self.llm = None
        if self.cfg.provider == "hf":
            import torch

            gc.collect()
            torch.cuda.empty_cache()
