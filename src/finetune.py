import json
import os
from typing import List

import numpy as np

from .config import FinetuneConfig, ModelConfig
from .data import Example
from .prompts import BINARY, Prompt, PromptBuilder


def finetune(
    cfg: FinetuneConfig, base: ModelConfig, train: List[Example], name: str
) -> str:
    """Fine-tune `base` with QLoRA on `train` and save the adapter.

    Each example is the zero-shot prompt used in the evaluation, followed by
    the gold answer as the JSON the evaluation expects (``{"answer": true}``).
    The loss is computed on the answer only. Training runs one example at a
    time with gradient accumulation, and the loss is printed as it goes.

    Parameters
    ----------
    cfg : FinetuneConfig
    base : ModelConfig
        Hugging Face model to fine-tune, e.g. ``MODELS["qwen2.5-7b"]``.
    train : list of Example
        Training examples of one dataset.
    name : str
        Name of the training set; the adapter goes to ``<cfg.out_dir>/<name>``.

    Returns
    -------
    str
        Path of the adapter. If it already exists, training is skipped.
    """
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    out = os.path.join(cfg.out_dir, name)
    if os.path.exists(os.path.join(out, "adapter_config.json")):
        print(f"Adapter for {name} already exists at {out}; skipping training.")
        return out
    torch.manual_seed(cfg.seed)
    token = os.getenv(base.token_env or "HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(base.model_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        base.model_id,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=token,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    builder = PromptBuilder(Prompt(), train)
    data = []
    for ex in train:
        prompt = tokenizer.apply_chat_template(
            builder.messages(ex),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        value = ex.label.lower() if tuple(ex.options) == BINARY else f'"{ex.label}"'
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        answer_ids = tokenizer(
            f'{{"answer": {value}}}' + tokenizer.eos_token, add_special_tokens=False
        ).input_ids
        ids = (prompt_ids + answer_ids)[-cfg.max_length :]
        labels = ([-100] * len(prompt_ids) + answer_ids)[-cfg.max_length :]
        data.append((ids, labels))

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
    total_steps = max(1, cfg.epochs * len(data) // cfg.batch_accumulation)
    warmup = max(1, total_steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup) * max(0.0, 1 - step / total_steps),
    )
    rng = np.random.default_rng(cfg.seed)
    log, running, step = [], [], 0
    model.train()
    for epoch in range(cfg.epochs):
        bar = tqdm(
            rng.permutation(len(data)), desc=f"{name} epoch {epoch + 1}/{cfg.epochs}"
        )
        for i, idx in enumerate(bar):
            ids, labels = data[idx]
            batch = dict(
                input_ids=torch.tensor([ids], device=model.device),
                labels=torch.tensor([labels], device=model.device),
            )
            loss = model(**batch).loss / cfg.batch_accumulation
            loss.backward()
            running.append(loss.item() * cfg.batch_accumulation)
            if (i + 1) % cfg.batch_accumulation == 0 or i + 1 == len(data):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                mean = float(np.mean(running))
                log.append(
                    dict(
                        epoch=epoch + 1,
                        step=step,
                        loss=mean,
                        lr=scheduler.get_last_lr()[0],
                    )
                )
                bar.set_postfix(loss=f"{mean:.4f}")
                running = []

    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    with open(os.path.join(out, "train_log.json"), "w") as f:
        json.dump(
            dict(train_examples=len(data), config=vars(cfg), log=log), f, indent=1
        )
    del model
    torch.cuda.empty_cache()
    return out
