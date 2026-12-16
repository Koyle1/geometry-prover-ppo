"""A frozen Llama backbone shared by the PPO policy, critic, and KL reference."""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig,
                          LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast)
from .lean import prompt, extract


@dataclass(frozen=True)
class Config:
    model: str
    revision: str
    seed: int
    lora_rank: int
    max_prompt: int
    max_new: int
    temperature: float
    rollouts_per_rank: int
    updates: int
    epochs: int
    learning_rate: float
    value_learning_rate: float
    clip: float
    value_weight: float
    kl: float
    gae_lambda: float
    max_grad_norm: float
    save_every: int

    @classmethod
    def load(cls, path):
        c = cls(**json.loads(Path(path).read_text()))
        if min(c.max_prompt, c.max_new, c.rollouts_per_rank, c.epochs, c.updates,
               c.learning_rate, c.value_learning_rate, c.temperature, c.max_grad_norm,
               c.lora_rank, c.save_every) <= 0:
            raise ValueError("Lengths, counts, rates and temperature must be positive")
        if not (0 < c.clip < 1 and 0 <= c.gae_lambda <= 1 and c.kl >= 0 and c.value_weight > 0):
            raise ValueError("Invalid PPO coefficients")
        return c


def tiny_model():
    """Random Llama and a minimal proof vocabulary for offline integration tests."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    words = ["<unk>", "<eos>", "rfl", "assumption", "simp", "constructor", "trivial"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token=words[0], eos_token=words[1])
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        bos_token_id=None, eos_token_id=1,
    ))
    return model, tok


class Policy:
    def __init__(self, cfg, device, adapter=None, training=True):
        self.cfg, self.device = cfg, device
        torch.manual_seed(cfg.seed)
        if cfg.model == "tiny":
            base, self.tok = tiny_model()
            base.to(device)
        else:
            if device.type != "cuda" or not torch.cuda.is_bf16_supported():
                raise RuntimeError("The 7B training profile needs a BF16-capable CUDA GPU")
            self.tok = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
            base = AutoModelForCausalLM.from_pretrained(
                cfg.model, revision=cfg.revision, device_map={"": device.index},
                dtype=torch.bfloat16, attn_implementation="sdpa",
            )
        self.revision = getattr(base.config, "_commit_hash", None) or cfg.revision
        if base.config.model_type != "llama" or base.config.attention_dropout:
            raise ValueError("Use a Llama checkpoint with zero attention dropout")
        if cfg.max_prompt + cfg.max_new > base.config.max_position_embeddings:
            raise ValueError("Generation budget exceeds model context")
        self.model = get_peft_model(base, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=cfg.lora_rank, lora_alpha=2 * cfg.lora_rank,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.0,
            bias="none",
        ))
        self.value = nn.Linear(base.config.hidden_size, 1, device=device, dtype=torch.float32)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)
        if adapter:
            state = load_file(str(Path(adapter) / "adapter_model.safetensors"))
            result = set_peft_model_state_dict(self.model, state)
            if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
                raise ValueError("Incompatible LoRA state")
            self.value.load_state_dict(load_file(str(Path(adapter) / "critic.safetensors")))
        if training and cfg.model != "tiny":
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.actor_params = [p for p in self.model.parameters() if p.requires_grad]
        self.params = self.actor_params + list(self.value.parameters())
        self.generation = GenerationConfig(
            do_sample=True, temperature=cfg.temperature, top_k=0, top_p=1.0,
            max_new_tokens=cfg.max_new, eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.eos_token_id, use_cache=True,
        )

    def encode(self, row):
        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt(row)}], tokenize=True, add_generation_prompt=True,
        )
        if len(ids) > self.cfg.max_prompt:
            raise ValueError(f"{row['id']} needs {len(ids)} prompt tokens. Increase max_prompt.")
        return torch.tensor([ids], device=self.device, dtype=torch.long)

    @torch.no_grad()
    def sample(self, row):
        self.model.eval()
        ids = self.encode(row)
        seq = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=self.generation,
            use_model_defaults=False,
        )
        n = ids.shape[1]
        answer = self.tok.decode(seq[0, n:], skip_special_tokens=True)
        return seq, n, extract(answer, row["statement"])

    def _logps(self, states, actions):
        logits = self.model.get_base_model().lm_head(states).float() / self.cfg.temperature
        return -nn.functional.cross_entropy(logits, actions, reduction="none")

    def score(self, seq, n):
        # The state before each sampled token predicts that token, including EOS.
        # Avoid materializing prompt logits and retaining a full vocabulary per step.
        base = self.model.get_base_model()
        hidden = base.model(input_ids=seq[:, :-1], use_cache=False).last_hidden_state[0, n-1:]
        actions = seq[0, n:]
        parts = []
        for h, a in zip(hidden.split(64), actions.split(64)):
            if torch.is_grad_enabled():
                parts.append(checkpoint(self._logps, h, a, use_reentrant=False))
            else:
                parts.append(self._logps(h, a))
        return torch.cat(parts), self.value(hidden.float()).squeeze(-1)
