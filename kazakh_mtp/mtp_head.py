"""The Qwen3.5 MTP draft head, as vLLM runs it, in a trainable form.

At position i the head reads the main model's last hidden state (after its
final norm) and the embedding of token i+1, and predicts token i+2. The output
head and the embeddings are the main model's own, so they are not part of this
module. Parameter names match the checkpoint's `mtp.*` names.
"""

import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

PREFIX = "mtp."


class MTPHead(nn.Module):
    def __init__(self, config):
        """`config` is the main model's Qwen3_5TextConfig."""
        super().__init__()
        if config.mtp_num_hidden_layers != 1:
            raise ValueError("only a one-layer head is supported")
        config = copy.deepcopy(config)
        # The head's one layer is ordinary attention, never the recurrent kind.
        config.layer_types = ["full_attention"]
        config._attn_implementation = "sdpa"
        size, eps = config.hidden_size, config.rms_norm_eps
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(size, eps=eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(size, eps=eps)
        self.fc = nn.Linear(2 * size, size, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(config, 0)])
        self.norm = Qwen3_5RMSNorm(size, eps=eps)
        self.rotary = Qwen3_5TextRotaryEmbedding(config)

    def forward(self, hidden, next_embeds):
        """Both inputs are (batch, length, hidden_size). Pad on the right."""
        batch, length, _ = hidden.shape
        hidden = self.fc(torch.cat(
            [self.pre_fc_norm_embedding(next_embeds), self.pre_fc_norm_hidden(hidden)],
            dim=-1,
        ))
        positions = torch.arange(length, device=hidden.device).expand(batch, -1)
        hidden = self.layers[0](
            hidden, position_embeddings=self.rotary(hidden, positions)
        )
        return self.norm(hidden)

    @staticmethod
    def logits(hidden, embedding_weight):
        """The tied output head."""
        return F.linear(hidden, embedding_weight)


def load_head(checkpoint, config):
    """Build an MTPHead from the mtp.* tensors of a local checkpoint folder."""
    from safetensors import safe_open

    tensors = {}
    for shard in sorted(Path(checkpoint).glob("*.safetensors")):
        with safe_open(shard, framework="pt") as stream:
            for name in stream.keys():
                if name.startswith(PREFIX):
                    tensors[name[len(PREFIX):]] = stream.get_tensor(name)
    head = MTPHead(config)
    head.load_state_dict(tensors)
    return head
