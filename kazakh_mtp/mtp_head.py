"""The Qwen3.5 MTP draft head, as vLLM runs it, in a trainable form.

At position i the head reads the main model's last hidden state (after its
final norm) and the embedding of token i+1, and predicts token i+2. The output
head and the embeddings are the main model's own, so they are not part of this
module. Parameter names match the checkpoint's `mtp.*` names.

For a second guess vLLM runs the same layer once more, at position i+1: it
reads the head's own state from position i and the first guess, and predicts
token i+3. It attends to the first-pass keys at positions up to i and to itself.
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
    apply_rotary_pos_emb,
    repeat_kv,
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
        inputs = self._project(hidden, next_embeds)
        hidden = self.layers[0](
            inputs, position_embeddings=self._positions(inputs, 0)
        )
        return self.norm(hidden)

    def two_guesses(self, hidden, next_embeds, after_embeds):
        """Return the states of both guesses, each (batch, length, hidden_size).

        `after_embeds[:, i]` embeds token i+2, taken as the first guess at i.
        """
        first = self(hidden, next_embeds)
        length = hidden.shape[1]
        past = self._project(hidden, next_embeds)
        inputs = self._project(first, after_embeds)

        layer = self.layers[0]
        _, past_keys, past_values = self._attention_states(past, 0)
        queries, keys, values = self._attention_states(inputs, 1)
        attn = layer.self_attn
        # Query i sees the first-pass keys 0..i and, of the second-pass keys,
        # only its own.
        ones = torch.ones(length, length, dtype=torch.bool, device=hidden.device)
        mask = torch.cat([ones.tril(), ones.tril().triu()], dim=1)
        out = F.scaled_dot_product_attention(
            queries[0],
            torch.cat([past_keys, keys], dim=2),
            torch.cat([past_values, values], dim=2),
            attn_mask=mask,
        ).transpose(1, 2).flatten(2)
        out = inputs + attn.o_proj(out * torch.sigmoid(queries[1]))
        out = out + layer.mlp(layer.post_attention_layernorm(out))
        return first, self.norm(out)

    def _project(self, hidden, next_embeds):
        return self.fc(torch.cat(
            [self.pre_fc_norm_embedding(next_embeds), self.pre_fc_norm_hidden(hidden)],
            dim=-1,
        ))

    def _positions(self, like, offset):
        batch, length, _ = like.shape
        positions = torch.arange(length, device=like.device) + offset
        return self.rotary(like, positions.expand(batch, -1))

    def _attention_states(self, inputs, offset):
        """((queries, gate), keys, values) of the layer's attention."""
        attn = self.layers[0].self_attn
        normed = self.layers[0].input_layernorm(inputs)
        shape = (*normed.shape[:-1], -1, attn.head_dim)
        queries, gate = attn.q_proj(normed).view(
            *normed.shape[:-1], -1, 2 * attn.head_dim
        ).chunk(2, dim=-1)
        queries = attn.q_norm(queries).transpose(1, 2)
        keys = attn.k_norm(attn.k_proj(normed).view(shape)).transpose(1, 2)
        values = attn.v_proj(normed).view(shape).transpose(1, 2)
        queries, keys = apply_rotary_pos_emb(
            queries, keys, *self._positions(inputs, offset)
        )
        groups = attn.num_key_value_groups
        return (
            (queries, gate.flatten(2)),
            repeat_kv(keys, groups),
            repeat_kv(values, groups),
        )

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
