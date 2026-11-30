"""PCSR-Net for phenology-aware yield prediction."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    input_dim: int = 8
    num_stages: int = 4
    num_factors: int = 8
    d_model: int = 64
    factor_embed_dim: int = 8

    # Shared stage-wise weather encoder.
    tcn_dropout: float = 0.35

    # Scheme-3 phenology-specific query tokenizer.
    stage_query_heads: int = 2
    stage_query_dropout: float = 0.15
    stage_query_temperature: float = 1.0
    stage_query_gate_hidden: int = 64
    stage_query_gate_max: float = 1.0
    stage_query_gate_init: float = 0.05

    # Direct phenology-aware attention pooling across the four stage tokens.
    stage_attention_hidden_dim: int = 32
    stage_attention_dropout: float = 0.10
    stage_attention_temperature: float = 1.0
    stage_attention_score_init_std: float = 1e-3
    # Long-term climate encoder and climate-conditioned stage adapter (CCA).
    long_term_len: int = 12
    long_term_dim: int = 8
    climate_embed_dim: int = 32
    climate_conv_dropout: float = 0.15
    climate_adapter_dropout: float = 0.10
    climate_adapter_init_scale: float = 1e-2

    # Residual prediction head.
    repr_dropout: float = 0.50
    head_dropout: float = 0.45
    residual_init_scale: float = 1e-3

    @classmethod
    def from_checkpoint(cls, settings: dict) -> ModelConfig:
        # Older checkpoints also serialized settings of inactive model variants.
        obsolete = {"stage_attention_embedding_init_std", "climate_adapter_rank",
                    "climate_condition_max", "climate_adapter_residual_scale", "legacy_seed_compatible"}
        return cls(**{key: value for key, value in settings.items() if key not in obsolete})

    def validate(self) -> None:
        if int(self.input_dim) <= 0 or int(self.num_factors) <= 0:
            raise ValueError("input_dim and num_factors must be positive")
        if int(self.input_dim) != int(self.num_factors):
            raise ValueError("input_dim must equal num_factors for feature-wise weather embedding")
        if int(self.factor_embed_dim) <= 0:
            raise ValueError("factor_embed_dim must be positive")
        if int(self.long_term_len) <= 0 or int(self.long_term_dim) <= 0:
            raise ValueError("long_term_len and long_term_dim must be positive")
        if int(self.num_stages) != 4:
            raise ValueError("PCSR-Net requires exactly four phenological stages")
        if int(self.stage_query_heads) <= 0:
            raise ValueError("stage_query_heads must be positive")
        if int(self.d_model) <= 0 or int(self.d_model) % int(self.stage_query_heads) != 0:
            raise ValueError("d_model must be positive and divisible by stage_query_heads")
        if int(self.stage_attention_hidden_dim) <= 0:
            raise ValueError("stage_attention_hidden_dim must be positive")
        if float(self.stage_query_gate_max) <= 0.0:
            raise ValueError("stage_query_gate_max must be positive")
        if not (0.0 < float(self.stage_query_gate_init) < float(self.stage_query_gate_max)):
            raise ValueError("stage_query_gate_init must be in (0, stage_query_gate_max)")


class MaskedMeanPool(nn.Module):
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1)
        m = mask.bool().to(device=x.device).to(dtype=x.dtype).unsqueeze(-1)
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


class AbsoluteFeaturewiseInputEmbedding(nn.Module):
    """Embed an arbitrary selected subset of absolute-weather factors.

    Each retained scalar factor is first mapped independently to ``factor_embed_dim``.
    The retained factor embeddings are concatenated and projected to ``d_model``.
    No removed variable is represented by a zero-filled slot.
    """

    def __init__(
        self,
        input_dim: int,
        num_factors: int,
        d_model: int,
        factor_embed_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_factors = int(num_factors)
        if self.input_dim != self.num_factors:
            raise ValueError(
                f"input_dim must equal num_factors, got {input_dim} and {num_factors}"
            )
        self.factor_embed_dim = int(factor_embed_dim)
        if self.factor_embed_dim <= 0:
            raise ValueError("factor_embed_dim must be positive")
        self.concat_dim = self.num_factors * self.factor_embed_dim

        self.factor_linears = nn.ModuleList(
            [nn.Linear(1, self.factor_embed_dim, bias=False) for _ in range(self.num_factors)]
        )
        self.act = nn.GELU()
        self.input_projection = nn.Linear(self.concat_dim, int(d_model), bias=False)
        self.norm = nn.LayerNorm(int(d_model), elementwise_affine=False)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(
                f"weather input must be [B,L,{self.input_dim}], got {tuple(x.shape)}"
            )
        parts = [
            self.act(layer(x[..., f : f + 1]))
            for f, layer in enumerate(self.factor_linears)
        ]
        embedded = torch.cat(parts, dim=-1)
        return self.drop(self.norm(self.input_projection(embedded)))


class SharedStageWeatherEncoder(nn.Module):
    """One shared three-layer TCN applied separately to each hard phenological stage."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed = AbsoluteFeaturewiseInputEmbedding(
            cfg.input_dim,
            cfg.num_factors,
            cfg.d_model,
            cfg.factor_embed_dim,
            cfg.tcn_dropout,
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(cfg.d_model, cfg.d_model, 3, padding=1, dilation=1, bias=False),
                nn.Conv1d(cfg.d_model, cfg.d_model, 3, padding=2, dilation=2, bias=False),
                nn.Conv1d(cfg.d_model, cfg.d_model, 3, padding=4, dilation=4, bias=False),
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(cfg.d_model) for _ in range(3)])
        self.drop = nn.Dropout(float(cfg.tcn_dropout))
        self.act = nn.GELU()

    @staticmethod
    def _mask_channel(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return x
        return x * mask.bool().to(device=x.device).to(dtype=x.dtype).unsqueeze(1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is not None:
            x = x * mask.bool().to(device=x.device).to(dtype=x.dtype).unsqueeze(-1)
        e = self.embed(x)
        if mask is not None:
            e = e * mask.bool().to(device=e.device).to(dtype=e.dtype).unsqueeze(-1)
        h = e.transpose(1, 2)
        residual = h
        for conv, norm in zip(self.convs, self.norms):
            h = self._mask_channel(h, mask)
            y = conv(h).transpose(1, 2)
            y = self.drop(self.act(norm(y))).transpose(1, 2)
            y = self._mask_channel(y, mask)
            h = 0.5 * (y + residual)
            residual = h
        h = h.transpose(1, 2)
        if mask is not None:
            h = h * mask.bool().to(device=h.device).to(dtype=h.dtype).unsqueeze(-1)
        return h


class ShallowResidualHead(nn.Module):
    """Linear residual prediction head used by the PCSR-Net mainline."""

    def __init__(self, in_dim: int, dropout: float, init_scale: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(float(dropout)),
            nn.Linear(in_dim, 1),
        )
        final = self.net[-1]
        nn.init.normal_(final.weight, mean=0.0, std=float(init_scale))
        nn.init.zeros_(final.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PhenologySpecificQueryTokenizer(nn.Module):
    """Scheme-3 query tokenizer producing one representation per phenological stage.

    Each stage has a learnable semantic query. The query attends to the final daily
    TCN states, and a shared gate blends the raw attention representation with the
    masked-mean stage context.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_stages = int(cfg.num_stages)
        self.d_model = int(cfg.d_model)
        self.temperature = max(1e-6, float(cfg.stage_query_temperature))
        self.gate_max = float(cfg.stage_query_gate_max)

        self.stage_queries = nn.Parameter(torch.zeros(1, self.num_stages, self.d_model))
        nn.init.normal_(self.stage_queries, mean=0.0, std=0.02)

        self.query_norm = nn.LayerNorm(self.d_model)
        self.key_value_norm = nn.LayerNorm(self.d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=int(cfg.stage_query_heads),
            dropout=float(cfg.stage_query_dropout),
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(float(cfg.stage_query_dropout))


        # These two historical linear initializations advance the training RNG before
        # the active gate and stage pooling are initialized. Their weights are discarded.
        hidden = max(16, int(cfg.stage_query_gate_hidden))
        nn.Linear(self.d_model * 2, hidden)
        nn.Linear(hidden, self.d_model)
        self.gate_out = nn.Linear(self.d_model * 2, self.d_model)
        nn.init.zeros_(self.gate_out.weight)
        init_fraction = float(cfg.stage_query_gate_init) / self.gate_max
        init_logit = math.log(init_fraction / (1.0 - init_fraction))
        nn.init.constant_(self.gate_out.bias, init_logit)

    @staticmethod
    def _safe_valid_mask(
        mask: Optional[torch.Tensor],
        batch_size: int,
        length: int,
        device: torch.device,
    ) -> torch.Tensor:
        if mask is None:
            return torch.ones(batch_size, length, dtype=torch.bool, device=device)
        valid = mask.bool().to(device=device).clone()
        empty = ~valid.any(dim=1)
        if empty.any():
            valid[empty, 0] = True
        return valid

    def forward(
        self,
        stage_sequences: List[torch.Tensor],
        stage_masks: Optional[List[torch.Tensor]],
        mean_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if len(stage_sequences) != self.num_stages:
            raise ValueError(f"expected {self.num_stages} stage sequences")
        if mean_tokens.dim() != 3 or mean_tokens.shape[1] != self.num_stages:
            raise ValueError("mean_tokens must be [B,S,D]")

        out_tokens: List[torch.Tensor] = []

        for stage_index, hidden_states in enumerate(stage_sequences):
            batch_size, length, hidden_dim = hidden_states.shape
            if hidden_dim != self.d_model:
                raise ValueError(
                    f"stage {stage_index}: expected hidden dim {self.d_model}, got {hidden_dim}"
                )
            mask = None if stage_masks is None else stage_masks[stage_index]
            valid = self._safe_valid_mask(mask, batch_size, length, hidden_states.device)
            context = mean_tokens[:, stage_index, :]

            # Padded daily states are excluded from key/value projections and attention.
            hidden_masked = hidden_states * valid.to(dtype=hidden_states.dtype).unsqueeze(-1)
            key_value = self.key_value_norm(hidden_masked)
            query = self.stage_queries[:, stage_index : stage_index + 1, :].to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )
            query = self.query_norm(query.expand(batch_size, -1, -1)) / self.temperature
            # Keep the original attention kernel for numerical reproducibility.
            attention_out, _ = self.attn(
                query,
                key_value,
                key_value,
                key_padding_mask=~valid,
                need_weights=True,
                average_attn_weights=False,
            )
            attention = self.attn_drop(attention_out[:, 0, :])


            gate_input = torch.cat([context, attention], dim=-1)
            gate = self.gate_max * torch.sigmoid(self.gate_out(gate_input))
            token = (1.0 - gate) * context + gate * attention
            out_tokens.append(token)

        return torch.stack(out_tokens, dim=1)


class MonthlyClimateEncoder(nn.Module):
    """Equation (10): monthly projection, month embeddings and two residual conv blocks."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = int(cfg.climate_embed_dim)
        self.long_term_len = int(cfg.long_term_len)
        self.long_term_dim = int(cfg.long_term_dim)
        self.input_proj = nn.Linear(self.long_term_dim, d)
        self.month_embedding = nn.Parameter(torch.zeros(1, self.long_term_len, d))
        nn.init.normal_(self.month_embedding, mean=0.0, std=0.02)
        self.norm_in = nn.LayerNorm(d)
        self.conv1 = nn.Conv1d(d, d, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.LayerNorm(d)
        self.conv2 = nn.Conv1d(d, d, kernel_size=3, padding=1, bias=False)
        self.norm2_in = nn.LayerNorm(d)
        self.norm2_out = nn.LayerNorm(d)
        self.norm_out = nn.LayerNorm(d)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(cfg.climate_conv_dropout))
        self.output_dim = d

    def forward(self, long_term: torch.Tensor) -> torch.Tensor:
        if long_term is None or long_term.dim() != 3:
            raise ValueError("long_term [B,12,F] is required when climate module is enabled")
        if long_term.shape[1] != self.long_term_len or long_term.shape[2] != self.long_term_dim:
            raise ValueError(
                f"expected long_term [B,{self.long_term_len},{self.long_term_dim}], "
                f"got {tuple(long_term.shape)}"
            )
        x = torch.nan_to_num(long_term, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.input_proj(x) + self.month_embedding.to(device=x.device, dtype=x.dtype)

        # Each convolution has its own residual skip, as required by Eq. (10).
        y = self.conv1(self.norm_in(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.act(self.norm1(y)))
        y = self.conv2(self.norm2_in(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.act(self.norm2_out(y)))
        return self.norm_out(x).mean(dim=1)


class ClimateAdapter(nn.Module):
    """Equation (11): rank-16 climate/weather interaction without clipping."""

    def __init__(self, cfg: ModelConfig, climate_dim: int):
        super().__init__()
        rank = 16
        self.norm = nn.LayerNorm(cfg.d_model)
        self.down = nn.Linear(cfg.d_model, rank, bias=False)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(cfg.climate_adapter_dropout))
        self.condition = nn.Sequential(
            nn.LayerNorm(climate_dim),
            nn.Linear(climate_dim, rank, bias=False),
        )
        nn.init.zeros_(self.condition[-1].weight)
        self.up = nn.Linear(rank, cfg.d_model, bias=False)
        nn.init.normal_(self.up.weight, mean=0.0, std=float(cfg.climate_adapter_init_scale))

    def forward(
        self,
        stage_tokens: torch.Tensor,
        climate_context: torch.Tensor,
    ) -> torch.Tensor:
        weather = self.drop(self.act(self.down(self.norm(stage_tokens))))
        climate = self.condition(climate_context)
        interaction = weather * climate.unsqueeze(1)
        delta = self.up(interaction)
        out = stage_tokens + delta
        return out


class StageAttentionPooling(nn.Module):
    """Equations (12)-(13) without the additional shared stage embedding."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_stages = int(cfg.num_stages)
        self.d_model = int(cfg.d_model)
        hidden = max(8, int(cfg.stage_attention_hidden_dim))
        self.temperature = max(1e-6, float(cfg.stage_attention_temperature))
        self.token_norm = nn.LayerNorm(self.d_model)
        self.score_projection = nn.Linear(self.d_model, hidden, bias=True)
        self.activation = nn.Tanh()
        self.dropout = nn.Dropout(float(cfg.stage_attention_dropout))
        self.score_vector = nn.Linear(hidden, 1, bias=False)
        nn.init.xavier_uniform_(self.score_projection.weight)
        nn.init.zeros_(self.score_projection.bias)
        nn.init.normal_(self.score_vector.weight, mean=0.0, std=float(cfg.stage_attention_score_init_std))

    def forward(self, stage_tokens: torch.Tensor):
        if stage_tokens.dim() != 3 or stage_tokens.shape[1] != self.num_stages:
            raise ValueError("stage_tokens must have shape [B,4,D]")
        hidden = self.dropout(self.activation(self.score_projection(self.token_norm(stage_tokens))))
        logits = self.score_vector(hidden).squeeze(-1)
        weights = torch.softmax(logits / self.temperature, dim=1)
        season_repr = torch.sum(weights.unsqueeze(-1) * stage_tokens, dim=1)
        return season_repr


class PCSRNet(nn.Module):
    """Predict yield as a historical baseline plus a climate-conditioned weather correction."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.num_stages = int(cfg.num_stages)
        self.mean_pool = MaskedMeanPool()
        self.stage_encoder = SharedStageWeatherEncoder(cfg)
        self.climate_encoder = MonthlyClimateEncoder(cfg)
        self.climate_adapter = ClimateAdapter(cfg, self.climate_encoder.output_dim)
        self.repr_dropout = nn.Dropout(float(cfg.repr_dropout))
        self.global_head = ShallowResidualHead(
            in_dim=cfg.d_model,
            dropout=cfg.head_dropout,
            init_scale=cfg.residual_init_scale,
        )
        self.stage_query_tokenizer = PhenologySpecificQueryTokenizer(cfg)
        self.stage_attention_fusion = StageAttentionPooling(cfg)

    def _encode_stages(
        self,
        stages_x: List[torch.Tensor],
        stages_m: Optional[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if len(stages_x) != self.num_stages:
            raise ValueError(f"expected {self.num_stages} stages, got {len(stages_x)}")
        if stages_m is not None and len(stages_m) != self.num_stages:
            raise ValueError(f"expected {self.num_stages} stage masks, got {len(stages_m)}")

        tokens: List[torch.Tensor] = []
        sequences: List[torch.Tensor] = []
        for stage_index in range(self.num_stages):
            mask = None if stages_m is None else stages_m[stage_index]
            hidden = self.stage_encoder(stages_x[stage_index], mask)
            sequences.append(hidden)
            tokens.append(self.mean_pool(hidden, mask))
        return torch.stack(tokens, dim=1), sequences

    def forward(
        self,
        *,
        stages_x: List[torch.Tensor],
        stages_m: Optional[List[torch.Tensor]],
        baseline: torch.Tensor,
        long_term: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if baseline.dim() == 1:
            baseline = baseline.unsqueeze(-1)
        if baseline.dim() != 2 or baseline.shape[-1] != 1:
            raise ValueError("baseline must have shape [B] or [B,1]")
        if long_term is None:
            raise ValueError("long_term [B,12,F] is required by the PCSR-Net climate branch")


        mean_tokens, sequences = self._encode_stages(stages_x, stages_m)
        stage_tokens = self.stage_query_tokenizer(sequences, stages_m, mean_tokens)
        climate_context = self.climate_encoder(long_term).to(dtype=baseline.dtype)
        adapted_tokens = self.climate_adapter(stage_tokens, climate_context)
        season_repr = self.stage_attention_fusion(adapted_tokens)
        correction = self.global_head(self.repr_dropout(season_repr))
        return {"yield": baseline + correction}


def create_model(
    input_dim: int = 8,
    num_stages: int = 4,
    d_model: int = 64,
    tcn_dropout: float = 0.35,
    head_dropout: float = 0.45,
    stage_query_heads: int = 2,
    stage_query_dropout: float = 0.15,
    stage_query_temperature: float = 1.0,
    stage_query_gate_hidden: int = 64,
    stage_query_gate_max: float = 1.0,
    stage_query_gate_init: float = 0.05,
    stage_attention_hidden_dim: int = 32,
    stage_attention_dropout: float = 0.10,
    stage_attention_temperature: float = 1.0,
    stage_attention_score_init_std: float = 1e-3,
    long_term_len: int = 12,
    long_term_dim: int = 8,
    climate_embed_dim: int = 32,
    climate_conv_dropout: float = 0.15,
    climate_adapter_dropout: float = 0.10,
    climate_adapter_init_scale: float = 1e-2,
    repr_dropout: float = 0.50,
    residual_init_scale: float = 1e-3,
    factor_embed_dim: int = 8,
) -> PCSRNet:
    cfg = ModelConfig(
        input_dim=int(input_dim), num_stages=int(num_stages), num_factors=int(input_dim),
        d_model=int(d_model), factor_embed_dim=int(factor_embed_dim), tcn_dropout=float(tcn_dropout),
        stage_query_heads=int(stage_query_heads), stage_query_dropout=float(stage_query_dropout),
        stage_query_temperature=float(stage_query_temperature), stage_query_gate_hidden=int(stage_query_gate_hidden),
        stage_query_gate_max=float(stage_query_gate_max), stage_query_gate_init=float(stage_query_gate_init),
        stage_attention_hidden_dim=int(stage_attention_hidden_dim), stage_attention_dropout=float(stage_attention_dropout),
        stage_attention_temperature=float(stage_attention_temperature), stage_attention_score_init_std=float(stage_attention_score_init_std),
        long_term_len=int(long_term_len), long_term_dim=int(long_term_dim),
        climate_embed_dim=int(climate_embed_dim), climate_conv_dropout=float(climate_conv_dropout),
        climate_adapter_dropout=float(climate_adapter_dropout),
        climate_adapter_init_scale=float(climate_adapter_init_scale), repr_dropout=float(repr_dropout),
        head_dropout=float(head_dropout), residual_init_scale=float(residual_init_scale),
    )
    return PCSRNet(cfg)
