"""Learned token proposals for the registered ProcessGraph-to-SSA route."""
from __future__ import annotations

from math import sqrt
from pathlib import Path
from typing import Sequence

from ..abstraction import AbstractTensor as AT
from .attention import _Affine, _parameter
from .graph_translation_network import TransformerCellSpec, TransformerUnavailableError
from .module import Module
from .training_data_store import TrainingView
from .transformer import (
    TransformerDecoder, TransformerDecoderLayer, TransformerEncoder, TransformerEncoderLayer,
)


class ProcessGraphToSSACell(Module):
    """An encoder-decoder over exact compiler token IDs and a frozen vocabulary.

    Index 0 starts decoding and index 1 stops it. Other indices are local to
    the checkpoint, which retains the ordered compiler ID vocabulary. The
    output is a token proposal for the existing exact compiler route.
    """

    def __init__(self, spec: TransformerCellSpec, vocabulary: Sequence[int], *, dtype="float32"):
        super().__init__()
        if (spec.source_form, spec.target_form) != ("process_graph", "ssa"):
            raise ValueError("This cell accepts the process_graph to ssa route")
        self.spec = spec
        self.vocabulary = tuple(map(int, vocabulary))
        if len(self.vocabulary) != spec.vocabulary_size or len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("The ordered compiler token vocabulary must match the cell specification")
        if min(spec.encoder_layers, spec.decoder_layers, spec.maximum_tokens) < 1:
            raise ValueError("The cell requires positive depth and sequence capacity")
        self._token_indices = {token: index for index, token in enumerate(self.vocabulary, start=2)}
        self.num_classes = 2 + len(self.vocabulary)
        self.checkpoint_uri: str | None = None
        width = spec.model_width
        self.encoder = TransformerEncoder(
            TransformerEncoderLayer(width, spec.attention_heads, spec.feed_forward_width,
                                    batch_first=True, dropout=0.0, dtype=dtype),
            spec.encoder_layers,
        )
        self.decoder = TransformerDecoder(
            TransformerDecoderLayer(width, spec.attention_heads, spec.feed_forward_width,
                                    batch_first=True, dropout=0.0, dtype=dtype),
            spec.decoder_layers,
        )
        like = self.encoder.layers[0].self_attn.in_proj_weight
        self.token_embedding = _parameter((self.num_classes, width), like, 1.0 / sqrt(width))
        self.position_embedding = _parameter((spec.maximum_tokens, width), like, 1.0 / sqrt(width))
        self.output = _Affine(width, self.num_classes, True, like)

    @property
    def ready(self):
        return self.checkpoint_uri is not None

    def _index_tokens(self, tokens):
        if not 0 < len(tokens) <= self.spec.maximum_tokens:
            raise ValueError("Compiler token sequence is empty or exceeds the cell capacity")
        try:
            return tuple(self._token_indices[int(token)] for token in tokens)
        except KeyError as error:
            raise ValueError("Compiler token is outside this cell's frozen vocabulary") from error

    def _index_tensor(self, indices):
        return AT.get_tensor([list(indices)], dtype="int64", cls=type(self.token_embedding))

    def _embed(self, tokens):
        batch, length = tokens.shape
        if not 0 < length <= self.spec.maximum_tokens:
            raise ValueError("Sequence exceeds the cell capacity")
        values = self.token_embedding.index_select(0, tokens.reshape(-1))
        return values.reshape(batch, length, self.spec.model_width) + self.position_embedding[:length]

    def forward(self, source, prefix):
        memory = self.encoder(self._embed(source))
        return self.output(self.decoder(self._embed(prefix), memory, tgt_is_causal=True))

    def teacher_inputs(self, source: TrainingView, target: TrainingView):
        if (source.form, target.form) != ("process_graph", "ssa") or source.program_id != target.program_id:
            raise ValueError("Expected paired compiler views of one program")
        source_indices = self._index_tokens(source.token_ids)
        target_indices = self._index_tokens(target.token_ids)
        if len(target_indices) >= self.spec.maximum_tokens:
            raise ValueError("Target plus end marker exceeds the cell capacity")
        return (self._index_tensor(source_indices), self._index_tensor((0, *target_indices)),
                self._index_tensor((*target_indices, 1)))

    def load_checkpoint(self, path):
        """Restore named state and the exact vocabulary from a portable NPZ."""
        import numpy as np

        checkpoint = Path(path).resolve(strict=True)
        with np.load(checkpoint, allow_pickle=False) as payload:
            vocabulary = tuple(map(int, payload["compiler_token_ids"]))
            if vocabulary != self.vocabulary:
                raise ValueError("Checkpoint compiler vocabulary differs from the cell vocabulary")
            if str(payload["weight_key"].item()) != self.spec.weight_key:
                raise ValueError("Checkpoint names a different cell or revision")
            state = {
                name: AT.get_tensor(value, cls=type(self.token_embedding))
                for name, value in payload.items() if name not in {"compiler_token_ids", "weight_key"}
            }
            self.load_state_dict(state)
        self.checkpoint_uri = str(checkpoint)

    def predict(self, token_ids: Sequence[int]) -> tuple[int, ...]:
        if not self.ready:
            raise TransformerUnavailableError(f"Cell {self.spec.weight_key} needs a trained checkpoint")
        source = self._index_tensor(self._index_tokens(token_ids))
        prefix = [0]
        self.eval()
        with AT.autograd.no_grad():
            memory = self.encoder(self._embed(source))
            while len(prefix) <= self.spec.maximum_tokens:
                hidden = self.decoder(self._embed(self._index_tensor(prefix)), memory, tgt_is_causal=True)
                last = self.output(hidden)[0, -1].tolist()
                index = max(range(1, self.num_classes), key=last.__getitem__)
                if index == 1:
                    return tuple(self.vocabulary[item - 2] for item in prefix[1:])
                prefix.append(index)
        raise TransformerUnavailableError(f"Cell {self.spec.weight_key} reached its token limit before EOS")
