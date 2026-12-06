"""Instrumented NumPy forward pass for LC0's small legacy T1 transformer."""

from dataclasses import dataclass
import gzip
from pathlib import Path
import re
from types import SimpleNamespace

import chess
import numpy as np

import net_pb2

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "nets/t1-256x10-distilled-swa-2432500.pb.gz"
SQUARES = 64


def oriented(square, turn):
    return square if turn == chess.WHITE else chess.square_mirror(square)


def encode(board, *, repeat_fen=False):
    """Classical LC0 planes in a1..h8 token order, relative to root turn."""
    if board.chess960 or type(board) is not chess.Board:
        raise ValueError("Expected standard chess")
    x = np.zeros((SQUARES, 112), dtype=np.float32)
    turn = board.turn
    snapshot = board.copy()
    for age in range(8):
        for square, piece in snapshot.piece_map().items():
            channel = piece.piece_type - 1 + (0 if piece.color == turn else 6)
            x[oriented(square, turn), 13 * age + channel] = 1
        x[:, 13 * age + 12] = snapshot.is_repetition(2)
        if snapshot.move_stack:
            snapshot.pop()
            continue

        # Native FEN_ONLY fills from a custom starting board. An EP flag
        # reconstructs the pawn's origin in each missing snapshot.
        fill = repeat_fen and (
            snapshot.board_fen() != chess.STARTING_BOARD_FEN
            or snapshot.turn != chess.WHITE or snapshot.castling_rights != chess.BB_CORNERS
        )
        history = x[:, 13 * age : 13 * (age + 1)].copy()
        if snapshot.ep_square is not None:
            pawn_color = not snapshot.turn
            step = 8 if pawn_color else -8
            channel = 0 if pawn_color == turn else 6
            history[oriented(snapshot.ep_square + step, turn), channel] = 0
            history[oriented(snapshot.ep_square - step, turn), channel] = 1
        missing_end = 8 if fill else min(8, age + 1 + int(snapshot.ep_square is not None))
        for missing in range(age + 1, missing_end):
            x[:, 13 * missing : 13 * (missing + 1)] = history
        break

    for offset, color in ((104, turn), (106, not turn)):
        x[:, offset] = board.has_queenside_castling_rights(color)
        x[:, offset + 1] = board.has_kingside_castling_rights(color)
    x[:, 108] = turn == chess.BLACK
    x[:, 109] = board.halfmove_clock
    x[:, 111] = 1
    return x


def decode(message):
    """Recursively unpack tensors using LC0's LayerAdapter conventions."""
    if isinstance(message, net_pb2.Weights.Layer):
        if not message.HasField("encoding") or message.encoding == message.LINEAR16:
            theta = np.frombuffer(message.params, "<u2").astype(np.float32) / 65535
            return message.min_val * (1 - theta) + message.max_val * theta
        if message.encoding == message.FLOAT16:
            return np.frombuffer(message.params, "<f2").astype(np.float32)
        if message.encoding == message.BFLOAT16:
            bits = np.frombuffer(message.params, "<u2").astype(np.uint32) << 16
            return bits.view(np.float32)
        if message.encoding == message.FLOAT32:
            return np.frombuffer(message.params, "<f4")
        raise ValueError(f"Unknown tensor encoding {message.encoding}")
    fields = {}
    for field, value in message.ListFields():
        if field.is_repeated:
            fields[field.name] = [decode(item) for item in value]
        else:
            fields[field.name] = decode(value) if field.message_type else value
    return SimpleNamespace(**fields)


def linear(x, weights, bias=None):
    output = x @ weights.reshape(-1, x.shape[-1]).T
    return output if bias is None else output + bias


def mish(x):
    return x * np.tanh(np.logaddexp(np.float32(0), x))


def swish(x):
    return x * np.exp(-np.logaddexp(np.float32(0), -x))


def norm(x, gamma, beta, eps):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + eps) * gamma + beta


def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


@dataclass
class Outputs:
    policy: np.ndarray
    promotion_offsets: np.ndarray
    value_logits: np.ndarray
    moves_left: float | None = None

    @property
    def wdl(self):
        return softmax(self.value_logits)

    def move_logit(self, board, move):
        # LC0's castling index is king-to-rook. Knight promotion uses the
        # base source/destination entry. Q/R/B have learned offsets.
        src = oriented(move.from_square, board.turn)
        dst = oriented(chess.parse_square(board.uci(move, chess960=True)[2:4]), board.turn)
        logit = self.policy[src, dst]
        if move.promotion in (chess.QUEEN, chess.ROOK, chess.BISHOP):
            index = (chess.QUEEN, chess.ROOK, chess.BISHOP).index(move.promotion)
            logit += self.promotion_offsets[chess.square_file(dst), index]
        return float(logit)

    def legal_logits(self, board):
        return {move: self.move_logit(board, move) for move in board.legal_moves}


@dataclass
class Attention:
    probabilities: np.ndarray  # [head, receiving square, sending square]
    values: np.ndarray  # [head, sending square, channel]


class Network:
    def __init__(self, path=WEIGHTS):
        with gzip.open(path, "rb") as file:
            checkpoint = net_pb2.Net.FromString(file.read())
        fmt = checkpoint.format.network_format
        if (
            fmt.input != fmt.INPUT_CLASSICAL_112_PLANE
            or fmt.network != fmt.NETWORK_SE_WITH_HEADFORMAT
            or fmt.policy != fmt.POLICY_ATTENTION
            or fmt.value != fmt.VALUE_WDL
            or fmt.default_activation != fmt.DEFAULT_ACTIVATION_MISH
            or not checkpoint.weights.HasField("smolgen_w")
            or checkpoint.weights.residual
            or checkpoint.weights.pol_encoder
        ):
            raise ValueError("Expected a legacy T1 transformer with a Smolgen body")
        self.w = decode(checkpoint.weights)
        self.alpha = (2 * len(self.w.encoder)) ** -0.25
        header = (ROOT / "lc0/src/neural/tables/attention_policy_map.h").read_text()
        entries = header.split("const float kPosEncoding", 1)[1].split(";", 1)[0].split("=", 1)[1]
        self.position_map = np.array(re.findall(r"-?\d+\.\d+", entries), dtype=np.float32).reshape(64, 64)

    def embed(self, planes):
        w = self.w
        x = mish(linear(np.concatenate((planes, self.position_map), axis=1), w.ip_emb_w, w.ip_emb_b))
        return x * w.ip_mult_gate.reshape(-1, SQUARES).T + w.ip_add_gate.reshape(-1, SQUARES).T

    def attention(self, x, layer):
        heads = self.w.headcount
        mha = layer.mha
        smol = mha.smolgen
        z = linear(x, smol.compress).ravel()
        z = norm(swish(linear(z, smol.dense1_w, smol.dense1_b)), smol.ln1_gammas, smol.ln1_betas, 1e-3)
        z = norm(swish(linear(z, smol.dense2_w, smol.dense2_b)), smol.ln2_gammas, smol.ln2_betas, 1e-3)
        bias = linear(z.reshape(heads, -1), self.w.smolgen_w).reshape(heads, SQUARES, SQUARES)

        def project(weight, offset):
            return linear(x, weight, offset).reshape(SQUARES, heads, -1).transpose(1, 0, 2)

        q, k, v = (project(getattr(mha, f"{name}_w"), getattr(mha, f"{name}_b")) for name in "qkv")
        logits = (q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(q.shape[-1])) + bias
        return Attention(softmax(logits), v)

    def block(self, x, layer, *, patch_message=None):
        trace = self.attention(x, layer)
        mixed = trace.probabilities @ trace.values
        if patch_message is not None:
            patch_message(trace, mixed)
        mixed = mixed.transpose(1, 0, 2).reshape(SQUARES, -1)
        update = linear(mixed, layer.mha.dense_w, layer.mha.dense_b)
        x = norm(x + self.alpha * update, layer.ln1_gammas, layer.ln1_betas, 1e-6)
        ffn = layer.ffn
        hidden = np.maximum(linear(x, ffn.dense1_w, ffn.dense1_b), 0) ** 2
        update = linear(hidden, ffn.dense2_w, ffn.dense2_b)
        x = norm(x + self.alpha * update, layer.ln2_gammas, layer.ln2_betas, 1e-6)
        return x, trace

    def forward_from(self, x, start=0, *, capture=False, message_patch=None):
        """Boundary 0 is the embedding. Boundary i follows encoder block i."""
        states, traces = [x], []
        for i in range(start, len(self.w.encoder)):
            patch = message_patch[1] if message_patch is not None and i == message_patch[0] else None
            x, trace = self.block(x, self.w.encoder[i], patch_message=patch)
            if capture:
                states.append(x)
                traces.append(trace)
        outputs = self.readout(x)
        return (outputs, states, traces) if capture else outputs

    def forward(self, planes, **kwargs):
        return self.forward_from(self.embed(planes), **kwargs)

    def readout(self, x):
        w = self.w
        policy = mish(linear(x, w.ip_pol_w, w.ip_pol_b))
        query = linear(policy, w.ip2_pol_w, w.ip2_pol_b)
        key = linear(policy, w.ip3_pol_w, w.ip3_pol_b)
        offsets = linear(key[56:], w.ip4_pol_w)
        value = mish(linear(x, w.ip_val_w, w.ip_val_b))
        value = mish(linear(value.ravel(), w.ip1_val_w, w.ip1_val_b))
        moves_left = None
        if hasattr(w, "ip_mov_w"):
            moves = mish(linear(x, w.ip_mov_w, w.ip_mov_b))
            moves = mish(linear(moves.ravel(), w.ip1_mov_w, w.ip1_mov_b))
            moves_left = max(0.0, float(linear(moves, w.ip2_mov_w, w.ip2_mov_b)[0]))
        return Outputs(
            (query @ key.T) / np.float32(np.sqrt(key.shape[-1])),
            offsets[:, :3] + offsets[:, 3:],
            linear(value, w.ip2_val_w, w.ip2_val_b), moves_left,
        )
