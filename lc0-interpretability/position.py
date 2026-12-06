"""Dataset case and the played prefix used to reproduce the network input."""

import chess

GAME_ID = "master-13302"
PLY = 38
FEN = "r4k1r/ppp1Rppp/1b6/n2Q4/2q5/B4N2/P4PPP/1R4K1 w - - 3 20"
PREFIX = (
    "e4 e5 Nf3 Nc6 Bc4 Bc5 b4 Bxb4 c3 Bc5 d4 exd4 cxd4 Bb6 O-O Na5 "
    "Bd3 d5 exd5 Qxd5 Ba3 Be6 Nc3 Qd7 d5 Bxd5 Nxd5 Qxd5 Bb5+ Qxb5 "
    "Re1+ Ne7 Rb1 Qa6 Rxe7+ Kf8 Qd5 Qc4"
)


def case_board():
    board = chess.Board()
    for san in PREFIX.split():
        board.push_san(san)
    if board.fen() != FEN or board.ply() != PLY:
        raise ValueError("Game prefix does not reproduce the dataset row")
    return board
