from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import chess
import chess.polyglot

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()

BOOK_PATH = HERE / "book.bin"

MATE_SCORE = 100_000.0
MATE_THRESHOLD = 90_000.0
NEG_INF = float("-inf")
POS_INF = float("inf")
MAX_PLY = 64
MAX_DEPTH = 4
MAX_QS_PLY = 2
TIME_BUDGET_S = 0.62
SOFT_BUDGET_S = 0.25
CHECK_MASK = 7
TT_MAX_SIZE = 100_000
EVAL_CACHE_MAX = 40_000

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20_000,
}

PHASE_WEIGHTS: dict[chess.PieceType, int] = {
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
}
MAX_PHASE = 24

MG_PAWN_PST = (
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10, -20, -20,  10,  10,   5,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,   5,  10,  25,  25,  10,   5,   5,
     10,  10,  20,  30,  30,  20,  10,  10,
     50,  50,  50,  50,  50,  50,  50,  50,
      0,   0,   0,   0,   0,   0,   0,   0,
)

EG_PAWN_PST = (
      0,   0,   0,   0,   0,   0,   0,   0,
     10,  10,  10,  10,  10,  10,  10,  10,
     20,  20,  20,  20,  20,  20,  20,  20,
     30,  30,  30,  30,  30,  30,  30,  30,
     40,  40,  40,  40,  40,  40,  40,  40,
     60,  60,  60,  60,  60,  60,  60,  60,
     90,  90,  90,  90,  90,  90,  90,  90,
      0,   0,   0,   0,   0,   0,   0,   0,
)

MINOR_PST = (
    -45, -30, -20, -20, -20, -20, -30, -45,
    -30, -10,   0,   5,   5,   0, -10, -30,
    -20,   5,  10,  15,  15,  10,   5, -20,
    -20,   5,  15,  20,  20,  15,   5, -20,
    -20,   0,  15,  20,  20,  15,   0, -20,
    -20,  10,  10,  15,  15,  10,  10, -20,
    -30,  -5,   0,   5,   5,   0,  -5, -30,
    -45, -30, -20, -20, -20, -20, -30, -45,
)

MG_KING_PST = (
     20,  30,  10,   0,   0,  10,  30,  20,
     20,  20,   0,   0,   0,   0,  20,  20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
)

EG_KING_PST = (
    -50, -30, -30, -30, -30, -30, -30, -50,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -50, -40, -30, -20, -20, -30, -40, -50,
)

CENTER_CORE = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
EDGE_MASK = chess.BB_FILES[0] | chess.BB_FILES[7] | chess.BB_RANKS[0] | chess.BB_RANKS[7]

PAWN_PROMO_BONUS = (0, 5, 12, 22, 40, 75, 150, 0)
PASSED_BONUS = (0, 10, 20, 35, 65, 110, 175, 0)
ATTACKER_WEIGHT = {
    chess.KNIGHT: 15,
    chess.BISHOP: 15,
    chess.ROOK: 25,
    chess.QUEEN: 45,
}

LOSING_START = -300
LOSING_FLOOR = -900
MIN_PROMO_SCALE = 0.25

TT_MOVE_SCORE = 10_000_000
GOOD_CAPTURE_BASE = 2_000_000
RECAPTURE_BONUS = 120_000
PROMOTION_BASE = 1_500_000
KILLER_1_SCORE = 900_000
KILLER_2_SCORE = 850_000
COUNTERMOVE_SCORE = 800_000
CASTLING_BONUS = 300_000
ADVANCED_PAWN_BONUS = 150_000
SHALLOW_CHECK_BONUS = 50_000
BAD_CAPTURE_BASE = -500_000
HISTORY_MAX = 500_000
DELTA_MARGIN = 950.0

ADJ_FILES = tuple(
    chess.SquareSet(
        (chess.BB_FILES[f - 1] if f > 0 else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
    )
    for f in range(8)
)


class _SearchTimeout(Exception):
    pass


@dataclass
class TTEntry:
    depth: int
    flag: int
    score: float
    gen: int
    best_move: chess.Move | None


TT: dict[int, TTEntry] = {}
TT_GEN = 0
EVAL_CACHE: dict[int, float] = {}
_BOOK_READER: chess.polyglot.MemoryMappedReader | None = None
_BOOK_CHECKED = False


def _probe_book(board: chess.Board) -> chess.Move | None:
    global _BOOK_READER, _BOOK_CHECKED
    if not _BOOK_CHECKED:
        _BOOK_CHECKED = True
        if BOOK_PATH.is_file():
            try:
                _BOOK_READER = chess.polyglot.open_reader(BOOK_PATH)
            except Exception:
                _BOOK_READER = None
    if _BOOK_READER is None:
        return None
    try:
        entry = _BOOK_READER.find(board)
        if entry is not None and entry.move in board.legal_moves:
            return entry.move
    except Exception:
        return None
    return None


def _to_tt_score(score: float, ply: int) -> float:
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def _from_tt_score(score: float, ply: int) -> float:
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


def _tt_store(key: int, depth: int, flag: int, score: float, ply: int, best_move: chess.Move | None) -> None:
    if len(TT) >= TT_MAX_SIZE:
        TT.clear()
    prev = TT.get(key)
    stored_score = _to_tt_score(score, ply)
    if prev is None or prev.gen < TT_GEN or depth >= prev.depth or flag == TT_EXACT:
        TT[key] = TTEntry(
            depth=depth,
            flag=flag,
            score=stored_score,
            gen=TT_GEN,
            best_move=best_move if best_move is not None else (prev.best_move if prev else None),
        )


def _is_light_square(sq: chess.Square) -> bool:
    return bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[sq])


def format_move_uci(move: chess.Move) -> str:
    return move.uci().lower()


def _promotion_scale(own_mat: int, opp_mat: int) -> float:
    diff = own_mat - opp_mat
    if diff >= LOSING_START:
        return 1.0
    if diff <= LOSING_FLOOR:
        return MIN_PROMO_SCALE
    ratio = (diff - LOSING_FLOOR) / (LOSING_START - LOSING_FLOOR)
    return MIN_PROMO_SCALE + ratio * (1.0 - MIN_PROMO_SCALE)


def _side_material(board: chess.Board, color: chess.Color) -> int:
    return (
        len(board.pieces(chess.PAWN, color)) * 100
        + len(board.pieces(chess.KNIGHT, color)) * 320
        + len(board.pieces(chess.BISHOP, color)) * 330
        + len(board.pieces(chess.ROOK, color)) * 500
        + len(board.pieces(chess.QUEEN, color)) * 900
    )


def _has_non_pawn_material(board: chess.Board, color: chess.Color) -> bool:
    return bool(
        board.pieces(chess.KNIGHT, color)
        or board.pieces(chess.BISHOP, color)
        or board.pieces(chess.ROOK, color)
        or board.pieces(chess.QUEEN, color)
    )


def _build_attack_cache(
    board: chess.Board, color: chess.Color
) -> tuple[dict[int, chess.SquareSet], chess.SquareSet]:
    by_sq: dict[int, chess.SquareSet] = {}
    all_attacks = chess.SquareSet()
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
        for sq in board.pieces(pt, color):
            atk = board.attacks(sq)
            by_sq[sq] = atk
            all_attacks |= atk
    return by_sq, all_attacks


def _pawn_shield(board: chess.Board, color: chess.Color, king_sq: int) -> int:
    k_file = chess.square_file(king_sq)
    k_rank = chess.square_rank(king_sq)
    if (color == chess.WHITE and k_rank > 2) or (color == chess.BLACK and k_rank < 5):
        return 0
    step = 1 if color == chess.WHITE else -1
    r1, r2 = k_rank + step, k_rank + 2 * step
    pawns = board.pieces(chess.PAWN, color)
    score = 0
    for f in range(max(0, k_file - 1), min(7, k_file + 1) + 1):
        if 0 <= r1 <= 7 and (pawns & chess.BB_SQUARES[chess.square(f, r1)]):
            score += 14
        elif 0 <= r2 <= 7 and (pawns & chess.BB_SQUARES[chess.square(f, r2)]):
            score += 7
        else:
            score -= 10
    return score


def _side_eval(
    board: chess.Board,
    color: chess.Color,
    own_mat: int,
    opp_mat: int,
    own_atk_by_sq: dict[int, chess.SquareSet],
    own_all_atk: chess.SquareSet,
    enemy_atk_by_sq: dict[int, chess.SquareSet],
    enemy_all_atk: chess.SquareSet,
) -> tuple[int, int, int]:
    enemy = not color
    own_pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, enemy)
    promo_scale = _promotion_scale(own_mat, opp_mat)

    mg = 0
    eg = 0
    phase = 0

    for pt, val in PIECE_VALUES.items():
        if pt == chess.KING:
            continue
        sqs = board.pieces(pt, color)
        cnt = len(sqs)
        if not cnt:
            continue
        mg += cnt * val
        eg += cnt * val
        phase += cnt * PHASE_WEIGHTS.get(pt, 0)

        for sq in sqs:
            rel_sq = sq if color == chess.WHITE else chess.square_mirror(sq)
            atk = own_atk_by_sq[sq]
            if pt == chess.PAWN:
                mg += MG_PAWN_PST[rel_sq]
                eg += EG_PAWN_PST[rel_sq]
            elif pt in (chess.KNIGHT, chess.BISHOP):
                mg += MINOR_PST[rel_sq]
                eg += MINOR_PST[rel_sq] // 2
            elif pt == chess.QUEEN:
                home_sq = chess.D1 if color == chess.WHITE else chess.D8
                if sq != home_sq:
                    b_home = chess.B1 if color == chess.WHITE else chess.B8
                    g_home = chess.G1 if color == chess.WHITE else chess.G8
                    developed = (board.piece_at(b_home) is None) + (board.piece_at(g_home) is None)
                    if developed < 2:
                        mg -= 14
            if chess.BB_SQUARES[sq] & CENTER_CORE:
                mg += 10
            mg += 2 * len(atk & CENTER_CORE)

    king_sq = board.king(color)
    enemy_king_sq = board.king(enemy)
    if king_sq is not None:
        rel_k = king_sq if color == chess.WHITE else chess.square_mirror(king_sq)
        mg += MG_KING_PST[rel_k] + _pawn_shield(board, color, king_sq)
        eg += EG_KING_PST[rel_k]

        zone = own_atk_by_sq[king_sq] | chess.SquareSet([king_sq])
        attackers_count = 0
        raw_danger = 0
        for pt, weight in ATTACKER_WEIGHT.items():
            for sq in board.pieces(pt, enemy):
                if enemy_atk_by_sq[sq] & zone:
                    attackers_count += 1
                    raw_danger += weight
        if attackers_count >= 2:
            raw_danger = int(raw_danger * 1.25)
        mg -= raw_danger

    bishops = board.pieces(chess.BISHOP, color)
    if len(bishops) >= 2:
        mg += 25
        eg += 45
    for sq in bishops:
        b_light = _is_light_square(sq)
        same_pawns = sum(1 for p in own_pawns if _is_light_square(p) == b_light)
        eg -= same_pawns * 4

    passed_sqs: list[int] = []
    step = 1 if color == chess.WHITE else -1
    for sq in own_pawns:
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        rel_r = r if color == chess.WHITE else 7 - r
        adj = ADJ_FILES[f]

        if len(own_pawns & chess.BB_FILES[f]) > 1:
            mg -= 10
            eg -= 16
        if not (own_pawns & adj):
            mg -= 12
            eg -= 18
        if own_atk_by_sq[sq] & own_pawns:
            mg += 8
            eg += 10

        ahead_mask = chess.SquareSet()
        check_files = chess.SquareSet(chess.BB_FILES[f]) | adj
        ranks = range(r + 1, 8) if color == chess.WHITE else range(0, r)
        for rr in ranks:
            ahead_mask |= chess.SquareSet(chess.BB_RANKS[rr]) & check_files
        is_passed = not (enemy_pawns & ahead_mask)

        promo = PAWN_PROMO_BONUS[rel_r]
        next_r = r + step
        if rel_r >= 4 and 0 <= next_r <= 7 and board.piece_at(chess.square(f, next_r)) is None:
            promo += 12

        if is_passed:
            passed_sqs.append(sq)
            p_bonus = PASSED_BONUS[rel_r]
            mg += p_bonus // 2
            eg += p_bonus
            if enemy_king_sq is not None and rel_r >= 4:
                promo_sq = chess.square(f, 7 if color == chess.WHITE else 0)
                dist = chess.square_distance(enemy_king_sq, promo_sq)
                if dist > (7 - rel_r) + (1 if board.turn == color else 0):
                    promo += 60

        damped = int(promo * promo_scale)
        mg += damped // 2
        eg += damped

    if king_sq is not None and passed_sqs:
        for psq in passed_sqs:
            eg += max(0, 14 - 2 * chess.square_distance(king_sq, psq))

    for sq in board.pieces(chess.KNIGHT, color):
        r = chess.square_rank(sq)
        rel_r = r if color == chess.WHITE else 7 - r
        if 3 <= rel_r <= 5:
            adj = ADJ_FILES[chess.square_file(sq)]
            ahead_enemy = chess.SquareSet()
            ranks = range(r + 1, 8) if color == chess.WHITE else range(0, r)
            for rr in ranks:
                ahead_enemy |= enemy_pawns & chess.SquareSet(chess.BB_RANKS[rr]) & adj
            if not ahead_enemy:
                bonus = 18 + (8 if own_atk_by_sq[sq] & own_pawns else 0)
                mg += bonus
                eg += bonus // 2

    rooks = list(board.pieces(chess.ROOK, color))
    queens = list(board.pieces(chess.QUEEN, color))
    seventh = chess.BB_RANKS[6] if color == chess.WHITE else chess.BB_RANKS[1]
    for sq in rooks:
        f_mask = chess.BB_FILES[chess.square_file(sq)]
        if not (own_pawns & f_mask):
            if not (enemy_pawns & f_mask):
                mg += 18
                eg += 22
            else:
                mg += 9
                eg += 10
        if chess.BB_SQUARES[sq] & seventh:
            mg += 15
            eg += 25

    for i in range(len(rooks)):
        for j in range(i + 1, len(rooks)):
            if rooks[j] in own_atk_by_sq[rooks[i]]:
                mg += 12
                eg += 12
    for rsq in rooks:
        r_atk = own_atk_by_sq[rsq]
        for qsq in queens:
            if qsq in r_atk:
                mg += 10
                eg += 10

    mobility = 0
    penalty = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        for sq in board.pieces(pt, color):
            sq_bb = chess.BB_SQUARES[sq]
            atk = own_atk_by_sq[sq]
            safe_cnt = len(atk - enemy_all_atk)
            mobility += safe_cnt * (3 if pt != chess.ROOK else 2)

            is_attacked = sq in enemy_all_atk
            is_defended = sq in own_all_atk

            if safe_cnt <= 1 and pt in (chess.KNIGHT, chess.BISHOP) and (is_attacked or (sq_bb & EDGE_MASK)):
                penalty += 45
            if is_attacked and not is_defended:
                penalty += PIECE_VALUES[pt] // 4

    mg += mobility - penalty
    eg += (mobility // 2) - (penalty // 2)
    return mg, eg, phase


def evaluate_board(board: chess.Board, zkey: int | None = None) -> float:
    if board.is_insufficient_material():
        return 0.0

    key = zkey if zkey is not None else chess.polyglot.zobrist_hash(board)
    cached = EVAL_CACHE.get(key)
    if cached is not None:
        return cached

    w_mat = _side_material(board, chess.WHITE)
    b_mat = _side_material(board, chess.BLACK)

    w_atk_by_sq, w_all_atk = _build_attack_cache(board, chess.WHITE)
    b_atk_by_sq, b_all_atk = _build_attack_cache(board, chess.BLACK)

    w_mg, w_eg, w_phase = _side_eval(board, chess.WHITE, w_mat, b_mat, w_atk_by_sq, w_all_atk, b_atk_by_sq, b_all_atk)
    b_mg, b_eg, b_phase = _side_eval(board, chess.BLACK, b_mat, w_mat, b_atk_by_sq, b_all_atk, w_atk_by_sq, w_all_atk)

    mg_score = w_mg - b_mg
    eg_score = w_eg - b_eg

    w_bishops = board.pieces(chess.BISHOP, chess.WHITE)
    b_bishops = board.pieces(chess.BISHOP, chess.BLACK)
    if len(w_bishops) == 1 and len(b_bishops) == 1 and w_phase <= 6 and b_phase <= 6:
        if _is_light_square(next(iter(w_bishops))) != _is_light_square(next(iter(b_bishops))):
            eg_score = int(eg_score * 0.65)

    phase = min(MAX_PHASE, w_phase + b_phase)
    blended = (mg_score * phase + eg_score * (MAX_PHASE - phase)) / MAX_PHASE
    tempo = 10.0 if board.turn == chess.WHITE else -10.0
    score = blended + tempo

    if len(EVAL_CACHE) >= EVAL_CACHE_MAX:
        EVAL_CACHE.clear()
    EVAL_CACHE[key] = score
    return score


def _eval_stm(board: chess.Board, zkey: int | None = None) -> float:
    white_score = evaluate_board(board, zkey=zkey)
    return white_score if board.turn == chess.WHITE else -white_score


def _smallest_attacker_value(board: chess.Board, square: chess.Square, side: chess.Color) -> int | None:
    attackers = board.attackers(side, square)
    if not attackers:
        return None
    best = 10**9
    piece_at = board.piece_at
    for sq in attackers:
        piece = piece_at(sq)
        if piece is not None:
            val = PIECE_VALUES[piece.piece_type]
            if val < best:
                best = val
    return best


def _see_sign(board: chess.Board, move: chess.Move, is_cap: bool) -> int:
    if not is_cap:
        return 0
    to_sq = move.to_square
    enemy = not board.turn
    if board.is_en_passant(move):
        victim_val = PIECE_VALUES[chess.PAWN]
    else:
        victim = board.piece_at(to_sq)
        if victim is None:
            return 0
        victim_val = PIECE_VALUES[victim.piece_type]
    attacker = board.piece_at(move.from_square)
    attacker_val = PIECE_VALUES[attacker.piece_type] if attacker else 0
    if victim_val >= attacker_val:
        return 1
    if _smallest_attacker_value(board, to_sq, enemy) is None:
        return 1
    return -1 if (victim_val - attacker_val) < -100 else 0


@dataclass
class MoveOrderer:
    killers: list[list[chess.Move | None]] = field(
        default_factory=lambda: [[None, None] for _ in range(MAX_PLY)]
    )
    history: list[list[list[int]]] = field(
        default_factory=lambda: [
            [[0 for _ in range(64)] for _ in range(64)] for _ in range(2)
        ]
    )
    countermoves: list[list[chess.Move | None]] = field(
        default_factory=lambda: [[None for _ in range(64)] for _ in range(64)]
    )

    def decay_history(self) -> None:
        for side in range(2):
            for f in range(64):
                row = self.history[side][f]
                for t in range(64):
                    if row[t]:
                        row[t] //= 2

    def _update_history(self, side_idx: int, move: chess.Move, delta: int) -> None:
        f_sq, t_sq = move.from_square, move.to_square
        cur = self.history[side_idx][f_sq][t_sq]
        updated = cur + delta - (cur * abs(delta)) // HISTORY_MAX
        self.history[side_idx][f_sq][t_sq] = max(-HISTORY_MAX, min(HISTORY_MAX, updated))

    def record_cutoff(
        self,
        board: chess.Board,
        move: chess.Move,
        ply: int,
        depth: int,
        prev_move: chess.Move | None,
        is_cap: bool,
    ) -> None:
        if is_cap or move.promotion is not None:
            return
        side_idx = 0 if board.turn == chess.WHITE else 1
        if ply < MAX_PLY:
            k0, _ = self.killers[ply]
            if k0 != move:
                self.killers[ply] = [move, k0]
        if prev_move is not None:
            self.countermoves[prev_move.from_square][prev_move.to_square] = move
        self._update_history(side_idx, move, depth * depth * 400)

    def order_with_meta(
        self,
        board: chess.Board,
        moves: list[chess.Move],
        ply: int,
        tt_move: chess.Move | None = None,
        prev_move: chess.Move | None = None,
        include_checks: bool = True,
    ) -> list[tuple[chess.Move, bool, bool, int]]:
        turn = board.turn
        side_idx = 0 if turn == chess.WHITE else 1
        piece_at = board.piece_at
        is_cap_fn = board.is_capture
        is_ep_fn = board.is_en_passant
        is_castle_fn = board.is_castling
        gives_chk_fn = board.gives_check
        prev_to = prev_move.to_square if prev_move is not None else -1
        cm_move = (
            self.countermoves[prev_move.from_square][prev_to]
            if prev_move is not None
            else None
        )
        k0, k1 = self.killers[ply] if ply < MAX_PLY else (None, None)
        hist_side = self.history[side_idx]

        entries: list[tuple[int, chess.Move, bool, bool, int]] = []
        for m in moves:
            is_cap = is_cap_fn(m)
            gives_chk = gives_chk_fn(m) if include_checks else False
            see = _see_sign(board, m, is_cap) if is_cap else 0

            if tt_move is not None and m == tt_move:
                entries.append((TT_MOVE_SCORE, m, is_cap, gives_chk, see))
                continue

            promo = m.promotion
            if promo is not None:
                score = PROMOTION_BASE + PIECE_VALUES.get(promo, 0) * 100
                entries.append((score, m, is_cap, gives_chk, see))
                continue

            f_sq, t_sq = m.from_square, m.to_square
            src = piece_at(f_sq)
            src_val = PIECE_VALUES[src.piece_type] if src else 0

            if is_cap:
                if is_ep_fn(m):
                    vic_val = PIECE_VALUES[chess.PAWN]
                else:
                    dst = piece_at(t_sq)
                    vic_val = PIECE_VALUES[dst.piece_type] if dst else 0
                base = GOOD_CAPTURE_BASE if see >= 0 else BAD_CAPTURE_BASE
                recap = RECAPTURE_BONUS if t_sq == prev_to else 0
                score = base + recap + vic_val * 10 - src_val
                entries.append((score, m, is_cap, gives_chk, see))
                continue

            score = hist_side[f_sq][t_sq]
            if is_castle_fn(m):
                score += CASTLING_BONUS
            if m == k0:
                score += KILLER_1_SCORE
            elif m == k1:
                score += KILLER_2_SCORE
            if cm_move is not None and m == cm_move:
                score += COUNTERMOVE_SCORE
            if src is not None and src.piece_type == chess.PAWN:
                rel_r = chess.square_rank(t_sq) if turn == chess.WHITE else 7 - chess.square_rank(t_sq)
                if rel_r >= 5:
                    score += ADVANCED_PAWN_BONUS
            if gives_chk:
                score += SHALLOW_CHECK_BONUS
            entries.append((score, m, is_cap, gives_chk, see))

        entries.sort(key=lambda item: item[0], reverse=True)
        return [(m, is_cap, gives_chk, see) for _, m, is_cap, gives_chk, see in entries]


ORDERER = MoveOrderer()


def _quiescence(
    board: chess.Board,
    alpha: float,
    beta: float,
    qs_ply: int,
    deadline: float,
    nodes: list[int],
    prev_move: chess.Move | None,
) -> float:
    nodes[0] += 1
    if (nodes[0] & CHECK_MASK) == 0 and time.perf_counter() >= deadline:
        raise _SearchTimeout()

    in_check = board.is_check()
    zkey = chess.polyglot.zobrist_hash(board)
    if not in_check:
        stand_pat = _eval_stm(board, zkey=zkey)
        if stand_pat >= beta:
            return beta
        if qs_ply >= MAX_QS_PLY:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
    else:
        stand_pat = NEG_INF
        if qs_ply >= MAX_QS_PLY:
            return _eval_stm(board, zkey=zkey)

    if in_check:
        candidates = list(board.legal_moves)
    else:
        candidates = [
            m for m in board.legal_moves
            if board.is_capture(m) or m.promotion is not None
        ]

    ordered = ORDERER.order_with_meta(
        board, candidates, MAX_PLY - 1, prev_move=prev_move, include_checks=False
    )
    for move, is_cap, _, see in ordered:
        if not in_check and move.promotion is None:
            if see < 0:
                continue
            if is_cap and not board.is_en_passant(move):
                dst = board.piece_at(move.to_square)
                vic_val = PIECE_VALUES[dst.piece_type] if dst else 100
                if stand_pat + vic_val + DELTA_MARGIN < alpha:
                    continue

        board.push(move)
        try:
            score = -_quiescence(board, -beta, -alpha, qs_ply + 1, deadline, nodes, move)
        finally:
            board.pop()

        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def _alpha_beta(
    board: chess.Board,
    depth: int,
    ply: int,
    alpha: float,
    beta: float,
    deadline: float,
    nodes: list[int],
    prev_move: chess.Move | None = None,
    allow_null: bool = True,
) -> tuple[float, chess.Move | None]:
    nodes[0] += 1
    if (nodes[0] & CHECK_MASK) == 0 and time.perf_counter() >= deadline:
        raise _SearchTimeout()

    if board.is_checkmate():
        return -MATE_SCORE + ply, None
    if board.is_stalemate() or board.is_insufficient_material() or board.is_repetition(2):
        return 0.0, None

    in_check = board.is_check()
    if in_check and depth < 1:
        depth = 1

    if depth <= 0:
        return _quiescence(board, alpha, beta, 0, deadline, nodes, prev_move), None

    alpha_orig = alpha
    zkey = chess.polyglot.zobrist_hash(board)
    tt_move: chess.Move | None = None

    entry = TT.get(zkey)
    if entry is not None:
        tt_move = entry.best_move
        if entry.depth >= depth and ply > 0:
            tt_score = _from_tt_score(entry.score, ply)
            if entry.flag == TT_EXACT:
                return tt_score, tt_move
            if entry.flag == TT_LOWER and tt_score > alpha:
                alpha = tt_score
            elif entry.flag == TT_UPPER and tt_score < beta:
                beta = tt_score
            if alpha >= beta:
                return tt_score, tt_move

    if (
        allow_null
        and not in_check
        and ply > 0
        and depth >= 3
        and _has_non_pawn_material(board, board.turn)
        and _eval_stm(board, zkey=zkey) >= beta
    ):
        board.push(chess.Move.null())
        try:
            null_score, _ = _alpha_beta(
                board,
                depth - 3,
                ply + 1,
                -beta,
                -beta + 1,
                deadline,
                nodes,
                prev_move=None,
                allow_null=False,
            )
            null_score = -null_score
        finally:
            board.pop()
        if null_score >= beta:
            return beta, None

    legal_moves = list(board.legal_moves)
    ordered = ORDERER.order_with_meta(
        board, legal_moves, ply, tt_move=tt_move, prev_move=prev_move, include_checks=True
    )

    best = NEG_INF
    best_move: chess.Move | None = ordered[0][0] if ordered else None

    for idx, (move, is_cap, gives_chk, _) in enumerate(ordered):
        ext = 1 if (gives_chk and ply < 4) else 0

        board.push(move)
        try:
            reduction = 0
            if (
                depth >= 3
                and idx >= 4
                and not in_check
                and not gives_chk
                and not is_cap
                and move.promotion is None
            ):
                reduction = 2 if idx >= 8 else 1

            if idx == 0:
                score, _ = _alpha_beta(
                    board,
                    depth - 1 + ext,
                    ply + 1,
                    -beta,
                    -alpha,
                    deadline,
                    nodes,
                    prev_move=move,
                    allow_null=True,
                )
                score = -score
            else:
                score, _ = _alpha_beta(
                    board,
                    depth - 1 - reduction + ext,
                    ply + 1,
                    -alpha - 1.0,
                    -alpha,
                    deadline,
                    nodes,
                    prev_move=move,
                    allow_null=True,
                )
                score = -score
                if score > alpha and (reduction > 0 or beta > alpha + 1.0):
                    if time.perf_counter() >= deadline:
                        raise _SearchTimeout()
                    score, _ = _alpha_beta(
                        board,
                        depth - 1 + ext,
                        ply + 1,
                        -beta,
                        -alpha,
                        deadline,
                        nodes,
                        prev_move=move,
                        allow_null=True,
                    )
                    score = -score
        finally:
            board.pop()

        if score > best:
            best = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            ORDERER.record_cutoff(board, move, ply, depth, prev_move, is_cap)
            break

    flag = TT_EXACT
    if best <= alpha_orig:
        flag = TT_UPPER
    elif best >= beta:
        flag = TT_LOWER
    _tt_store(zkey, depth, flag, best, ply, best_move)

    return best, best_move


def get_move(fen: str) -> str:
    global TT_GEN
    start_t = time.perf_counter()
    board = chess.Board(fen)
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return "0000"
    if len(legal_moves) == 1:
        return format_move_uci(legal_moves[0])

    book_move = _probe_book(board)
    if book_move is not None:
        return format_move_uci(book_move)

    TT_GEN += 1
    ORDERER.decay_history()

    deadline = start_t + TIME_BUDGET_S
    soft_deadline = start_t + SOFT_BUDGET_S

    best_move = legal_moves[0]
    prev_score: float | None = None
    nodes = [0]

    for depth in range(1, MAX_DEPTH + 1):
        if depth > 1 and time.perf_counter() >= soft_deadline:
            break

        if prev_score is None or abs(prev_score) >= MATE_THRESHOLD or depth < 3:
            alpha, beta = NEG_INF, POS_INF
        else:
            window = 50.0
            alpha, beta = prev_score - window, prev_score + window

        try:
            score, cand = _alpha_beta(board, depth, 0, alpha, beta, deadline, nodes)
            if (score <= alpha or score >= beta) and (deadline - time.perf_counter()) > 0.22:
                score, cand = _alpha_beta(board, depth, 0, NEG_INF, POS_INF, deadline, nodes)
            if cand is not None and cand in board.legal_moves:
                best_move = cand
                prev_score = score
            if abs(score) >= MATE_THRESHOLD:
                break
        except _SearchTimeout:
            break

    uci = format_move_uci(best_move)
    try:
        if chess.Move.from_uci(uci) in board.legal_moves:
            return uci
    except ValueError:
        pass
    return format_move_uci(legal_moves[0])


if __name__ == "__main__":
    t0 = time.perf_counter()
    mv = get_move(chess.STARTING_FEN)
    print(mv, f"({time.perf_counter() - t0:.3f}s)")