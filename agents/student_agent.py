"""Student agent: iterative-deepening alpha-beta search for Goblet Gobblers."""

import time
import random
import constants

from agents.agent import Agent
from constants import STEP_TIME_LIMIT
from helpers import LINES, get_valid_moves
from store import register_agent

# Turn false on submission for stack trace off
_DEBUG_DEPTH = True
_MATE_SCORE = 1_000_000
_MATE_THRESHOLD = _MATE_SCORE - 1000
_MAX_TABLE_SIZE = 200_000
_INFINITY = 2_000_000
_EXACT, _LOWER, _UPPER = 0, 1, 2
_LINE_WEIGHTS = {
    3: (0.0, 2.5, 65.0, 0.0),
    4: (0.0, 1.0, 9.0, 95.0, 0.0),
}
_BOARD_SIZE_VALUES = (0.12, 0.42, 1.00)


def _init_zobrist():
    board_size = constants.BOARD_SIZE
    num_sizes = constants.NUM_SIZES
    max_reserve = max(constants.INITIAL_RESERVE) + 1
    rng = random.Random(42)

    # Zobrist board variables: (row, col, size, player)
    zobrist_board = tuple(
        tuple(
            tuple(
                (0, rng.getrandbits(64), rng.getrandbits(64))
                for _ in range(num_sizes)
            )
            for _ in range(board_size)
        )
        for _ in range(board_size)
    )
    # Zobrist reserve variables: (player, size, reserve_count)
    zobrist_reserves = tuple(
        tuple(
            tuple(rng.getrandbits(64) for _ in range(max_reserve + 1))
            for _ in range(num_sizes)
        )
        for _ in range(3)
    )
    # Opponent
    zobrist_turn = rng.getrandbits(64)
    return zobrist_board, zobrist_reserves, zobrist_turn


def _next_hash(board_hash, reserves, side, move, zobrist_board, zobrist_reserves, zobrist_turn):
    """Update hash for every move type."""
    src, dest, size = move
    dest_row, dest_col = dest

    next_hash = board_hash ^ zobrist_board[dest_row][dest_col][size][side] ^ zobrist_turn

    # Placement move
    if src is None:
        old_count = reserves[side][size]
        next_hash ^= zobrist_reserves[side][size][old_count]
        next_hash ^= zobrist_reserves[side][size][old_count - 1]
    # Board move
    else:
        src_row, src_col = src
        next_hash ^= zobrist_board[src_row][src_col][size][side]

    return next_hash


def _compute_board_hash(stacks, reserves, side, zob_board, zob_reserves, zob_turn):
    """Root hash table computation."""
    board_size = constants.BOARD_SIZE
    num_sizes = constants.NUM_SIZES
    board_hash = zob_turn if side == 2 else 0

    for row in range(board_size):
        for col in range(board_size):
            cell = stacks[row][col]
            for size in range(num_sizes):
                p = cell[size]
                if p in (1, 2):
                    board_hash ^= zob_board[row][col][size][p]

    for p in (1, 2):
        for size in range(num_sizes):
            board_hash ^= zob_reserves[p][size][reserves[p][size]]

    return board_hash


def _probe_table(table, board_hash, depth, alpha, beta, ply):
    """Look up a cached position; returns (hit, score, alpha, beta, preferred_move)."""
    entry = table.get(board_hash)
    if entry is None:
        return False, 0.0, alpha, beta, None

    entry_depth, entry_score, entry_bound, preferred = entry

    # Turn node mating patterns into ply based mating patterns
    if entry_score > _MATE_THRESHOLD:
        entry_score -= ply
    elif entry_score < -_MATE_THRESHOLD:
        entry_score += ply

    # Reuse bound if searched ATLEAST as deep as expected
    if entry_depth >= depth:
        if entry_bound == _EXACT:
            return True, entry_score, alpha, beta, preferred
        if entry_bound == _LOWER:
            alpha = max(alpha, entry_score)
        else:
            beta = min(beta, entry_score)
        if alpha >= beta:
            return True, entry_score, alpha, beta, preferred

    # Otherwise checked preferred first to prune more nodes
    return False, 0.0, alpha, beta, preferred


def _store_in_table(table, board_hash, depth, best_score,
                    alpha_original, beta_original, best_move, ply):
    """Save the searched position in `table` without storing `ply` in the key."""
    score_to_store = best_score
    if score_to_store > _MATE_THRESHOLD:
        score_to_store += ply
    elif score_to_store < -_MATE_THRESHOLD:
        score_to_store -= ply

    if best_score <= alpha_original:
        bound = _UPPER
    elif best_score >= beta_original:
        bound = _LOWER
    else:
        bound = _EXACT

    previous = table.get(board_hash)
    if previous is not None:
        old_depth, _, old_bound, _ = previous
        if depth < old_depth:
            return
        if depth == old_depth and bound != _EXACT and old_bound == _EXACT:
            return
    elif len(table) >= _MAX_TABLE_SIZE:
        table.clear()

    table[board_hash] = (depth, score_to_store, bound, best_move)


def _check_winner(top_owner, last_mover, lines):
    """Pure-Python implementation of helpers.check_winner."""
    # Check opponent first
    other = 3 - last_mover
    for line in lines:
        won = True
        for r, c in line:
            if top_owner[r][c] != other:
                won = False
                break
        if won:
            return other

    for line in lines:
        won = True
        for r, c in line:
            if top_owner[r][c] != last_mover:
                won = False
                break
        if won:
            return last_mover

    return 0


def _get_valid_moves(top_owner, top_size, reserves, side, board_size, num_sizes,
                     allow_moves, obstacle):
    """Pure-Python implementation of get_valid_moves returning (src, dest, size)."""
    moves = []
    res = reserves[side]

    # Reserve placements: (None, dest, size)
    for size in range(num_sizes):
        if res[size] > 0:
            for r in range(board_size):
                row_owner = top_owner[r]
                row_size = top_size[r]
                for c in range(board_size):
                    if row_owner[c] != obstacle and row_size[c] < size:
                        moves.append((None, (r, c), size))

    # Board moves: lift top piece from (sr, sc) onto smaller/empty (dr, dc)
    if allow_moves:
        for sr in range(board_size):
            s_owner = top_owner[sr]
            s_size = top_size[sr]
            for sc in range(board_size):
                if s_owner[sc] == side:
                    size = s_size[sc]
                    src = (sr, sc)
                    for dr in range(board_size):
                        d_owner = top_owner[dr]
                        d_size = top_size[dr]
                        for dc in range(board_size):
                            if (dr != sr or dc != sc) and d_owner[dc] != obstacle and d_size[dc] < size:
                                moves.append((src, (dr, dc), size))
    return moves


def _move_priority(stacks, top_owner, top_size, side, move, ply, preferred, context):
    if move == preferred:
        return 10_000_000

    src, dest, size = move
    dest_row, dest_col = dest
    dest_owner = top_owner[dest_row][dest_col]
    dest_size = top_size[dest_row][dest_col]
    opponent = 3 - side
    score = 0

    # Prefer gobbling opponent pieces (especially larger ones)
    if dest_owner == opponent:
        score += 50_000 + dest_size * 5_000

    # Killer moves from sibling cutoffs at this ply
    killers = context["killers"][ply]
    if move == killers[0]:
        score += 30_000
    elif move == killers[1]:
        score += 20_000

    score += context["history"][side - 1].get(move, 0)
    score += int(context["square_weights"][dest_row][dest_col] * 50) + size * 30

    # Penalize lifting off an opponent piece (revealing it)
    if src is not None:
        src_row, src_col = src
        cell = stacks[src_row][src_col]
        for under_size in range(size - 1, -1, -1):
            under_owner = cell[under_size]
            if under_owner != 0:
                if under_owner == opponent:
                    score -= 8_000
                break

    return score


def _make_move(stacks, top_owner, top_size, reserves, player, move):
    """Apply a legal move in pure Python and return undo info."""
    src, dest, size = move
    dr, dc = dest
    prev_dest_owner = top_owner[dr][dc]
    prev_dest_size = top_size[dr][dc]

    stacks[dr][dc][size] = player
    top_owner[dr][dc] = player
    top_size[dr][dc] = size

    if src is None:
        reserves[player][size] -= 1
    else:
        # Reveal next smaller piece underneath source, if any
        sr, sc = src
        cell = stacks[sr][sc]
        cell[size] = 0
        new_owner = 0
        new_size = -1
        for under_size in range(size - 1, -1, -1):
            owner = cell[under_size]
            if owner != 0:
                new_owner = owner
                new_size = under_size
                break
        top_owner[sr][sc] = new_owner
        top_size[sr][sc] = new_size

    return prev_dest_owner, prev_dest_size


def _undo_move(stacks, top_owner, top_size, reserves, player, move, undo_info):
    """Undo a move made by _make_move."""
    src, dest, size = move
    prev_dest_owner, prev_dest_size = undo_info
    dr, dc = dest

    stacks[dr][dc][size] = 0
    top_owner[dr][dc] = prev_dest_owner
    top_size[dr][dc] = prev_dest_size

    if src is None:
        reserves[player][size] += 1
    else:
        sr, sc = src
        stacks[sr][sc][size] = player
        top_owner[sr][sc] = player
        top_size[sr][sc] = size


def _evaluate(stacks, top_owner, top_size, reserves, perspective, side_to_move,
              lines, square_weights):
    """Pure-Python evaluation of lines, coverable threats, forks, reserves, and traps."""
    other = 3 - perspective
    win_length = constants.WIN_LENGTH
    weights = _LINE_WEIGHTS[win_length]
    allow_moves = constants.ALLOW_MOVES
    board_size = constants.BOARD_SIZE

    my_res_large = reserves[perspective][constants.LARGE]
    opp_res_large = reserves[other][constants.LARGE]
    my_res_med = reserves[perspective][constants.MEDIUM]
    opp_res_med = reserves[other][constants.MEDIUM]
    my_res_total = reserves[perspective][0] + my_res_med + my_res_large
    opp_res_total = reserves[other][0] + opp_res_med + opp_res_large

    score = 0.0
    my_board_large = opp_board_large = 0
    my_board_med = opp_board_med = 0
    my_board_total = opp_board_total = 0

    # Single board pass: square control, dynamic Medium immunity, and trapped pieces
    for r in range(board_size):
        row_owner = top_owner[r]
        row_size = top_size[r]
        row_stacks = stacks[r]
        row_weights = square_weights[r]
        for c in range(board_size):
            owner = row_owner[c]
            if owner not in (1, 2):
                continue
            size = row_size[c]
            sign = 1.0 if owner == perspective else -1.0
            value = 0.25 * row_weights[c] + _BOARD_SIZE_VALUES[size]

            if owner == perspective:
                my_board_total += 1
                if size == constants.LARGE:
                    my_board_large += 1
                elif size == constants.MEDIUM:
                    my_board_med += 1
                    if opp_res_large == 0:
                        value += 0.35
            else:
                opp_board_total += 1
                if size == constants.LARGE:
                    opp_board_large += 1
                elif size == constants.MEDIUM:
                    opp_board_med += 1
                    if my_res_large == 0:
                        value += 0.35

            if allow_moves and size > 0:
                cell = row_stacks[c]
                for under_size in range(size - 1, -1, -1):
                    under_owner = cell[under_size]
                    if under_owner != 0:
                        if under_owner != owner:
                            value += 0.45 * (under_size + 1) - 0.25
                        break

            score += sign * value

    my_has_threat = opp_has_threat = False
    my_has_fork = opp_has_fork = False
    first_my_threat = first_opp_threat = None

    # Line pass: score line potential & detect open threats and forks
    for line in lines:
        mine = theirs = 0
        my_largest = their_largest = -1
        my_line_large = their_line_large = 0
        my_line_med = their_line_med = 0
        my_missing = opp_missing = None

        for r, c in line:
            owner = top_owner[r][c]
            sz = top_size[r][c]
            if owner == perspective:
                mine += 1
                if sz > my_largest:
                    my_largest = sz
                if sz == constants.LARGE:
                    my_line_large += 1
                elif sz == constants.MEDIUM:
                    my_line_med += 1
                opp_missing = (r, c)
            elif owner == other:
                theirs += 1
                if sz > their_largest:
                    their_largest = sz
                if sz == constants.LARGE:
                    their_line_large += 1
                elif sz == constants.MEDIUM:
                    their_line_med += 1
                my_missing = (r, c)
            else:
                my_missing = (r, c)
                opp_missing = (r, c)

        # Unblocked own line
        if mine and not theirs:
            value = weights[mine]
            if my_largest == constants.LARGE:
                value *= 1.15
            score += value
            if mine == win_length - 1 and my_missing is not None:
                if my_res_total > 0 or (allow_moves and my_board_total > mine):
                    if not my_has_threat:
                        my_has_threat = True
                        first_my_threat = my_missing
                    elif my_missing != first_my_threat:
                        my_has_fork = True

        # Unblocked opponent line
        elif theirs and not mine:
            value = weights[theirs]
            if their_largest == constants.LARGE:
                value *= 1.15
            score -= value
            if theirs == win_length - 1 and opp_missing is not None:
                if opp_res_total > 0 or (allow_moves and opp_board_total > theirs):
                    if not opp_has_threat:
                        opp_has_threat = True
                        first_opp_threat = opp_missing
                    elif opp_missing != first_opp_threat:
                        opp_has_fork = True

        # Contested line: non-Large blockers can still be gobbled
        elif mine and theirs:
            if their_largest < constants.LARGE:
                my_can_cover = (
                    my_res_large > 0
                    or (allow_moves and my_board_large > my_line_large)
                    or (
                        their_largest == constants.SMALL
                        and (my_res_med > 0 or (allow_moves and my_board_med > my_line_med))
                    )
                )
                if mine == win_length - 1 and theirs == 1 and my_can_cover and my_missing is not None:
                    score += 0.70 * weights[mine]
                    if not my_has_threat:
                        my_has_threat = True
                        first_my_threat = my_missing
                    elif my_missing != first_my_threat:
                        my_has_fork = True
                else:
                    score += (0.25 if my_can_cover else 0.08) * weights[mine]
            elif allow_moves:
                score += 0.03 * weights[mine]

            if my_largest < constants.LARGE:
                opp_can_cover = (
                    opp_res_large > 0
                    or (allow_moves and opp_board_large > their_line_large)
                    or (
                        my_largest == constants.SMALL
                        and (opp_res_med > 0 or (allow_moves and opp_board_med > their_line_med))
                    )
                )
                if theirs == win_length - 1 and mine == 1 and opp_can_cover and opp_missing is not None:
                    score -= 0.70 * weights[theirs]
                    if not opp_has_threat:
                        opp_has_threat = True
                        first_opp_threat = opp_missing
                    elif opp_missing != first_opp_threat:
                        opp_has_fork = True
                else:
                    score -= (0.25 if opp_can_cover else 0.08) * weights[theirs]
            elif allow_moves:
                score -= 0.03 * weights[theirs]

    if my_has_fork:
        score += 350.0
    if opp_has_fork:
        score -= 350.0

    # Tempo bonus (amplified when the side to move holds an active threat)
    if side_to_move == perspective:
        score += 0.40 + (25.0 if my_has_threat else 0.0)
    else:
        score -= 0.40 + (25.0 if opp_has_threat else 0.0)

    # Reserve piece value (Large pieces kept in reserve provide gobble threat)
    for owner, sign in ((perspective, 1.0), (other, -1.0)):
        large_count = reserves[owner][constants.LARGE]
        med_count = reserves[owner][constants.MEDIUM]
        small_count = reserves[owner][constants.SMALL]
        score += sign * (
            0.45 * min(large_count, 1)
            + 0.20 * max(0, large_count - 1)
            + 0.12 * med_count
            + 0.02 * small_count
        )

    return score


def _search_child(stacks, top_owner, top_size, reserves, side, move, depth,
                  alpha, beta, root_player, ply, lines, context, table,
                  board_hash, zobrist, ext):
    """Apply one move, search its subtree, and restore the board."""
    next_hash = _next_hash(board_hash, reserves, side, move, *zobrist)
    undo_info = _make_move(stacks, top_owner, top_size, reserves, side, move)
    try:
        winner = _check_winner(top_owner, side, lines)
        if winner == root_player:
            return _MATE_SCORE - (ply + 1)
        if winner != 0:
            return -_MATE_SCORE + (ply + 1)
        if ply + 1 >= context["max_plies"]:
            return 0.0
        return _alpha_beta(stacks, top_owner, top_size, reserves, 3 - side,
                           depth - 1, alpha, beta, root_player, ply + 1,
                           lines, context, table, next_hash, zobrist, ext)
    finally:
        _undo_move(stacks, top_owner, top_size, reserves, side, move, undo_info)


def _time_check(context, force=False):
    """Raise when the current iterative-deepening pass reaches its time budget."""
    if force or (context["nodes"] & 63) == 0:
        if time.perf_counter() >= context["deadline"]:
            raise TimeoutError


def _alpha_beta(stacks, top_owner, top_size, reserves, side, depth, alpha, beta,
                root_player, ply, lines, context, table, board_hash, zobrist, ext=0):
    """Return a minimax score with alpha-beta pruning and a depth-aware TT."""
    context["nodes"] += 1
    _time_check(context)

    if ply >= context["max_plies"]:
        return 0.0

    if depth <= 0:
        score = _evaluate(stacks, top_owner, top_size, reserves, root_player,
                          side, lines, context["square_weights"])
        if ext == 0 and abs(score) >= 85.0:
            depth = 1
            ext = 1
        else:
            return score

    alpha_original, beta_original = alpha, beta

    hit, cached_score, alpha, beta, preferred = _probe_table(
        table, board_hash, depth, alpha, beta, ply
    )
    if hit:
        return cached_score

    moves = _get_valid_moves(
        top_owner, top_size, reserves, side,
        context["board_size"], context["num_sizes"],
        context["allow_moves"], context["obstacle"]
    )
    if not moves:
        # With board moves allowed, no legal moves is a loss; otherwise pass or draw
        if context["allow_moves"]:
            return (-_MATE_SCORE + ply) if side == root_player else (_MATE_SCORE - ply)

        if not _get_valid_moves(
            top_owner, top_size, reserves, 3 - side,
            context["board_size"], context["num_sizes"],
            False, context["obstacle"]
        ):
            return 0.0
        if ply + 1 >= context["max_plies"]:
            return 0.0
        return _alpha_beta(stacks, top_owner, top_size, reserves, 3 - side,
                           depth - 1, alpha, beta, root_player, ply + 1,
                           lines, context, table, board_hash ^ zobrist[2],
                           zobrist, ext)

    maximizing = side == root_player
    best_move = None
    best_score = -_INFINITY if maximizing else _INFINITY

    # Search TT move before sorting siblings
    if preferred is not None and preferred in moves:
        best_score = _search_child(stacks, top_owner, top_size, reserves, side,
                                   preferred, depth, alpha, beta, root_player,
                                   ply, lines, context, table, board_hash,
                                   zobrist, ext)
        best_move = preferred
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)
        if alpha >= beta:
            _store_in_table(table, board_hash, depth, best_score,
                            alpha_original, beta_original, best_move, ply)
            return best_score
        moves = [move for move in moves if move != preferred]

    # Skip move-priority sorting at frontier nodes (depth == 1)
    ordered = moves if depth == 1 else sorted(
        moves,
        key=lambda move: _move_priority(
            stacks, top_owner, top_size, side, move, ply, None, context
        ),
        reverse=True,
    )
    for move in ordered:
        score = _search_child(stacks, top_owner, top_size, reserves, side,
                              move, depth, alpha, beta, root_player, ply,
                              lines, context, table, board_hash, zobrist, ext)
        if maximizing:
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, best_score)
        else:
            if score < best_score:
                best_score, best_move = score, move
            beta = min(beta, best_score)

        if alpha >= beta:
            killers = context["killers"][ply]
            if killers[0] != move:
                killers[1] = killers[0]
                killers[0] = move
            hist = context["history"][side - 1]
            hist[move] = hist.get(move, 0) + depth * depth
            break

    _store_in_table(table, board_hash, depth, best_score,
                    alpha_original, beta_original, best_move, ply)
    return best_score


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent once per game within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self._table = {}
        self._zobrist = _init_zobrist()
        self.name = "StudentAgent"
        self._turns_taken = 0
        self._active_lines = None
        self._square_weights = None
        self._killers = [[None, None] for _ in range(constants.MAX_PLIES + 4)]
        self._history = [{}, {}]
        self._recent_hashes = []

    def _init_board_tables(self, board):
        board_size = constants.BOARD_SIZE
        obstacle = constants.OBSTACLE
        all_lines = LINES[constants.WIN_LENGTH]

        active_lines = []
        for line in all_lines:
            if not any(int(board[r, c, 0]) == obstacle for r, c in line):
                active_lines.append(line)

        weights = [[0.0] * board_size for _ in range(board_size)]
        for line in active_lines:
            for r, c in line:
                weights[r][c] += 1.0

        center_min = (board_size - 1) // 2
        center_max = board_size // 2
        for r in range(center_min, center_max + 1):
            for c in range(center_min, center_max + 1):
                if int(board[r, c, 0]) != obstacle:
                    weights[r][c] += 0.45

        self._active_lines = tuple(active_lines)
        self._square_weights = tuple(tuple(row) for row in weights)

    def _convert_state(self, board, reserves):
        """Convert NumPy board and reserves once per turn into pure-Python lists."""
        board_size = constants.BOARD_SIZE
        num_sizes = constants.NUM_SIZES
        obstacle = constants.OBSTACLE

        stacks = []
        top_owner = []
        top_size = []
        for r in range(board_size):
            row_stacks = []
            row_owner = []
            row_size = []
            for c in range(board_size):
                if int(board[r, c, 0]) == obstacle:
                    row_stacks.append([obstacle] * num_sizes)
                    row_owner.append(obstacle)
                    row_size.append(-1)
                else:
                    cell = [int(board[r, c, s]) for s in range(num_sizes)]
                    owner = 0
                    size = -1
                    for s in range(num_sizes - 1, -1, -1):
                        if cell[s] != 0:
                            owner = cell[s]
                            size = s
                            break
                    row_stacks.append(cell)
                    row_owner.append(owner)
                    row_size.append(size)
            stacks.append(row_stacks)
            top_owner.append(row_owner)
            top_size.append(row_size)

        res_py = [
            [0] * num_sizes,
            [int(reserves[1, s]) for s in range(num_sizes)],
            [int(reserves[2, s]) for s in range(num_sizes)],
        ]
        return stacks, top_owner, top_size, res_py

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play within STEP_TIME_LIMIT."""
        start = time.perf_counter()
        ply = 2 * self._turns_taken + player - 1
        self._turns_taken += 1

        valid_moves = get_valid_moves(board, reserves, player)
        if not valid_moves:
            return None

        move_map = {(mv.src, mv.dest, mv.size): mv for mv in valid_moves}
        moves = list(move_map.keys())

        if self._active_lines is None:
            self._init_board_tables(board)

        stacks, top_owner, top_size, res_py = self._convert_state(board, reserves)
        root_hash = _compute_board_hash(stacks, res_py, player, *self._zobrist)
        self._recent_hashes.append(root_hash)
        if len(self._recent_hashes) > 8:
            self._recent_hashes.pop(0)

        lines = self._active_lines
        budget = max(0.05, min(STEP_TIME_LIMIT - 0.20, STEP_TIME_LIMIT * 0.84))
        context = {
            "deadline": start + budget,
            "nodes": 0,
            "square_weights": self._square_weights,
            "killers": self._killers,
            "history": self._history,
            "board_size": constants.BOARD_SIZE,
            "num_sizes": constants.NUM_SIZES,
            "allow_moves": constants.ALLOW_MOVES,
            "obstacle": constants.OBSTACLE,
            "max_plies": constants.MAX_PLIES,
        }
        table = self._table

        scored = []
        fallback = moves[0]
        fallback_score = -_INFINITY
        try:
            for index, move in enumerate(moves):
                undo_info = _make_move(stacks, top_owner, top_size, res_py, player, move)
                try:
                    winner = _check_winner(top_owner, player, lines)
                    if winner == player:
                        return move_map[move]
                    if winner == opponent:
                        score = -_MATE_SCORE + (ply + 1)
                    elif ply + 1 >= constants.MAX_PLIES:
                        score = 0.0
                    else:
                        score = _evaluate(stacks, top_owner, top_size, res_py,
                                          player, opponent, lines, self._square_weights)
                finally:
                    _undo_move(stacks, top_owner, top_size, res_py, player, move, undo_info)

                if score > fallback_score:
                    fallback, fallback_score = move, score
                scored.append((score, index, move))
                if index & 7 == 7:
                    _time_check(context, force=True)
        except TimeoutError:
            return move_map[fallback]

        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        ordered_root = [item[2] for item in scored]
        best_move = fallback

        completed_depth = 1
        depth = 2
        while depth <= constants.MAX_PLIES - ply:
            iteration_best = best_move
            iteration_score = -_INFINITY
            alpha, beta = -_INFINITY, _INFINITY
            try:
                for move in ordered_root:
                    _time_check(context, force=True)
                    next_hash = _next_hash(root_hash, res_py, player, move, *self._zobrist)
                    undo_info = _make_move(stacks, top_owner, top_size, res_py, player, move)
                    try:
                        winner = _check_winner(top_owner, player, lines)
                        if winner == player:
                            score = _MATE_SCORE - (ply + 1)
                        elif winner != 0:
                            score = -_MATE_SCORE + (ply + 1)
                        elif ply + 1 >= constants.MAX_PLIES:
                            score = 0.0
                        else:
                            score = _alpha_beta(stacks, top_owner, top_size, res_py,
                                                opponent, depth - 1, alpha, beta,
                                                player, ply + 1, lines, context,
                                                table, next_hash, self._zobrist)
                    finally:
                        _undo_move(stacks, top_owner, top_size, res_py, player, move, undo_info)

                    if next_hash in self._recent_hashes:
                        if 5.0 < score < _MATE_THRESHOLD:
                            score -= 3.0
                        elif -_MATE_THRESHOLD < score < -5.0:
                            score += 3.0
                    if score > iteration_score:
                        iteration_score, iteration_best = score, move
                    alpha = max(alpha, iteration_score)
                    if alpha >= beta:
                        break
            except TimeoutError:
                break

            best_move = iteration_best
            completed_depth = depth
            ordered_root.remove(best_move)
            ordered_root.insert(0, best_move)
            if iteration_score >= _MATE_SCORE - constants.MAX_PLIES:
                break
            depth += 1

        if _DEBUG_DEPTH:
            elapsed = time.perf_counter() - start
            print(
                f"[{self.name} P{player} ply {ply + 1}] "
                f"depth={completed_depth} nodes={context['nodes']} time={elapsed:.2f}s",
                flush=True,
            )
        return move_map[best_move]