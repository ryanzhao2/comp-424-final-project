"""Student agent: iterative-deepening alpha-beta search for Goblet Gobblers."""

import time

import constants

from agents.agent import Agent
from constants import STEP_TIME_LIMIT
from helpers import LINES, check_winner, get_valid_moves, top_view
from store import register_agent


_MATE_SCORE = 1_000_000
_INFINITY = 2_000_000
_EXACT, _LOWER, _UPPER = 0, 1, 2
_BLOCK_CREDIT = 0.90
_COVERABLE_BLOCK_CREDIT = 0.80
_MASK64 = (1 << 64) - 1
_LINE_WEIGHTS = {
    3: (0.0, 2.5, 65.0, 0.0),
    4: (0.0, 1.0, 9.0, 95.0, 0.0),
}


def _splitmix64(value):
    """Return a stable, well-mixed 64-bit value for a Zobrist table entry."""
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _build_zobrist_tables():
    """Build deterministic keys for board slots and reserve counts."""
    sequence = 0

    def next_key():
        nonlocal sequence
        key = _splitmix64(sequence)
        sequence += 1
        return key

    board_keys = []
    for _r in range(constants.BOARD_SIZE):
        row = []
        for _c in range(constants.BOARD_SIZE):
            cell = []
            for _size in range(constants.NUM_SIZES):
                owners = [0] * (constants.OBSTACLE + 1)
                for owner in range(1, constants.OBSTACLE + 1):
                    owners[owner] = next_key()
                cell.append(tuple(owners))
            row.append(tuple(cell))
        board_keys.append(tuple(row))

    max_reserve = max(constants.INITIAL_RESERVE)
    reserve_keys = [None]
    for _player in (1, 2):
        player_keys = []
        for _size in range(constants.NUM_SIZES):
            player_keys.append(tuple(next_key() for _ in range(max_reserve + 1)))
        reserve_keys.append(tuple(player_keys))

    return tuple(board_keys), tuple(reserve_keys)


_ZOBRIST_BOARD, _ZOBRIST_RESERVES = _build_zobrist_tables()


def _position_hash(board, reserves):
    """Hash every board slot and reserve count for the current position."""
    value = 0
    for r in range(constants.BOARD_SIZE):
        for c in range(constants.BOARD_SIZE):
            for size in range(constants.NUM_SIZES):
                owner = int(board[r, c, size])
                if owner:
                    value ^= _ZOBRIST_BOARD[r][c][size][owner]
    for player in (1, 2):
        for size in range(constants.NUM_SIZES):
            count = int(reserves[player, size])
            value ^= _ZOBRIST_RESERVES[player][size][count]
    return value


def _hash_after_move(board, reserves, player, move, position_hash):
    """Update a position hash for one legal move without rescanning the state."""
    value = position_hash
    if move.src is None:
        old_count = int(reserves[player, move.size])
        reserve_keys = _ZOBRIST_RESERVES[player][move.size]
        value ^= reserve_keys[old_count] ^ reserve_keys[old_count - 1]
    else:
        sr, sc = move.src
        value ^= _ZOBRIST_BOARD[sr][sc][move.size][player]

    dr, dc = move.dest
    value ^= _ZOBRIST_BOARD[dr][dc][move.size][player]
    return value


def _make_move(board, reserves, player, move):
    """Apply a generated legal move, returning enough information to undo it."""
    if move.src is None:
        reserves[player, move.size] -= 1
    else:
        sr, sc = move.src
        board[sr, sc, move.size] = 0
    dr, dc = move.dest
    board[dr, dc, move.size] = player


def _undo_move(board, reserves, player, move):
    """Undo a move made by _make_move."""
    dr, dc = move.dest
    board[dr, dc, move.size] = 0
    if move.src is None:
        reserves[player, move.size] += 1
    else:
        sr, sc = move.src
        board[sr, sc, move.size] = player


def _evaluate(board, reserves, perspective, lines):
    """Score lines and positional features from `perspective`'s point of view."""
    owners, sizes = top_view(board)
    owners, sizes = owners.tolist(), sizes.tolist()
    reserve_counts = reserves.tolist()
    other = 3 - perspective
    weights = _LINE_WEIGHTS[constants.WIN_LENGTH]
    score = 0.0

    for line in lines:
        mine = theirs = 0
        my_largest = their_largest = -1
        blocked = False
        for r, c in line:
            owner = owners[r][c]
            if owner == constants.OBSTACLE:
                blocked = True
                break
            if owner == perspective:
                mine += 1
                my_largest = max(my_largest, sizes[r][c])
            elif owner == other:
                theirs += 1
                their_largest = max(their_largest, sizes[r][c])

        if blocked:
            continue
        if mine and not theirs:
            score += weights[mine]
        elif theirs and not mine:
            score -= weights[theirs]
        elif mine and theirs:
            # Mixed lines still matter because a non-large blocker can be covered.
            score += weights[mine] - weights[theirs]
            my_block = (_BLOCK_CREDIT if my_largest == constants.LARGE
                        else _COVERABLE_BLOCK_CREDIT)
            their_block = (_BLOCK_CREDIT if their_largest == constants.LARGE
                           else _COVERABLE_BLOCK_CREDIT)
            score += my_block * weights[theirs] - their_block * weights[mine]

    # A small positional term breaks ties between otherwise equal line patterns.
    # The four central cells participate in more possible winning lines.
    center_min = (constants.BOARD_SIZE - 1) // 2
    center_max = constants.BOARD_SIZE // 2
    for r in range(constants.BOARD_SIZE):
        for c in range(constants.BOARD_SIZE):
            owner = owners[r][c]
            if owner not in (1, 2):
                continue
            sign = 1.0 if owner == perspective else -1.0
            if center_min <= r <= center_max and center_min <= c <= center_max:
                score += sign * 0.30
            size = sizes[r][c]
            score += sign * (0.04 * size)

    # Retaining larger pieces leaves more ways to cover opposing tops later.
    for size, value in ((1, 0.06), (2, 0.14)):
        score += value * (reserve_counts[perspective][size]
                          - reserve_counts[other][size])

    return score


def _can_win_next(board, reserves, side, lines, context):
    """Return whether `side` has a legal move that wins immediately."""
    owners, _ = top_view(board)
    owners = owners.tolist()
    targets = set()
    for line in lines:
        missing = [(r, c) for r, c in line if owners[r][c] != side]
        if len(missing) == 1:
            r, c = missing[0]
            if owners[r][c] != constants.OBSTACLE:
                targets.add((r, c))

    if not targets:
        return False

    _time_check(context, force=True)
    moves = get_valid_moves(board, reserves, side)
    for index, move in enumerate(moves):
        if index & 7 == 0:
            _time_check(context, force=True)
        if move.dest not in targets:
            continue
        _make_move(board, reserves, side, move)
        try:
            if check_winner(board, side) == side:
                return True
        finally:
            _undo_move(board, reserves, side, move)
    return False


def _time_check(context, force=False):
    """Raise when the current iterative-deepening pass reaches its time budget."""
    if force or (context["nodes"] & 31) == 0:
        if time.perf_counter() >= context["deadline"]:
            raise TimeoutError


def _threat_targets(owners, side, lines):
    """Return cells that complete a line for `side` if occupied by it."""
    targets = set()
    for line in lines:
        missing = [(r, c) for r, c in line if owners[r][c] != side]
        if len(missing) == 1:
            r, c = missing[0]
            if owners[r][c] != constants.OBSTACLE:
                targets.add((r, c))
    return targets


def _ordered_moves(board, side, moves, lines, context):
    """Order moves with cheap tactical and positional hints."""
    owners, _ = top_view(board)
    owners = owners.tolist()
    own_targets = _threat_targets(owners, side, lines)
    enemy_targets = _threat_targets(owners, 3 - side, lines)
    center_min = (constants.BOARD_SIZE - 1) // 2
    center_max = constants.BOARD_SIZE // 2
    scored = []

    for index, move in enumerate(moves):
        if index & 7 == 7:
            _time_check(context, force=True)
        dr, dc = move.dest
        score = 0.0
        if (dr, dc) in own_targets:
            score += 20.0
        if (dr, dc) in enemy_targets:
            score += 10.0
        if owners[dr][dc] == 3 - side:
            score += 1.0
        if center_min <= dr <= center_max and center_min <= dc <= center_max:
            score += 0.25

        # Preserve larger pieces when a smaller piece can make a similar move.
        score += 0.05 * (constants.LARGE - move.size)
        if move.src is not None:
            sr, sc = move.src
            if any(board[sr, sc, size] == 3 - side for size in range(move.size)):
                score -= 2.0
        scored.append((score, index, move))

    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return [item[2] for item in scored]


def _search_child(board, reserves, side, move, depth, alpha, beta,
                  root_player, ply, lines, context, table, position_hash):
    """Search one child position, updating the board in place and restoring it."""
    child_hash = _hash_after_move(board, reserves, side, move, position_hash)
    _make_move(board, reserves, side, move)
    try:
        winner = check_winner(board, side)
        if winner == root_player:
            return _MATE_SCORE - (ply + 1)
        if winner != 0:
            return -_MATE_SCORE + (ply + 1)
        if ply + 1 >= constants.MAX_PLIES:
            return 0.0
        return _alpha_beta(board, reserves, 3 - side, depth - 1,
                           alpha, beta, root_player, ply + 1,
                           lines, context, table, child_hash)
    finally:
        _undo_move(board, reserves, side, move)


def _store_tt(table, key, depth, score, bound, best_move):
    """Prefer deeper table entries and, at equal depth, exact/tighter bounds."""
    previous = table.get(key)
    replace = previous is None or depth > previous[0]
    if previous is not None and depth == previous[0]:
        old_depth, old_score, old_bound, _ = previous
        if bound == _EXACT and old_bound != _EXACT:
            replace = True
        elif old_bound != _EXACT and bound == old_bound == _LOWER and score > old_score:
            replace = True
        elif old_bound != _EXACT and bound == old_bound == _UPPER and score < old_score:
            replace = True
        elif bound == old_bound == _EXACT:
            replace = True
    if replace:
        table[key] = (depth, score, bound, best_move)


def _alpha_beta(board, reserves, side, depth, alpha, beta, root_player, ply,
                lines, context, table, position_hash):
    """Return a minimax score with alpha-beta pruning and a depth-aware TT."""
    context["nodes"] += 1
    _time_check(context)

    if ply >= constants.MAX_PLIES:
        return 0.0
    if depth <= 0:
        return _evaluate(board, reserves, root_player, lines)

    key = (position_hash, side, ply)
    entry = table.get(key)
    preferred = None
    if entry is not None:
        entry_depth, entry_score, entry_bound, preferred = entry
        if entry_depth >= depth:
            if entry_bound == _EXACT:
                return entry_score
            if entry_bound == _LOWER:
                alpha = max(alpha, entry_score)
            else:
                beta = min(beta, entry_score)
            if alpha >= beta:
                return entry_score

    alpha_original, beta_original = alpha, beta

    moves = get_valid_moves(board, reserves, side)
    if not moves:
        if constants.ALLOW_MOVES:
            return (-_MATE_SCORE + ply) if side == root_player else (_MATE_SCORE - ply)

        # With board moves disabled, a player with no placement passes if the
        # opponent still has a move. If neither can place, the game is drawn.
        if not get_valid_moves(board, reserves, 3 - side):
            return 0.0
        if ply + 1 >= constants.MAX_PLIES:
            return 0.0
        return _alpha_beta(board, reserves, 3 - side, depth - 1, alpha, beta,
                           root_player, ply + 1, lines, context, table,
                           position_hash)

    maximizing = side == root_player
    best_move = None
    best_score = -_INFINITY if maximizing else _INFINITY

    # Search the transposition-table move before ordering its siblings. A cutoff
    # here avoids scoring and sorting the rest of the node's children.
    if preferred in moves:
        best_score = _search_child(board, reserves, side, preferred, depth,
                                   alpha, beta, root_player, ply, lines,
                                   context, table, position_hash)
        best_move = preferred
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)
        if alpha >= beta:
            if best_score <= alpha_original:
                bound = _UPPER
            elif best_score >= beta_original:
                bound = _LOWER
            else:
                bound = _EXACT
            _store_tt(table, key, depth, best_score, bound, best_move)
            return best_score
        moves = [move for move in moves if move != preferred]

    # At depth one, ordering costs more than it can save; the recursion below
    # only evaluates each resulting position.
    ordered = moves if depth == 1 else _ordered_moves(board, side, moves, lines, context)
    for index, move in enumerate(ordered):
        if index & 7 == 7:
            _time_check(context, force=True)
        score = _search_child(board, reserves, side, move, depth,
                              alpha, beta, root_player, ply, lines,
                              context, table, position_hash)
        if maximizing:
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, best_score)
        else:
            if score < best_score:
                best_score, best_move = score, move
            beta = min(beta, best_score)
        if alpha >= beta:
            break

    if best_score <= alpha_original:
        bound = _UPPER
    elif best_score >= beta_original:
        bound = _LOWER
    else:
        bound = _EXACT
    _store_tt(table, key, depth, best_score, bound, best_move)
    return best_score


@register_agent("student_agent")
class StudentAgent(Agent):
    """Choose moves using iterative-deepening minimax with alpha-beta pruning."""

    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self._turns_taken = 0

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        This implementation uses iterative deepening and returns the best move found
        before the per-turn search budget expires.
        """
        start = time.perf_counter()
        # This is the documented ply of this agent's current turn. It also lets
        # the search respect the referee's 100-ply draw limit.
        ply = 2 * self._turns_taken + player - 1
        self._turns_taken += 1
        lines = LINES[constants.WIN_LENGTH]
        budget = max(0.05, min(STEP_TIME_LIMIT - 0.20, STEP_TIME_LIMIT * 0.84))
        context = {
            "deadline": start + budget,
            "nodes": 0,
        }
        # Keep this table across all iterative-deepening depths in this turn.
        table = {}
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None

        position_hash = _position_hash(board, reserves)

        # Score root actions once. Keep moves that allow an immediate opponent win
        # as fallbacks only when no safe move exists.
        safe_scored = []
        unsafe_scored = []
        fallback = moves[0]
        fallback_score = -_INFINITY
        safe_fallback = None
        safe_fallback_score = -_INFINITY
        try:
            for index, move in enumerate(moves):
                _make_move(board, reserves, player, move)
                try:
                    winner = check_winner(board, player)
                    if winner == player:
                        return move
                    if winner == opponent:
                        score = -_MATE_SCORE + (ply + 1)
                        unsafe = True
                    elif ply + 1 >= constants.MAX_PLIES:
                        score = 0.0
                        unsafe = False
                    elif _can_win_next(board, reserves, opponent, lines, context):
                        score = _evaluate(board, reserves, player, lines)
                        unsafe = True
                    else:
                        score = _evaluate(board, reserves, player, lines)
                        unsafe = False
                finally:
                    _undo_move(board, reserves, player, move)

                if score > fallback_score:
                    fallback, fallback_score = move, score
                entry = (score, index, move)
                if unsafe:
                    unsafe_scored.append(entry)
                else:
                    safe_scored.append(entry)
                    if score > safe_fallback_score:
                        safe_fallback, safe_fallback_score = move, score
                if index & 7 == 7:
                    _time_check(context, force=True)
        except TimeoutError:
            move = safe_fallback if safe_fallback is not None else fallback
            return move

        scored = safe_scored if safe_scored else unsafe_scored
        if safe_scored:
            fallback = safe_fallback
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        ordered_root = [item[2] for item in scored]
        best_move = fallback

        # Keep only fully completed iterations. A timeout in a deeper iteration
        # cannot replace a legal move with a partially searched result.
        # The root actions were already scored statically above, so start at depth 2.
        depth = 2
        while depth <= constants.MAX_PLIES - ply:
            iteration_best = best_move
            iteration_score = -_INFINITY
            alpha, beta = -_INFINITY, _INFINITY
            try:
                for move in ordered_root:
                    _time_check(context, force=True)
                    score = _search_child(board, reserves, player, move, depth,
                                          alpha, beta, player, ply, lines,
                                          context, table, position_hash)
                    if score > iteration_score:
                        iteration_score, iteration_best = score, move
                    alpha = max(alpha, iteration_score)
                    if alpha >= beta:
                        break
            except TimeoutError:
                break

            best_move = iteration_best
            # Search the previous iteration's best move first next time.
            ordered_root.remove(best_move)
            ordered_root.insert(0, best_move)
            if iteration_score >= _MATE_SCORE - constants.MAX_PLIES:
                break
            depth += 1

        return best_move
