"""Student agent: iterative-deepening alpha-beta search for Goblet Gobblers."""

import time

import constants

from agents.agent import Agent
from constants import LARGE, OBSTACLE, STEP_TIME_LIMIT
from helpers import LINES, check_winner, get_valid_moves, top_view
from store import register_agent


_MATE_SCORE = 1_000_000
_INFINITY = 2_000_000
_EXACT, _LOWER, _UPPER = 0, 1, 2
_LIVE_WEIGHT = 0.15
_BLOCK_CREDIT = 0.90
_COVERABLE_BLOCK_CREDIT = 0.80
_LINE_WEIGHTS = {
    3: (0.0, 2.5, 65.0, 0.0),
    4: (0.0, 1.0, 9.0, 95.0, 0.0),
}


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
    """Score visible material and progress on each non-obstacle winning line."""
    owners, sizes = top_view(board)
    owners, sizes = owners.tolist(), sizes.tolist()
    other = 3 - perspective
    weights = _LINE_WEIGHTS[constants.WIN_LENGTH]
    score = _LIVE_WEIGHT * sum(row.count(perspective) - row.count(other) for row in owners)

    for line in lines:
        mine = theirs = 0
        my_largest = their_largest = -1
        for r, c in line:
            owner = owners[r][c]
            if owner == OBSTACLE:
                break
            if owner == perspective:
                mine += 1
                my_largest = max(my_largest, sizes[r][c])
            elif owner == other:
                theirs += 1
                their_largest = max(their_largest, sizes[r][c])
        else:
            score += weights[mine] - weights[theirs]
            if mine and theirs:
                # Credit each side once for interrupting the other's line.
                # A large blocker cannot itself be covered.
                my_block = _BLOCK_CREDIT if my_largest == LARGE else _COVERABLE_BLOCK_CREDIT
                their_block = _BLOCK_CREDIT if their_largest == LARGE else _COVERABLE_BLOCK_CREDIT
                score += my_block * weights[theirs] - their_block * weights[mine]

    return score


def _move_priority(move, board, owners, side):
    """Prefer free pieces, then size, then covering an opposing top."""
    pins_enemy = False
    if move.src is not None:
        r, c = move.src
        pins_enemy = any(board[r, c, s] == 3 - side for s in range(move.size))
    r, c = move.dest
    return (not pins_enemy, move.size, owners[r][c] == 3 - side)


def _can_win_next(board, reserves, side, lines):
    """A winning reply must land on the sole missing cell of an almost-full line."""
    owners, _ = top_view(board)
    owners = owners.tolist()
    targets = set()
    for line in lines:
        missing = [(r, c) for r, c in line if owners[r][c] != side]
        if len(missing) == 1:
            r, c = missing[0]
            if owners[r][c] != OBSTACLE:
                targets.add((r, c))
    if targets:
        for reply in get_valid_moves(board, reserves, side):
            if reply.dest in targets:
                _make_move(board, reserves, side, reply)
                try:
                    if check_winner(board, side) == side:
                        return True
                finally:
                    _undo_move(board, reserves, side, reply)
    return False


def _time_check(context, force=False):
    """Raise when the current iterative-deepening pass reaches its time budget."""
    if force or (context["nodes"] & 31) == 0:
        if time.perf_counter() >= context["deadline"]:
            raise TimeoutError


def _ordered_moves(board, reserves, side, moves, maximizing, root_player,
                   ply, lines, context, preferred=None):
    """Order moves by their resulting evaluation, putting a table move first."""
    scored = []
    for index, move in enumerate(moves):
        _make_move(board, reserves, side, move)
        try:
            winner = check_winner(board, side)
            if winner == root_player:
                score = _MATE_SCORE - (ply + 1)
            elif winner != 0:
                score = -_MATE_SCORE + (ply + 1)
            elif ply + 1 >= constants.MAX_PLIES:
                score = 0.0
            else:
                score = _evaluate(board, reserves, root_player, lines)
        finally:
            _undo_move(board, reserves, side, move)

        is_preferred = move == preferred
        scored.append((is_preferred, score, index, move))
        if index & 7 == 7:
            _time_check(context, force=True)

    # Keep the helper's fixed ordering for exact ties.
    scored.sort(key=lambda item: (item[0], item[1] if maximizing else -item[1]), reverse=True)
    return [item[3] for item in scored]


def _alpha_beta(board, reserves, side, depth, alpha, beta, root_player, ply,
                lines, context, table):
    """Return a minimax score with alpha-beta pruning and a depth-aware TT."""
    context["nodes"] += 1
    _time_check(context)

    if ply >= constants.MAX_PLIES:
        return 0.0
    if depth <= 0:
        return _evaluate(board, reserves, root_player, lines)

    key = board.tobytes() + reserves.tobytes() + bytes((side, ply))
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
                           root_player, ply + 1, lines, context, table)

    maximizing = side == root_player
    ordered = _ordered_moves(board, reserves, side, moves, maximizing,
                             root_player, ply, lines, context, preferred)
    best_move = None
    if maximizing:
        best_score = -_INFINITY
        for move in ordered:
            _make_move(board, reserves, side, move)
            try:
                winner = check_winner(board, side)
                if winner == root_player:
                    score = _MATE_SCORE - (ply + 1)
                elif winner != 0:
                    score = -_MATE_SCORE + (ply + 1)
                elif ply + 1 >= constants.MAX_PLIES:
                    score = 0.0
                else:
                    score = _alpha_beta(board, reserves, 3 - side, depth - 1,
                                        alpha, beta, root_player, ply + 1,
                                        lines, context, table)
            finally:
                _undo_move(board, reserves, side, move)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break
    else:
        best_score = _INFINITY
        for move in ordered:
            _make_move(board, reserves, side, move)
            try:
                winner = check_winner(board, side)
                if winner == root_player:
                    score = _MATE_SCORE - (ply + 1)
                elif winner != 0:
                    score = -_MATE_SCORE + (ply + 1)
                elif ply + 1 >= constants.MAX_PLIES:
                    score = 0.0
                else:
                    score = _alpha_beta(board, reserves, 3 - side,
                                        depth - 1, alpha, beta, root_player,
                                        ply + 1, lines, context, table)
            finally:
                _undo_move(board, reserves, side, move)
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
    table[key] = (depth, best_score, bound, best_move)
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
        start = time.perf_counter()
        ply = 2 * self._turns_taken + player - 1
        self._turns_taken += 1
        lines = LINES[constants.WIN_LENGTH]
        budget = max(0.05, min(STEP_TIME_LIMIT - 0.20, STEP_TIME_LIMIT * 0.84))
        context = {"deadline": start + budget, "nodes": 0}
        table = {}

        owners = top_view(board)[0].tolist()
        moves = get_valid_moves(board, reserves, player)
        priorities = {m: _move_priority(m, board, owners, player) for m in moves}
        moves.sort(key=priorities.get, reverse=True)
        groups = {}
        fallback = moves[0]
        fallback_rank = None
        try:
            for move in moves:
                _time_check(context, force=True)
                _make_move(board, reserves, player, move)
                try:
                    winner = check_winner(board, player)
                    if winner == player:
                        return move
                    if winner == opponent:
                        continue
                    if ply + 1 >= constants.MAX_PLIES:
                        value = 0.0
                    elif _can_win_next(board, reserves, opponent, lines):
                        continue
                    else:
                        value = _evaluate(board, reserves, player, lines)
                finally:
                    _undo_move(board, reserves, player, move)
                priority = priorities[move]
                groups.setdefault(priority, []).append((value, move))
                rank = (priority, value)
                if fallback_rank is None or rank > fallback_rank:
                    fallback_rank, fallback = rank, move
        except TimeoutError:
            return fallback

        if not groups:
            # Every move loses at once or permits a winning reply. Prefer the
            # latter, so the opponent still has to find that reply.
            for move in moves:
                _make_move(board, reserves, player, move)
                try:
                    if check_winner(board, player) != opponent:
                        return move
                finally:
                    _undo_move(board, reserves, player, move)
            return fallback

        tiers = []
        for priority in sorted(groups, reverse=True):
            group = sorted(groups[priority], key=lambda item: item[0], reverse=True)
            tiers.append([move for _, move in group])

        # Depth one was scored above. Search the preferred safe tier first.
        # If every move in it is a forced loss, try the next tier at the same depth.
        best_move = fallback
        loss_threshold = -_MATE_SCORE + constants.MAX_PLIES
        for depth in range(2, constants.MAX_PLIES - ply + 1):
            best_losing_score = -_INFINITY
            try:
                for tier in tiers:
                    tier_best = tier[0]
                    alpha = -_INFINITY
                    for move in tier:
                        _time_check(context, force=True)
                        _make_move(board, reserves, player, move)
                        try:
                            score = _alpha_beta(board, reserves, opponent, depth - 1,
                                                alpha, _INFINITY, player, ply + 1,
                                                lines, context, table)
                        finally:
                            _undo_move(board, reserves, player, move)
                        if score > alpha:
                            alpha, tier_best = score, move
                    tier.remove(tier_best)
                    tier.insert(0, tier_best)
                    if alpha > best_losing_score:
                        best_losing_score, iteration_best = alpha, tier_best
                    if alpha > loss_threshold:
                        break
            except TimeoutError:
                break
            best_move = iteration_best
            if best_losing_score >= _MATE_SCORE - constants.MAX_PLIES:
                break
        return best_move
