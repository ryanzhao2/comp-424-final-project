"""Student agent: iterative-deepening alpha-beta search for Goblet Gobblers."""

import time
import random
import constants

from agents.agent import Agent
from constants import STEP_TIME_LIMIT
from helpers import LINES, get_valid_moves
from store import register_agent

_MATE_SCORE = 1_000_000
_MATE_THRESHOLD = _MATE_SCORE - 1000
_MAX_TACTICAL_EXTENSIONS = 2
_MAX_TABLE_SIZE = 200_000
_TT_REPLACEMENT_SAMPLE = 16
_TT_AGE_PENALTY = 4
_INFINITY = 2_000_000
_ASPIRATION_WINDOW = 64.0  # evaluation points around the previous completed score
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
    zobrist_turn = rng.getrandbits(64)
    return zobrist_board, zobrist_reserves, zobrist_turn


def _next_hash(board_hash, reserves, side, move, zobrist_board, zobrist_reserves, zobrist_turn):
    """Update hash for every move type."""
    src, dest, size = move
    dest_row, dest_col = dest

    next_hash = board_hash ^ zobrist_board[dest_row][dest_col][size][side] ^ zobrist_turn

    if src is None:
        old_count = reserves[side][size]
        next_hash ^= zobrist_reserves[side][size][old_count]
        next_hash ^= zobrist_reserves[side][size][old_count - 1]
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


def _probe_table(table, board_hash, depth, alpha, beta, ply, extension_used,
                 context):
    """Look up a cached position; returns (hit, score, alpha, beta, preferred_move)."""
    context["tt_probes"] += 1
    # The ply matters because the 100-ply draw cap changes a position's value near game end.
    table_key = (board_hash, ply, extension_used)
    entry = table.get(table_key)
    if entry is None:
        return False, 0.0, alpha, beta, None

    context["tt_hits"] += 1
    entry_depth, entry_score, entry_bound, preferred, entry_generation = entry
    generation = context["tt_generation"]
    if entry_generation != generation:
        # Dict insertion order doubles as an inexpensive least-recently-used order.
        del table[table_key]
        entry_generation = generation
        table[table_key] = (
            entry_depth, entry_score, entry_bound, preferred, entry_generation
        )

    if entry_score > _MATE_THRESHOLD:
        entry_score -= ply
    elif entry_score < -_MATE_THRESHOLD:
        entry_score += ply

    if entry_depth >= depth:
        if entry_bound == _EXACT:
            context["tt_cutoffs"] += 1
            return True, entry_score, alpha, beta, preferred
        if entry_bound == _LOWER:
            alpha = max(alpha, entry_score)
        else:
            beta = min(beta, entry_score)
        if alpha >= beta:
            context["tt_cutoffs"] += 1
            return True, entry_score, alpha, beta, preferred

    return False, 0.0, alpha, beta, preferred


def _tt_retention_score(entry, generation):
    """Prefer deeper, exact, recent entries when choosing a replacement victim."""
    depth, _, bound, preferred, entry_generation = entry
    age = max(0, generation - entry_generation)
    return (
        8 * depth + (6 if bound == _EXACT else 0)
        + (2 if preferred else 0) - _TT_AGE_PENALTY * age
    )


def _find_tt_victim(table, generation):
    """Return the least valuable key among the oldest sampled table entries."""
    victim_key = None
    victim_score = None
    for index, (key, entry) in enumerate(table.items()):
        if index >= _TT_REPLACEMENT_SAMPLE:
            break
        score = _tt_retention_score(entry, generation)
        if victim_score is None or score < victim_score:
            victim_key, victim_score = key, score
    return victim_key, victim_score


def _store_in_table(table, board_hash, depth, best_score,
                    alpha_original, beta_original, best_move, ply,
                    extension_used, context):
    """Save a position separately for each ply and remaining extension allowance."""
    # A repeated board at a later ply has fewer moves before the mandatory draw.
    table_key = (board_hash, ply, extension_used)
    generation = context["tt_generation"]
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

    previous = table.get(table_key)
    if previous is not None:
        old_depth, _, old_bound, _, _ = previous
        if depth < old_depth:
            return
        if depth == old_depth and bound != _EXACT and old_bound == _EXACT:
            return
    elif len(table) >= _MAX_TABLE_SIZE:
        victim_key, victim_score = _find_tt_victim(table, generation)
        candidate = (depth, score_to_store, bound, best_move, generation)
        if victim_key is None or _tt_retention_score(candidate, generation) <= victim_score:
            context["tt_rejections"] += 1
            return
        del table[victim_key]
        context["tt_evictions"] += 1

    table[table_key] = (depth, score_to_store, bound, best_move, generation)
    context["tt_stores"] += 1


def _build_cell_bits(board_size):
    """Return the bit assigned to each board cell."""
    return tuple(
        tuple(1 << (row * board_size + col) for col in range(board_size))
        for row in range(board_size)
    )


def _build_line_masks(lines, cell_bits):
    """Convert each winning line into a mask of its board cells."""
    return tuple(
        sum(cell_bits[row][col] for row, col in line)
        for line in lines
    )


def _build_owner_masks(top_owner, cell_bits):
    """Build one mask per player from the board's current visible top pieces."""
    masks = [0, 0, 0]
    for row, owners in enumerate(top_owner):
        for col, owner in enumerate(owners):
            if owner in (1, 2):
                masks[owner] |= cell_bits[row][col]
    return masks


def _check_winner(owner_masks, last_mover, line_masks):
    """Return the winner using the current top-piece masks, checking reveals first."""
    other = 3 - last_mover
    for line_mask in line_masks:
        if (owner_masks[other] & line_mask) == line_mask:
            return other

    for line_mask in line_masks:
        if (owner_masks[last_mover] & line_mask) == line_mask:
            return last_mover

    return 0


def _get_valid_moves(top_owner, top_size, reserves, side, board_size, num_sizes,
                     allow_moves, obstacle):
    """Pure-Python equivalent of helpers.get_valid_moves returning (src, dest, size)."""
    moves = []
    res = reserves[side]
    for size in range(num_sizes):
        if res[size] > 0:
            for r in range(board_size):
                row_owner = top_owner[r]
                row_size = top_size[r]
                for c in range(board_size):
                    if row_owner[c] != obstacle and row_size[c] < size:
                        moves.append((None, (r, c), size))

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


def _has_any_legal_move(top_owner, top_size, reserves, side, board_size,
                        num_sizes, allow_moves, obstacle):
    """Return whether `side` has a legal move, stopping at the first one."""
    side_reserves = reserves[side]
    for size in range(num_sizes):
        if side_reserves[size] == 0:
            continue
        for row in range(board_size):
            for col in range(board_size):
                if (top_owner[row][col] != obstacle
                        and top_size[row][col] < size):
                    return True

    if not allow_moves:
        return False

    for src_row in range(board_size):
        for src_col in range(board_size):
            if top_owner[src_row][src_col] != side:
                continue
            piece_size = top_size[src_row][src_col]
            for dest_row in range(board_size):
                for dest_col in range(board_size):
                    if (dest_row != src_row or dest_col != src_col):
                        if (top_owner[dest_row][dest_col] != obstacle
                                and top_size[dest_row][dest_col] < piece_size):
                            return True
    return False


def _find_immediate_win(stacks, top_owner, top_size, reserves, side, lines,
                        context, candidate_targets=None):
    """Find a legal move that completes a line for `side`, if one exists."""
    board_size = context["board_size"]
    num_sizes = context["num_sizes"]
    allow_moves = context["allow_moves"]

    if candidate_targets is None:
        candidate_targets = _immediate_threat_targets(
            top_owner, top_size, reserves, side, context
        )

    if not candidate_targets:
        return None

    targets = sorted(candidate_targets)
    candidates = []
    side_reserves = reserves[side]
    for row, col in targets:
        target_size = top_size[row][col]
        for size in range(target_size + 1, num_sizes):
            if side_reserves[size] > 0:
                candidates.append((None, (row, col), size))

    if allow_moves:
        for src_row in range(board_size):
            for src_col in range(board_size):
                if top_owner[src_row][src_col] != side:
                    continue
                size = top_size[src_row][src_col]
                for row, col in targets:
                    if ((src_row != row or src_col != col)
                            and top_size[row][col] < size):
                        candidates.append(((src_row, src_col), (row, col), size))

    for index, move in enumerate(candidates):
        if index & 7 == 7:
            _time_check(context, force=True)
        undo_info = _make_move(
            stacks, top_owner, top_size, reserves, side, move,
            context["owner_masks"], context["cell_bits"]
        )
        try:
            if _check_winner(
                context["owner_masks"], side, context["line_masks"]
            ) == side:
                return move
        finally:
            _undo_move(
                stacks, top_owner, top_size, reserves, side, move, undo_info,
                context["owner_masks"], context["cell_bits"]
            )
    return None


def _immediate_threat_targets(top_owner, top_size, reserves, side, context):
    """Return legal one-move line targets using owner and line bitmasks."""
    num_sizes = context["num_sizes"]
    max_available_size = -1
    for size in range(num_sizes - 1, -1, -1):
        if reserves[side][size] > 0:
            max_available_size = size
            break

    if context["allow_moves"] and max_available_size < num_sizes - 1:
        for row in range(context["board_size"]):
            for col in range(context["board_size"]):
                if (top_owner[row][col] == side
                        and top_size[row][col] > max_available_size):
                    max_available_size = top_size[row][col]
                    if max_available_size == num_sizes - 1:
                        break
            if max_available_size == num_sizes - 1:
                break
    if max_available_size < 0:
        return ()

    own_mask = context["owner_masks"][side]
    targets = set()
    for line_mask in context["line_masks"]:
        missing = line_mask & ~own_mask
        if missing and not (missing & (missing - 1)):
            cell_index = missing.bit_length() - 1
            row, col = divmod(cell_index, context["board_size"])
            if top_size[row][col] < max_available_size:
                targets.add((row, col))
    return tuple(targets)


def _potential_line_targets(top_owner, side, context):
    """Return cells that complete an opponent line, ignoring whether a piece can reach them."""
    own_mask = context["owner_masks"][side]
    targets = set()
    for line_mask in context["line_masks"]:
        missing = line_mask & ~own_mask
        if missing and not (missing & (missing - 1)):
            cell_index = missing.bit_length() - 1
            targets.add(divmod(cell_index, context["board_size"]))
    return targets


def _find_immediate_win_targets(stacks, top_owner, top_size, reserves, side,
                                context, candidate_targets, max_targets=2):
    """Return up to `max_targets` distinct cells with a verified immediate win."""
    board_size = context["board_size"]
    num_sizes = context["num_sizes"]
    winning_targets = []
    candidate_index = 0

    for row, col in sorted(candidate_targets):
        target_size = top_size[row][col]
        candidates = [
            (None, (row, col), size)
            for size in range(target_size + 1, num_sizes)
            if reserves[side][size] > 0
        ]
        if context["allow_moves"]:
            for src_row in range(board_size):
                for src_col in range(board_size):
                    if top_owner[src_row][src_col] != side:
                        continue
                    size = top_size[src_row][src_col]
                    if size > target_size:
                        candidates.append(((src_row, src_col), (row, col), size))

        for move in candidates:
            if candidate_index & 7 == 7:
                _time_check(context, force=True)
            candidate_index += 1
            undo_info = _make_move(
                stacks, top_owner, top_size, reserves, side, move,
                context["owner_masks"], context["cell_bits"]
            )
            try:
                if _check_winner(
                    context["owner_masks"], side, context["line_masks"]
                ) == side:
                    winning_targets.append((row, col))
                    break
            finally:
                _undo_move(
                    stacks, top_owner, top_size, reserves, side, move, undo_info,
                    context["owner_masks"], context["cell_bits"]
                )

        if len(winning_targets) >= max_targets:
            break

    return tuple(winning_targets)


def _partition_defenses(stacks, top_owner, top_size, reserves, side, moves,
                        ply, lines, context, groups=None,
                        existing_opponent_threat=True):
    """Group moves by whether they stop an opponent's current one-move win."""
    if groups is None:
        groups = {
            "forks": [], "threats": [], "safe": [],
            "threatened": [], "revealing": [],
        }
    opponent_potential_targets = set()
    opponent_revealing_sources = set()
    if not existing_opponent_threat:
        opponent_potential_targets = _potential_line_targets(
            top_owner, 3 - side, context
        )
        # A source may uncover an opponent piece and create a threat at another cell.
        # Precompute these once: many legal moves can share the same source square.
        for row in range(context["board_size"]):
            for col in range(context["board_size"]):
                if top_owner[row][col] != side:
                    continue
                for under_size in range(top_size[row][col] - 1, -1, -1):
                    under_owner = stacks[row][col][under_size]
                    if under_owner != 0:
                        if under_owner == 3 - side:
                            opponent_revealing_sources.add((row, col))
                        break

    for index, move in enumerate(moves):
        if index & 7 == 7:
            _time_check(context, force=True)
        undo_info = _make_move(
            stacks, top_owner, top_size, reserves, side, move,
            context["owner_masks"], context["cell_bits"]
        )
        try:
            winner = _check_winner(
                context["owner_masks"], side, context["line_masks"]
            )
            if winner == 3 - side:
                groups["revealing"].append(move)
            elif winner == side or ply + 1 >= context["max_plies"]:
                groups["safe"].append(move)
            else:
                src = move[0]
                must_check = (
                    existing_opponent_threat
                    or (src is not None and (
                        src in opponent_potential_targets
                        or src in opponent_revealing_sources
                    ))
                )

                candidate_targets = (
                    _immediate_threat_targets(
                        top_owner, top_size, reserves, 3 - side, context
                    )
                    if must_check else ()
                )
                opponent_threat = (
                    bool(candidate_targets)
                    and _find_immediate_win(
                        stacks, top_owner, top_size, reserves, 3 - side,
                        lines, context, candidate_targets
                    ) is not None
                )
                if opponent_threat:
                    groups["threatened"].append(move)
                else:
                    groups["safe"].append(move)
                    own_targets = _immediate_threat_targets(
                        top_owner, top_size, reserves, side, context
                    )
                    if own_targets:
                        winning_targets = _find_immediate_win_targets(
                            stacks, top_owner, top_size, reserves, side,
                            context, own_targets
                        )
                        if len(winning_targets) >= 2:
                            groups["forks"].append(move)
                        elif winning_targets:
                            groups["threats"].append(move)
        finally:
            _undo_move(
                stacks, top_owner, top_size, reserves, side, move, undo_info,
                context["owner_masks"], context["cell_bits"]
            )
    return groups


def _order_defense_groups(groups, moves, priority=None):
    """Order verified forks and threats within the tactically safe choices."""
    remaining = set(moves)
    ordered = []
    for group_name in ("forks", "threats", "safe", "threatened", "revealing"):
        group = [move for move in groups[group_name] if move in remaining]
        if priority is not None:
            group.sort(key=priority, reverse=True)
        ordered.extend(group)
        remaining.difference_update(group)
    return ordered


def _move_priority(stacks, top_owner, top_size, side, move, ply, preferred, context):
    if move == preferred:
        return 10_000_000

    src, dest, size = move
    dest_row, dest_col = dest
    dest_owner = top_owner[dest_row][dest_col]
    dest_size = top_size[dest_row][dest_col]
    opponent = 3 - side
    score = 0

    if dest_owner == opponent:
        score += 50_000 + dest_size * 5_000

    killers = context["killers"][ply]
    if move == killers[0]:
        score += 30_000
    elif move == killers[1]:
        score += 20_000

    score += context["history"][side - 1].get(move, 0)
    score += int(context["square_weights"][dest_row][dest_col] * 50) + size * 30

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


def _make_move(stacks, top_owner, top_size, reserves, player, move,
               owner_masks=None, cell_bits=None):
    """Apply a legal move and update the visible-owner masks when supplied."""
    src, dest, size = move
    dr, dc = dest
    prev_dest_owner = top_owner[dr][dc]
    prev_dest_size = top_size[dr][dc]

    if owner_masks is not None:
        dest_bit = cell_bits[dr][dc]
        if prev_dest_owner in (1, 2):
            owner_masks[prev_dest_owner] &= ~dest_bit
        owner_masks[player] |= dest_bit

    stacks[dr][dc][size] = player
    top_owner[dr][dc] = player
    top_size[dr][dc] = size

    if src is None:
        reserves[player][size] -= 1
    else:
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
        if owner_masks is not None:
            src_bit = cell_bits[sr][sc]
            owner_masks[player] &= ~src_bit
            if new_owner in (1, 2):
                owner_masks[new_owner] |= src_bit
        top_owner[sr][sc] = new_owner
        top_size[sr][sc] = new_size

    return prev_dest_owner, prev_dest_size


def _undo_move(stacks, top_owner, top_size, reserves, player, move, undo_info,
               owner_masks=None, cell_bits=None):
    """Undo a move, restoring the visible-owner masks when supplied."""
    src, dest, size = move
    prev_dest_owner, prev_dest_size = undo_info
    dr, dc = dest

    if owner_masks is not None:
        dest_bit = cell_bits[dr][dc]
        owner_masks[player] &= ~dest_bit
        if prev_dest_owner in (1, 2):
            owner_masks[prev_dest_owner] |= dest_bit
        if src is not None:
            sr, sc = src
            src_bit = cell_bits[sr][sc]
            src_owner = top_owner[sr][sc]
            if src_owner in (1, 2):
                owner_masks[src_owner] &= ~src_bit
            owner_masks[player] |= src_bit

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
    my_board_large = 0
    opp_board_large = 0
    my_board_med = 0
    opp_board_med = 0
    my_board_total = 0
    opp_board_total = 0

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

    if side_to_move == perspective:
        score += 0.40 + (25.0 if my_has_threat else 0.0)
    else:
        score -= 0.40 + (25.0 if opp_has_threat else 0.0)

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
    undo_info = _make_move(
        stacks, top_owner, top_size, reserves, side, move,
        context["owner_masks"], context["cell_bits"]
    )
    try:
        winner = _check_winner(
            context["owner_masks"], side, context["line_masks"]
        )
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
        _undo_move(
            stacks, top_owner, top_size, reserves, side, move, undo_info,
            context["owner_masks"], context["cell_bits"]
        )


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
        has_move = _has_any_legal_move(
            top_owner, top_size, reserves, side,
            context["board_size"], context["num_sizes"],
            context["allow_moves"], context["obstacle"]
        )
        if not has_move:
            if context["allow_moves"]:
                return (
                    -_MATE_SCORE + ply
                    if side == root_player else _MATE_SCORE - ply
                )
            if not _has_any_legal_move(
                top_owner, top_size, reserves, 3 - side,
                context["board_size"], context["num_sizes"], False,
                context["obstacle"]
            ):
                return 0.0
            if ply + 1 >= context["max_plies"]:
                return 0.0
            return _alpha_beta(
                stacks, top_owner, top_size, reserves, 3 - side, depth - 1,
                alpha, beta, root_player, ply + 1, lines, context, table,
                board_hash ^ zobrist[2], zobrist, ext
            )

        own_targets = _immediate_threat_targets(
            top_owner, top_size, reserves, side, context
        )
        if own_targets and _find_immediate_win(
            stacks, top_owner, top_size, reserves, side, lines, context,
            own_targets
        ) is not None:
            return (_MATE_SCORE - (ply + 1) if side == root_player
                    else -_MATE_SCORE + (ply + 1))

        opponent_targets = ()
        if ext < _MAX_TACTICAL_EXTENSIONS:
            opponent_targets = _immediate_threat_targets(
                top_owner, top_size, reserves, 3 - side, context
            )
        if opponent_targets and _find_immediate_win(
            stacks, top_owner, top_size, reserves, 3 - side, lines, context,
            opponent_targets
        ) is not None:
            depth = 1
            ext += 1
        else:
            return _evaluate(stacks, top_owner, top_size, reserves, root_player,
                             side, lines, context["square_weights"])

    alpha_original, beta_original = alpha, beta

    hit, cached_score, alpha, beta, preferred = _probe_table(
        table, board_hash, depth, alpha, beta, ply, ext, context
    )
    if hit:
        return cached_score

    moves = _get_valid_moves(
        top_owner, top_size, reserves, side,
        context["board_size"], context["num_sizes"],
        context["allow_moves"], context["obstacle"]
    )
    if not moves:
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

    defense_groups = None
    winning_targets = _immediate_threat_targets(
        top_owner, top_size, reserves, side, context
    )
    if winning_targets:
        winning_move = _find_immediate_win(
            stacks, top_owner, top_size, reserves, side, lines, context,
            winning_targets
        )
        if winning_move is not None:
            return (_MATE_SCORE - (ply + 1) if side == root_player
                    else -_MATE_SCORE + (ply + 1))

    if depth <= 2:
        opponent_targets = _immediate_threat_targets(
            top_owner, top_size, reserves, 3 - side, context
        )
        if opponent_targets and _find_immediate_win(
            stacks, top_owner, top_size, reserves, 3 - side, lines, context,
            opponent_targets
        ) is not None:
            defense_groups = _partition_defenses(
                stacks, top_owner, top_size, reserves, side, moves, ply,
                lines, context
            )

    maximizing = side == root_player
    best_move = None
    best_score = -_INFINITY if maximizing else _INFINITY

    preferred_group = None
    if defense_groups is not None:
        preferred_group = next((group_name for group_name in (
            "forks", "threats", "safe", "threatened", "revealing"
        ) if defense_groups[group_name]), None)
    preferred_can_leapfrog = (
        defense_groups is None
        or (preferred_group is not None
            and preferred in defense_groups[preferred_group])
    )
    if preferred is not None and preferred in moves and preferred_can_leapfrog:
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
                            alpha_original, beta_original, best_move, ply, ext,
                            context)
            return best_score
        moves = [move for move in moves if move != preferred]

    if defense_groups is not None:
        ordered = _order_defense_groups(
            defense_groups, moves,
            priority=lambda move: _move_priority(
                stacks, top_owner, top_size, side, move, ply, preferred, context
            ),
        )
    else:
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
                    alpha_original, beta_original, best_move, ply, ext,
                    context)
    return best_score


def _search_root_iteration(stacks, top_owner, top_size, reserves, root_player,
                           opponent, ordered_moves, depth, alpha, beta, ply,
                           lines, context, table, root_hash, zobrist):
    """Search one root iteration within the supplied alpha-beta window."""
    best_score = -_INFINITY
    best_move = ordered_moves[0]
    for move in ordered_moves:
        _time_check(context, force=True)
        next_hash = _next_hash(root_hash, reserves, root_player, move, *zobrist)
        undo_info = _make_move(
            stacks, top_owner, top_size, reserves, root_player, move,
            context["owner_masks"], context["cell_bits"]
        )
        try:
            winner = _check_winner(
                context["owner_masks"], root_player, context["line_masks"]
            )
            if winner == root_player:
                score = _MATE_SCORE - (ply + 1)
            elif winner != 0:
                score = -_MATE_SCORE + (ply + 1)
            elif ply + 1 >= context["max_plies"]:
                score = 0.0
            else:
                score = _alpha_beta(
                    stacks, top_owner, top_size, reserves, opponent,
                    depth - 1, alpha, beta, root_player, ply + 1, lines,
                    context, table, next_hash, zobrist
                )
        finally:
            _undo_move(
                stacks, top_owner, top_size, reserves, root_player,
                move, undo_info, context["owner_masks"], context["cell_bits"]
            )

        if score > best_score:
            best_score, best_move = score, move
        alpha = max(alpha, best_score)
        if alpha >= beta:
            break
    return best_score, best_move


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
        self._cell_bits = None
        self._line_masks = None
        self._square_weights = None
        self._killers = [[None, None] for _ in range(constants.MAX_PLIES + 4)]
        self._history = [{}, {}]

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
        self._cell_bits = _build_cell_bits(board_size)
        self._line_masks = _build_line_masks(self._active_lines, self._cell_bits)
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
        # The referee skips a turn only when placements are the sole action. A skipped player
        # cannot become able to place later: placements only increase cell top sizes and reduce
        # reserves. Thus every invocation of this agent is exactly two plies after its prior one.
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
        owner_masks = _build_owner_masks(top_owner, self._cell_bits)
        root_hash = _compute_board_hash(stacks, res_py, player, *self._zobrist)

        lines = self._active_lines
        budget = max(0.05, min(STEP_TIME_LIMIT - 0.20, STEP_TIME_LIMIT * 0.84))
        context = {
            "deadline": start + budget,
            "nodes": 0,
            "tt_probes": 0,
            "tt_hits": 0,
            "tt_cutoffs": 0,
            "tt_stores": 0,
            "tt_clears": 0,
            "tt_evictions": 0,
            "tt_rejections": 0,
            "tt_generation": self._turns_taken,
            "owner_masks": owner_masks,
            "cell_bits": self._cell_bits,
            "line_masks": self._line_masks,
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

        static_root = sorted(
            moves,
            key=lambda move: _move_priority(
                stacks, top_owner, top_size, player, move, ply, None, context
            ),
            reverse=True,
        )
        fallback = static_root[0]
        try:
            winning_move = None
            winning_targets = _immediate_threat_targets(
                top_owner, top_size, res_py, player, context
            )
            if winning_targets:
                winning_move = _find_immediate_win(
                    stacks, top_owner, top_size, res_py, player, lines, context,
                    winning_targets
                )
            if winning_move is not None:
                return move_map[winning_move]

            existing_threat_targets = _immediate_threat_targets(
                top_owner, top_size, res_py, opponent, context
            )
            existing_opponent_threat = (
                bool(existing_threat_targets)
                and _find_immediate_win(
                    stacks, top_owner, top_size, res_py, opponent, lines,
                    context, existing_threat_targets
                ) is not None
            )
            groups = {
                "forks": [], "threats": [], "safe": [],
                "threatened": [], "revealing": [],
            }
            try:
                groups = _partition_defenses(
                    stacks, top_owner, top_size, res_py, player, static_root,
                    ply, lines, context, groups,
                    existing_opponent_threat=existing_opponent_threat
                )
            except TimeoutError:
                # Partial classification cannot prove that an unchecked move is unsafe.
                known_safe = (
                    groups["forks"] or groups["threats"] or groups["safe"]
                )
                if known_safe:
                    fallback = known_safe[0]
                return move_map[fallback]
        except TimeoutError:
            return move_map[fallback]

        ordered_root = _order_defense_groups(groups, static_root)
        if ordered_root:
            fallback = ordered_root[0]
        best_move = fallback

        completed_depth = 1
        previous_score = None
        aspiration_researches = 0
        depth = 2
        while depth <= constants.MAX_PLIES - ply:
            try:
                window = _ASPIRATION_WINDOW
                if depth == 2 or previous_score is None:
                    search_alpha, search_beta = -_INFINITY, _INFINITY
                else:
                    search_alpha = max(-_INFINITY, previous_score - window)
                    search_beta = min(_INFINITY, previous_score + window)

                while True:
                    _time_check(context, force=True)
                    iteration_score, iteration_best = _search_root_iteration(
                        stacks, top_owner, top_size, res_py, player, opponent,
                        ordered_root, depth, search_alpha, search_beta, ply,
                        lines, context, table, root_hash, self._zobrist
                    )
                    failed_low = (iteration_score <= search_alpha
                                  and search_alpha > -_INFINITY)
                    failed_high = (iteration_score >= search_beta
                                   and search_beta < _INFINITY)
                    if not (failed_low or failed_high):
                        break

                    aspiration_researches += 1
                    window = min(_INFINITY, window * 2.0)
                    search_alpha = max(-_INFINITY, previous_score - window)
                    search_beta = min(_INFINITY, previous_score + window)
            except TimeoutError:
                break

            best_move = iteration_best
            previous_score = iteration_score
            completed_depth = depth
            ordered_root.remove(best_move)
            ordered_root.insert(0, best_move)
            if iteration_score >= _MATE_SCORE - constants.MAX_PLIES:
                break
            depth += 1

        return move_map[best_move]
