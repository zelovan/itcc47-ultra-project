import heapq
from collections import deque
from src.api import Position, WorldAction, WorldActionType as Act

MOVES = (
    (Act.MOVE_NORTH, -1, 0),
    (Act.MOVE_SOUTH, 1, 0),
    (Act.MOVE_WEST, 0, -1),
    (Act.MOVE_EAST, 0, 1),
)
STATE_BUDGET = 400000


class Planner:
    uses_time = False

    def __init__(self, snapshot):
        self.snap = snapshot
        level = snapshot.level
        self.allowed = set(snapshot.allowed_actions)
        self.rate = snapshot.deduction_rate
        self.base = snapshot.base_points
        self.baseline = snapshot.baseline_cost
        self.cutoff = snapshot.zero_score_excess
        self.max_cost = self.baseline + self.cutoff - 1
        self.start_turn = snapshot.turn
        if snapshot.deadline_turn:
            self.turn_limit = min(snapshot.max_turns, snapshot.deadline_turn)
        else:
            self.turn_limit = snapshot.max_turns
        self.time_in_key = self.uses_time or (self.turn_limit - self.start_turn < self.max_cost)
        self.exit_cell = (level.exit.row, level.exit.column)
        self.artifacts = sorted(level.artifacts, key=lambda a: a.artifact_id)
        self.art_bit = {a.artifact_id: 1 << i for i, a in enumerate(self.artifacts)}
        self.art_at = {}
        for a in self.artifacts:
            self.art_at.setdefault((a.position.row, a.position.column), []).append(a)
        patrol_ids = {p.enemy_id for p in level.patrols}
        self.statics = sorted(
            (e for e in level.enemies if e.enemy_id not in patrol_ids),
            key=lambda e: e.enemy_id,
        )
        self.en_bit = {e.enemy_id: 1 << i for i, e in enumerate(self.statics)}
        self.value_of_bit = {self.art_bit[a.artifact_id]: a.value for a in self.artifacts}

    def patrol_cells(self, turn):
        return set()

    def can_wait(self):
        return False

    def key_turn(self, used):
        return self.start_turn + used if self.time_in_key else 0

    def worth(self, mask):
        return sum(v for bit, v in self.value_of_bit.items() if mask & bit)

    def mask_of(self, ids, bits):
        return sum(bits[i] for i in ids if i in bits)

    def final_score(self, mask, total_cost):
        excess = max(0, total_cost - self.baseline)
        if excess >= self.cutoff:
            return None
        return self.base + self.worth(mask) - self.rate * excess

    def options(self, state, now):
        _, r, c, collected, defeated = state
        blocked = self.patrol_cells(now) | {
            (e.position.row, e.position.column)
            for e in self.statics
            if not defeated & self.en_bit[e.enemy_id]
        }
        after = self.patrol_cells(now + 1)
        result = []
        for act, dr, dc in MOVES:
            dest = (r + dr, c + dc)
            if (
                act in self.allowed
                and self.snap.terrain.is_traversable(Position(*dest))
                and dest not in blocked
                and dest not in after
            ):
                result.append((WorldAction(act), dest, collected, defeated, 0))
        if (r, c) in after:
            return result
        if Act.COLLECT in self.allowed:
            for a in self.art_at.get((r, c), []):
                bit = self.art_bit[a.artifact_id]
                if not collected & bit:
                    result.append((
                        WorldAction(Act.COLLECT, target_id=a.artifact_id),
                        (r, c),
                        collected | bit,
                        defeated,
                        0,
                    ))
        if Act.ENGAGE in self.allowed:
            for e in self.statics:
                bit = self.en_bit[e.enemy_id]
                touching = abs(e.position.row - r) + abs(e.position.column - c) == 1
                if touching and not defeated & bit:
                    result.append((
                        WorldAction(Act.ENGAGE, target_id=e.enemy_id),
                        (r, c),
                        collected,
                        defeated | bit,
                        e.encounter_penalty,
                    ))
        if self.can_wait() and Act.WAIT in self.allowed:
            result.append((WorldAction.wait(), (r, c), collected, defeated, 0))
        return result

    def plan(self):
        snap = self.snap
        first = (
            self.key_turn(0),
            snap.agent_position.row,
            snap.agent_position.column,
            self.mask_of(snap.collected_artifact_ids, self.art_bit),
            self.mask_of(snap.defeated_enemy_ids, self.en_bit),
        )
        best_cost = {first: 0}
        came_from = {}
        heap = [(0, 0, first)]
        all_value = sum(self.value_of_bit.values())
        best_score, best_end = None, None
        expanded = 0
        while heap and expanded < STATE_BUDGET:
            cost, used, state = heapq.heappop(heap)
            if best_cost[state] < cost:
                continue
            if best_score is not None:
                excess = max(0, cost + 1 - self.baseline)
                if self.base + all_value - self.rate * excess <= best_score:
                    break
            expanded += 1
            now = self.start_turn + used
            if now + 1 > self.turn_limit:
                continue
            _, r, c, collected, defeated = state
            if (r, c) == self.exit_cell and Act.EXIT in self.allowed:
                score = self.final_score(collected, cost + 1)
                if score is not None and (best_score is None or score > best_score):
                    best_score, best_end = score, state
            for action, (nr, nc), new_col, new_def, penalty in self.options(state, now):
                new_cost = cost + 1 + penalty
                if new_cost + 1 > self.max_cost:
                    continue
                nxt = (self.key_turn(used + 1), nr, nc, new_col, new_def)
                if nxt not in best_cost or new_cost < best_cost[nxt]:
                    best_cost[nxt] = new_cost
                    came_from[nxt] = (state, action)
                    heapq.heappush(heap, (new_cost, used + 1, nxt))
        if best_end is None:
            return None
        steps, node = [WorldAction(Act.EXIT)], best_end
        while node in came_from:
            node, action = came_from[node]
            steps.append(action)
        steps.reverse()
        return self.attach_keys(steps)

    def attach_keys(self, steps):
        snap = self.snap
        row, column = snap.agent_position.row, snap.agent_position.column
        collected = set(snap.collected_artifact_ids)
        defeated = set(snap.defeated_enemy_ids)
        moves = {act: (dr, dc) for act, dr, dc in MOVES}
        keyed = []
        for i, action in enumerate(steps):
            key = (snap.turn + i, row, column, tuple(sorted(collected)), tuple(sorted(defeated)))
            keyed.append((key, action))
            if action.action_type in moves:
                row += moves[action.action_type][0]
                column += moves[action.action_type][1]
            elif action.action_type is Act.COLLECT:
                collected.add(action.target_id)
            elif action.action_type is Act.ENGAGE:
                defeated.add(action.target_id)
        return keyed


class StaticPlanner(Planner):
    pass


class PatrolPlanner(Planner):
    uses_time = True

    def __init__(self, snapshot):
        super().__init__(snapshot)
        observed = {o.enemy_id: o for o in snapshot.enemy_observations}
        self.patrols = list(snapshot.level.patrols)
        self.phase_now = {}
        for p in self.patrols:
            o = observed.get(p.enemy_id)
            if o is not None and o.phase is not None:
                self.phase_now[p.enemy_id] = o.phase
            else:
                self.phase_now[p.enemy_id] = p.initial_phase

    def patrol_cells(self, turn):
        cells = set()
        for p in self.patrols:
            spot = p.positions[(self.phase_now[p.enemy_id] + turn - self.start_turn) % p.period]
            cells.add((spot.row, spot.column))
        return cells

    def can_wait(self):
        return True


def choose_planner(snapshot):
    if snapshot.level.patrols:
        return PatrolPlanner(snapshot)
    return StaticPlanner(snapshot)


def fallback_action(snap):
    here = (snap.agent_position.row, snap.agent_position.column)
    goal = (snap.level.exit.row, snap.level.exit.column)
    if here == goal:
        return WorldAction(Act.EXIT)
    patrol_ids = {p.enemy_id for p in snap.level.patrols}
    blockers = {
        (o.position.row, o.position.column): o.enemy_id
        for o in snap.enemy_observations
        if o.position is not None
    }
    came_from, queue = {here: None}, deque([here])
    while queue and goal not in came_from:
        cur = queue.popleft()
        for act, dr, dc in MOVES:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt not in came_from and snap.is_traversable(Position(*nxt)):
                came_from[nxt] = (cur, act)
                queue.append(nxt)
    if goal not in came_from:
        return WorldAction.wait()
    step = goal
    while came_from[step][0] != here:
        step = came_from[step][0]
    if step in blockers:
        if blockers[step] in patrol_ids:
            return WorldAction.wait()
        return WorldAction(Act.ENGAGE, target_id=blockers[step])
    return WorldAction(came_from[step][1])


class AgentController:
    def __init__(self) -> None:
        self._plan = []

    @staticmethod
    def snapshot_key(s):
        p = s.agent_position
        return (
            s.turn,
            p.row,
            p.column,
            tuple(sorted(s.collected_artifact_ids)),
            tuple(sorted(s.defeated_enemy_ids)),
        )

    def choose_action(self, state, agent_id) -> WorldAction:
        key = self.snapshot_key(state)
        if not self._plan or self._plan[0][0] != key:
            self._plan = choose_planner(state).plan() or []
        if self._plan and self._plan[0][0] == key:
            return self._plan.pop(0)[1]
        return fallback_action(state)
