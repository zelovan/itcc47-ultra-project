import random
from collections import deque
from src.api import GenerationFailure, LevelDefinition, LevelSpecification, Position, Terrain, TerrainGeneratorContract, TerrainTopology, to_artifact_definition, to_character_definition, to_enemy_definition
from src.student.artifact import Artifact
from src.student.character import Character
from src.student.enemy import Enemy
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

class EndpointRule:

    def allows(self, graph, tile):
        return True

class LeafEndpointRule(EndpointRule):

    def allows(self, graph, tile):
        return len(graph[tile]) == 1

def make_graph(terrain):
    floor = {(r, c) for r, row in enumerate(terrain.terrain_rows) for c, ch in enumerate(row) if ch == '.'}
    return {t: [(t[0] + dr, t[1] + dc) for dr, dc in DIRECTIONS if (t[0] + dr, t[1] + dc) in floor] for t in floor}

def bfs(graph, source):
    distance, parent, queue = ({source: 0}, {source: None}, deque([source]))
    while queue:
        here = queue.popleft()
        for nxt in graph[here]:
            if nxt not in distance:
                distance[nxt] = distance[here] + 1
                parent[nxt] = here
                queue.append(nxt)
    return (distance, parent)

def can_reach(graph, source, target, banned_edge):
    seen, todo = ({source}, [source])
    while todo:
        here = todo.pop()
        if here == target:
            return True
        for nxt in graph[here]:
            if {here, nxt} != banned_edge and nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return False

def has_second_route(graph, parent, start, exit_tile):
    node = exit_tile
    while parent[node] is not None:
        if can_reach(graph, start, exit_tile, {node, parent[node]}):
            return True
        node = parent[node]
    return False

class EntityPlacer:

    def __init__(self, spec, graph, start, exit_tile, rng):
        self.spec, self.graph, self.rng = (spec, graph, rng)
        self.start, self.exit_tile = (start, exit_tile)

    def place(self):
        for avoid_ends in (True, False):
            for avoid_overlap in (True, False):
                if not avoid_ends and (not self.spec.allow_entities_on_endpoints):
                    continue
                if not avoid_overlap and (not self.spec.allow_entity_overlap):
                    continue
                result = self.try_layout(avoid_ends, avoid_overlap)
                if result is not None:
                    return result
        return None

    def usable_tiles(self, avoid_ends):
        tiles = sorted(self.graph)
        ends = {self.start, self.exit_tile}
        if not self.spec.allow_entities_on_endpoints:
            free = [t for t in tiles if t not in ends]
            return (free, free)
        free = [t for t in tiles if not (avoid_ends and t in ends)]
        return (free, [t for t in free if t != self.start])

    def pick_tiles(self, tiles, count, used, avoid_overlap):
        chosen = []
        for _ in range(count):
            pool = [t for t in tiles if not (avoid_overlap and t in used)]
            if not pool:
                return None
            tile = pool[self.rng.randrange(len(pool))]
            used.add(tile)
            chosen.append(tile)
        return chosen

    def try_layout(self, avoid_ends, avoid_overlap):
        spec = self.spec
        artifact_tiles, enemy_tiles = self.usable_tiles(avoid_ends)
        used = set()
        enemy_spots = self.pick_tiles(enemy_tiles, spec.enemy_count, used, avoid_overlap)
        if enemy_spots is None:
            return None
        artifact_spots = self.pick_tiles(artifact_tiles, spec.artifact_count, used, avoid_overlap)
        if artifact_spots is None:
            return None
        enemies = [Enemy(f'enemy-{i}', Position(*tile), self.rng.randint(spec.enemy_penalty_min, spec.enemy_penalty_max)) for i, tile in enumerate(enemy_spots)]
        artifacts = [Artifact(f'artifact-{i}', Position(*tile), self.rng.randint(spec.artifact_value_min, spec.artifact_value_max)) for i, tile in enumerate(artifact_spots)]
        return ([to_artifact_definition(a) for a in artifacts], [to_enemy_definition(e) for e in enemies])

class LevelGenerator:

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        if type(specification) is not LevelSpecification:
            raise GenerationFailure('LevelGenerator', 'specification must be a LevelSpecification')
        for attempt in range(specification.max_attempts):
            rng = random.Random(seed * 1000003 + attempt)
            terrain_seed = seed if attempt == 0 else (seed + attempt * 7919) % 2 ** 31
            try:
                terrain = self._terrain_generator.generate_terrain(specification.terrain_spec, terrain_seed)
            except GenerationFailure:
                continue
            if type(terrain) is not Terrain:
                continue
            level = self.build_level(specification, seed, terrain, rng)
            if level is not None:
                return level
        raise GenerationFailure('LevelGenerator', 'attempt budget exhausted before an acceptable level was built')

    def build_level(self, spec, seed, terrain, rng):
        graph = make_graph(terrain)
        if not self.terrain_fits(spec, graph):
            return None
        pairs = self.endpoint_pairs(spec, graph)
        rng.shuffle(pairs)
        for start, exit_tile in pairs:
            placed = EntityPlacer(spec, graph, start, exit_tile, rng).place()
            if placed is not None:
                artifacts, enemies = placed
                return LevelDefinition(level_id=spec.level_id, profile_id=spec.profile_id, seed=seed, terrain=terrain, start=Position(*start), exit=Position(*exit_tile), character=to_character_definition(Character(spec.agent_id)), artifacts=tuple(artifacts), enemies=tuple(enemies))
        return None

    @staticmethod
    def terrain_fits(spec, graph):
        if not graph:
            return False
        branches = sum((len(n) >= 3 for n in graph.values()))
        dead_ends = sum((len(n) == 1 for n in graph.values()))
        return branches >= spec.min_branch_tiles and dead_ends <= spec.max_dead_end_tiles

    @staticmethod
    def endpoint_pairs(spec, graph):
        general = spec.terrain_spec.topology is TerrainTopology.GENERAL
        rule = EndpointRule() if general else LeafEndpointRule()
        pairs = []
        for start in sorted(graph):
            if not rule.allows(graph, start):
                continue
            distance, parent = bfs(graph, start)
            for exit_tile in sorted(distance):
                if exit_tile == start or not rule.allows(graph, exit_tile):
                    continue
                if not spec.min_route_moves <= distance[exit_tile] <= spec.max_route_moves:
                    continue
                if spec.require_alternate_path and (not has_second_route(graph, parent, start, exit_tile)):
                    continue
                pairs.append((start, exit_tile))
        return pairs
