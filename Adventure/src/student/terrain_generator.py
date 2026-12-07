import random
from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

class TerrainBuilder:

    def __init__(self, spec, rng):
        self.spec = spec
        self.rng = rng

    def inside(self, cell):
        return 0 <= cell[0] < self.spec.rows and 0 <= cell[1] < self.spec.columns

    @staticmethod
    def neighbors(cell, tiles):
        return [(cell[0] + dr, cell[1] + dc) for dr, dc in DIRECTIONS if (cell[0] + dr, cell[1] + dc) in tiles]

    def degrees(self, tiles):
        return {cell: len(self.neighbors(cell, tiles)) for cell in tiles}

    def is_connected(self, tiles):
        if not tiles:
            return True
        start = min(tiles)
        seen, todo = ({start}, [start])
        while todo:
            for nxt in self.neighbors(todo.pop(), tiles):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return len(seen) == len(tiles)

    def frontier(self, tiles, only_one_neighbor):
        found = set()
        for r, c in tiles:
            for dr, dc in DIRECTIONS:
                cell = (r + dr, c + dc)
                if self.inside(cell) and cell not in tiles:
                    if not only_one_neighbor or len(self.neighbors(cell, tiles)) == 1:
                        found.add(cell)
        return sorted(found)

    def build(self):
        tiles = self.make_tiles()
        if tiles is not None and self.is_acceptable(tiles):
            return tiles
        return None

    def is_acceptable(self, tiles):
        return self.spec.min_open_tiles <= len(tiles) <= self.spec.max_open_tiles and self.is_connected(tiles) and self.shape_ok(tiles)

    def make_tiles(self):
        raise NotImplementedError('each builder must create its own tiles')

    def shape_ok(self, tiles):
        return True

class PathBuilder(TerrainBuilder):

    def shape_ok(self, tiles):
        degrees = self.degrees(tiles).values()
        return len(tiles) >= 2 and sum((d == 1 for d in degrees)) == 2 and all((d in (1, 2) for d in degrees))

    @staticmethod
    def on_one_line(tiles):
        return len({r for r, _ in tiles}) == 1 or len({c for _, c in tiles}) == 1

class StraightBuilder(PathBuilder):

    def shape_ok(self, tiles):
        return super().shape_ok(tiles) and self.on_one_line(tiles)

    def make_tiles(self):
        spec = self.spec
        choices = []
        for direction, length in (('row', spec.columns), ('column', spec.rows)):
            if length >= 2:
                low, high = (max(spec.min_open_tiles, 2), min(spec.max_open_tiles, length))
                if low <= high:
                    choices.append((direction, length, low, high))
        if not choices:
            return None
        direction, length, low, high = choices[self.rng.randrange(len(choices))]
        count = self.rng.randint(low, high)
        offset = self.rng.randint(0, length - count)
        if direction == 'row':
            line = self.rng.randrange(spec.rows)
            return {(line, offset + i) for i in range(count)}
        line = self.rng.randrange(spec.columns)
        return {(offset + i, line) for i in range(count)}

class BentBuilder(PathBuilder):

    def shape_ok(self, tiles):
        return super().shape_ok(tiles) and (not self.on_one_line(tiles))

    def make_tiles(self):
        spec = self.spec
        low, high = (max(spec.min_open_tiles, 3), spec.max_open_tiles)
        if low > high:
            return None
        for _ in range(spec.max_attempts):
            goal = self.rng.randint(low, high)
            cell = (self.rng.randrange(spec.rows), self.rng.randrange(spec.columns))
            tiles = {cell}
            while len(tiles) < goal:
                options = [n for n in self.frontier({cell}, False) if n not in tiles and len(self.neighbors(n, tiles)) == 1]
                if not options:
                    break
                cell = options[self.rng.randrange(len(options))]
                tiles.add(cell)
            if len(tiles) >= low and self.is_acceptable(tiles):
                return tiles
        return self.l_shape(low, high)

    def l_shape(self, low, high):
        spec = self.spec
        if spec.rows < 2 or spec.columns < 2:
            return None
        count = min(high, spec.rows + spec.columns - 1)
        if count < low:
            return None
        across = min(spec.columns, count - 1)
        tiles = {(0, c) for c in range(across)}
        tiles |= {(r, across - 1) for r in range(1, count - across + 1)}
        return tiles

class TreeBuilder(TerrainBuilder):

    def shape_ok(self, tiles):
        edges = sum(self.degrees(tiles).values()) // 2
        has_branch = any((d >= 3 for d in self.degrees(tiles).values()))
        return edges == len(tiles) - 1 and has_branch

    def make_tiles(self):
        spec = self.spec
        low, high = (max(spec.min_open_tiles, 4), spec.max_open_tiles)
        if low > high:
            return None
        for _ in range(spec.max_attempts * 20):
            goal = self.rng.randint(low, high)
            tiles = {(self.rng.randrange(spec.rows), self.rng.randrange(spec.columns))}
            while len(tiles) < goal:
                options = self.frontier(tiles, only_one_neighbor=True)
                if not options:
                    break
                tiles.add(options[self.rng.randrange(len(options))])
            if self.is_acceptable(tiles):
                return tiles
        return self.comb(low)

    def comb(self, low):
        spec = self.spec
        tiles = {(0, c) for c in range(spec.columns)}
        tiles |= {(r, c) for c in range(0, spec.columns, 2) for r in range(1, spec.rows)}
        while len(tiles) > spec.max_open_tiles:
            leaves = sorted((c for c, d in self.degrees(tiles).items() if d == 1))
            tiles.discard(leaves[-1])
        return tiles if len(tiles) >= low else None

class GeneralBuilder(TerrainBuilder):

    def make_tiles(self):
        spec = self.spec
        if spec.max_open_tiles == 0:
            return set()
        low = max(spec.min_open_tiles, 1)
        for _ in range(spec.max_attempts * 20):
            goal = spec.max_open_tiles if self.rng.random() < 0.5 else self.rng.randint(low, spec.max_open_tiles)
            tiles = {(self.rng.randrange(spec.rows), self.rng.randrange(spec.columns))}
            while len(tiles) < goal:
                options = self.frontier(tiles, only_one_neighbor=False)
                tiles.add(options[self.rng.randrange(len(options))])
            if self.is_acceptable(tiles):
                return tiles
        return None
BUILDERS = {TerrainTopology.STRAIGHT_PATH: StraightBuilder, TerrainTopology.BENT_PATH: BentBuilder, TerrainTopology.BRANCHING_TREE: TreeBuilder, TerrainTopology.GENERAL: GeneralBuilder}

class TerrainGenerator:

    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        if type(specification) is not TerrainGenerationSpec:
            raise GenerationFailure('TerrainGenerator', 'specification must be a TerrainGenerationSpec')
        if type(seed) is not int or seed < 0:
            raise GenerationFailure('TerrainGenerator', 'seed must be a nonnegative integer')
        builder = BUILDERS[specification.topology](specification, random.Random(seed))
        tiles = builder.build()
        if tiles is None:
            raise GenerationFailure('TerrainGenerator', 'no acceptable terrain found for this specification within its attempt budget')
        rows = (''.join(('.' if (r, c) in tiles else '#' for c in range(specification.columns))) for r in range(specification.rows))
        return Terrain(tuple(rows))
