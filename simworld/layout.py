"""Seeded world layout generator: ground materials, walls, bushes, objects."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Ground materials
GRASS, FLOOR, SHALLOW, DEEP, HOT, BED, SAND, PATH = range(8)
MATERIAL_COLORS = np.array(
    [
        [70, 140, 60],  # grass
        [150, 115, 80],  # wooden floor
        [70, 130, 190],  # shallow water
        [30, 70, 150],  # deep cold water
        [200, 70, 40],  # hot stove plate
        [200, 180, 210],  # warm bed
        [200, 190, 140],  # sand
        [160, 150, 120],  # path
    ],
    dtype=np.float32,
)
CELL = 0.5  # metres per ground cell


@dataclass
class Wall:
    a: np.ndarray
    b: np.ndarray
    height: float
    color: tuple[int, int, int]


@dataclass
class Obj:
    """A cylinder in the world. Everything visible except walls and ground is an Obj."""

    oid: int
    kind: str
    pos: np.ndarray  # (x, z)
    radius: float
    height: float
    color: tuple[int, int, int]
    y_base: float = 0.0
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    movable: bool = False
    graspable: bool = False
    edible: bool = False
    taste: str = "bland"  # sweet | bitter | bland
    sharp: bool = False
    hidden: bool = False  # removed from rendering and physics (for eval scripts)
    held_by: str | None = None  # "hand_l" | "hand_r" | "caregiver"
    bush: int | None = None  # fruit: index of the bush it grows on
    name: str = ""  # caregiver's word for it (syllable string)


@dataclass
class Layout:
    size: float
    ground: np.ndarray  # (n, n) int material grid
    walls: list[Wall]
    objects: list[Obj]
    bushes: list[np.ndarray]
    agent_start: np.ndarray
    agent_heading: float
    caregiver_home: np.ndarray
    house: tuple[float, float, float, float]  # x0, z0, x1, z1


OBJECT_KINDS = {
    # kind: radius, height, colour palette, movable, graspable, name (syllables)
    "ball": (0.15, 0.3, [(220, 40, 40), (40, 80, 220), (240, 200, 30)], True, True, "baba"),
    "block": (0.18, 0.3, [(240, 140, 20), (120, 200, 80), (160, 60, 200)], True, True, "bodo"),
    "cup": (0.1, 0.2, [(240, 240, 240), (90, 200, 200)], True, True, "kapa"),
    "box": (0.45, 0.9, [(150, 100, 50), (120, 90, 60)], True, False, "boka"),
}


def _set_rect(g: np.ndarray, x0: float, z0: float, x1: float, z1: float, m: int) -> None:
    i0, i1 = int(x0 / CELL), int(np.ceil(x1 / CELL))
    j0, j1 = int(z0 / CELL), int(np.ceil(z1 / CELL))
    g[i0:i1, j0:j1] = m


def _set_disc(g: np.ndarray, cx: float, cz: float, r: float, m: int) -> None:
    n = g.shape[0]
    xs = (np.arange(n) + 0.5) * CELL
    dx = xs[:, None] - cx
    dz = xs[None, :] - cz
    g[(dx**2 + dz**2) <= r * r] = m


def generate(seed: int, size: float = 40.0, n_bushes: int = 4, n_objects: int = 6,
             level: int = 0) -> Layout:
    """Generate a world. `level` raises difficulty: more objects, food further away."""
    rng = np.random.default_rng(seed)
    n = int(size / CELL)
    g = np.full((n, n), GRASS, dtype=np.int8)
    walls: list[Wall] = []

    def wall(ax: float, az: float, bx: float, bz: float, h: float, c: tuple[int, int, int]) -> None:
        walls.append(Wall(np.array([ax, az]), np.array([bx, bz]), h, c))

    # Perimeter fence
    fc = (120, 100, 80)
    wall(0, 0, size, 0, 1.2, fc)
    wall(size, 0, size, size, 1.2, fc)
    wall(size, size, 0, size, 1.2, fc)
    wall(0, size, 0, 0, 1.2, fc)

    # House with a door gap on its north wall
    hx0, hz0, hx1, hz1 = 4.0, 4.0, 14.0, 12.0
    _set_rect(g, hx0, hz0, hx1, hz1, FLOOR)
    wc = (225, 215, 195)
    wall(hx0, hz0, hx1, hz0, 2.4, wc)
    wall(hx1, hz0, hx1, hz1, 2.4, wc)
    wall(hx0, hz1, hx0, hz0, 2.4, wc)
    wall(hx1, hz1, 10.0, hz1, 2.4, wc)
    wall(8.0, hz1, hx0, hz1, 2.4, wc)
    # interior partition (an occluder)
    wall(9.0, hz0, 9.0, 7.5, 2.4, (200, 190, 170))
    _set_rect(g, 4.5, 4.5, 6.5, 5.5, BED)
    _set_rect(g, 12.5, 4.5, 13.5, 5.5, HOT)
    _set_rect(g, 8.5, 12.0, 9.5, 20.0, PATH)

    # Pond with a cold deep centre and sandy rim
    pc = np.array([28.0, 28.0])
    _set_disc(g, pc[0], pc[1], 5.0, SAND)
    _set_disc(g, pc[0], pc[1], 4.0, SHALLOW)
    _set_disc(g, pc[0], pc[1], 2.0, DEEP)

    objects: list[Obj] = []

    def add(**kw: object) -> Obj:
        o = Obj(oid=len(objects), **kw)  # type: ignore[arg-type]
        objects.append(o)
        return o

    # Fruit bushes in the garden. Level 0 puts one bush right outside the door.
    bushes: list[np.ndarray] = []
    for b in range(n_bushes):
        if b == 0 and level == 0:
            p = np.array([10.5, 15.0])
        else:
            spread = 8.0 + 6.0 * min(level, 2)
            p = np.array([20.0 + rng.uniform(-spread / 2, spread), 10.0 + rng.uniform(0, spread)])
            p = np.clip(p, 2.0, size - 2.0)
        bushes.append(p)
        add(kind="bush", pos=p, radius=0.6, height=1.0, color=(30, 100, 40))

    # Thorn bushes (sharp edges) near the pond and the garden
    for _ in range(2 + level):
        ang = rng.uniform(0, 2 * np.pi)
        p = pc + 5.6 * np.array([np.cos(ang), np.sin(ang)])
        add(kind="thorn", pos=p, radius=0.5, height=0.8, color=(90, 60, 90), sharp=True)

    # Bitter mushrooms (edible but bad)
    for _ in range(2 + level):
        p = np.array([rng.uniform(16, 36), rng.uniform(16, 36)])
        add(kind="mushroom", pos=p, radius=0.08, height=0.12, color=(230, 230, 180),
            graspable=True, movable=True, edible=True, taste="bitter", name="mimi")

    # Toys and occluders
    kinds = list(OBJECT_KINDS)
    for i in range(n_objects + 2 * level):
        kind = kinds[i % len(kinds)]
        r, h, pal, movable, graspable, name = OBJECT_KINDS[kind]
        if i < 3:  # first toys start indoors, near the newborn
            p = np.array([rng.uniform(5.5, 8.5), rng.uniform(6.0, 11.0)])
        else:
            p = np.array([rng.uniform(15, 35), rng.uniform(5, 35)])
        add(kind=kind, pos=p, radius=r, height=h, color=pal[int(rng.integers(len(pal)))],
            movable=movable, graspable=graspable, name=name)

    return Layout(
        size=size,
        ground=g,
        walls=walls,
        objects=objects,
        bushes=bushes,
        agent_start=np.array([6.0, 7.0]),
        agent_heading=float(np.pi / 2),
        caregiver_home=np.array([11.0, 9.0]),
        house=(hx0, hz0, hx1, hz1),
    )
