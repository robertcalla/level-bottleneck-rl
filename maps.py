"""
Mapas de teste em ASCII.

Legenda:
  #  parede / obstaculo rigido (1 na matriz G)
  .  caminho livre (0 na matriz G)
  S  inicio do agente (livre)
  E  saida (livre)
  B  gargalo anotado manualmente (livre) -> conjunto B* das metricas
"""
import numpy as np

MAPS = {
    "duas_salas": [
        "#############",
        "#S....#.....#",
        "#.....#.....#",
        "#.....#.....#",
        "#.....#.....#",
        "#.....#.....#",
        "#.....B.....#",
        "#.....#.....#",
        "#.....#.....#",
        "#.....#.....#",
        "#.....#.....#",
        "#.....#....E#",
        "#############",
    ],
    "tres_salas": [
        "###################",
        "#S....#.....#.....#",
        "#.....#.....#.....#",
        "#.....#.....B.....#",
        "#.....#.....#.....#",
        "#.....B.....#.....#",
        "#.....#.....#.....#",
        "#.....#.....#....E#",
        "###################",
    ],
    "quatro_salas": [
        "#############",
        "#S....#.....#",
        "#.....#.....#",
        "#.....B.....#",
        "#.....#.....#",
        "##B####.....#",
        "#.....###B###",
        "#.....#.....#",
        "#.....#.....#",
        "#.....B.....#",
        "#.....#.....#",
        "#.....#....E#",
        "#############",
    ],
}

MAX_STEPS = {"duas_salas": 200, "tres_salas": 250, "quatro_salas": 250}


def load(name):
    rows = MAPS[name]
    H, W = len(rows), len(rows[0])
    assert all(len(r) == W for r in rows), name
    grid = np.zeros((H, W), dtype=np.int8)
    start = exit_ = None
    bottlenecks = set()
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            if c == "#":
                grid[i, j] = 1
            elif c == "S":
                start = (i, j)
            elif c == "E":
                exit_ = (i, j)
            elif c == "B":
                bottlenecks.add((i, j))
    return grid, start, exit_, bottlenecks
