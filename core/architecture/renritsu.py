"""Renritsu-shiki: two patrol circuits around a 40 by 36 metre centre-line court."""
import numpy as np

from . import tenshukaku as dai
from .kigumi import block, sori, wedged_bent


def placed(stock, x, z, turn=False):
    for role, mesh in stock:
        if turn:
            mesh.vertices[:, [0, 2]] = mesh.vertices[:, [2, 0]]*[-1, 1]
        mesh.apply_translation([x, 0, z])
        yield role, mesh


def main_keep():
    # Trim the two stone crests and cut out the first skirt at the bridge heads.
    for role, mesh in dai.members(linked=True):
        if role in ('ishi', 'kawara', 'taruki', 'fascia', 'masu', 'hijiki', 'purlin'):
            lo, hi = mesh.bounds
            east = hi[0] > 8.95 and lo[2] < 2.2 and hi[2] > -2.2
            rear = hi[2] > 7.2 and lo[0] < 2.2 and hi[0] > -2.2
            if east or rear:
                if role == 'ishi':
                    mesh.vertices[:, 1] = np.minimum(mesh.vertices[:, 1], 6.88)
                elif hi[1] < 14:
                    if role == 'purlin':
                        for a, b in ((lo[0], -2.2), (2.2, hi[0])):
                            yield role, block(a, b, lo[1], hi[1], lo[2], hi[2])
                    continue
        yield role, mesh
    for turn, start, upper in ((False, 10.2, 8.95), (True, 8.2, 7.2)):
        yield from placed([('bridge', block(upper, start, 10.88, 11, -2, 2))], 0, 0, turn)


def rampart(length):
    for k in range(10):
        for i in range(round(length/2)):
            pitch = length/round(length/2)
            m = block(i*pitch, (i+1)*pitch, .66*k, .66*(k+1), -1, 1)
            m.vertices[:, 2] *= 2.25+1.6*(1-m.vertices[:, 1]/6.6)**2
            yield 'ishi', m


def watari(length, setback=0):
    """Local X along the walk. Cross bents take paired longitudinal plates."""
    yield from placed(rampart(length-setback), setback, 0)
    yield 'sleeper', block(0, length, 6.6, 6.88, -2.2, 2.2)
    bays = round(length/2.8)
    stations = np.linspace(.2, length-.2, bays+1)
    for y in (7, 11):
        for z in np.linspace(-2.1, 2.1, 15):
            yield 'board', block(0, length, y-.12, y, z-.15, z+.15)
        for x in stations:
            yield from placed(wedged_bent(2, 0, y, y+3.18), x, 0, True)
        for side in dai.SIDES:
            z = side*2
            yield 'keta', block(0, length, y+3.18, y+3.52, z-.2, z+.2)
            for a, b in zip(stations, stations[1:]):
                c = (a+b)/2
                for l, r, bot, top in ((a+.2, b-.2, 0, 1), (a+.2, b-.2, 2, 3.18),
                                       (a+.2, c-.55, 1, 2), (c+.55, b-.2, 1, 2)):
                    yield 'plaster', block(l, r, y+bot, y+top, z-.09, z+.09)
                for u in np.linspace(c-.5, c+.5, 6):
                    yield 'renji', block(u-.04, u+.04, y+1, y+2, z-.1, z+.1)
        for x in np.linspace(.1, length-.1, bays*4+1):
            yield 'joist', block(x-.1, x+.1, y+3.52, y+3.88, -2.25, 2.25)
    yield 'ridge', block(0, length, 15.56, 15.92, -.18, .18)
    for x in stations:
        yield 'tsuka', block(x-.12, x+.12, 14.88, 15.56, -.12, .12)
    edges = np.linspace(0, length, round(length/.38)+1)
    for l, r in zip(edges, edges[1:]):
        for s in dai.SIDES:
            for j in range(5):
                m = block(l, r, 15.56, 15.74, s*(.6*j+.3)-.3, s*(.6*j+.3)+.3)
                m.vertices[:, 1] -= .33*abs(m.vertices[:, 2])
                yield 'kawara', m


def turret(side, rear, levels):
    # Stair against the outside flank, leaving both axial patrol lanes free.
    c = side*3.5
    for k in range(10):
        for j in range(7):
            m = block(-1, 1, .688*k, .688*(k+1), -1+2*j/7, -1+2*(j+1)/7)
            m.vertices[:, [0, 2]] *= (6.2+2.2*(1-m.vertices[:, 1]/6.88)**2)[:, None]
            yield 'ishi', m
    for k in range(levels):
        y = 7+4*k
        ports = (3 if side == 1 else 1, 0 if rear else 2)
        yield from dai.walls(6, 6, y, 1, ports if k < 2 else ())
        for z in (-6, -2.8, 2.8, 6):
            yield from wedged_bent(6, z, y, y+3.18)
            yield 'keta', block(-6.2, 6.2, y+3.18, y+3.52, z-.2, z+.2)
        for x in np.linspace(-6, 6, 13):
            if k+1 == levels or abs(x-c) > 1:
                yield 'joist', block(x-.1, x+.1, y+3.52, y+3.88, -6.2, 6.2)
        for a, b in ((-6.2, -2.4), (-2.4, 2.4), (2.4, 6.2)):
            xs = [(-6.2, c-1.5), (c+1.5, 6.2)] if k and a == -2.4 else [(-6.2, 6.2)]
            edges = np.linspace(a, b, round((b-a)/.28)+1)
            for l, r in zip(edges, edges[1:]):
                for u, v in xs:
                    yield 'board', block(u, v, y-.12, y, l, r)
        if k+1 < levels:
            yield from placed(dai.stair(y, (-1)**k), c, 0)
    top = 7+4*levels
    yield from sori(7.7, 7.7, 7.3, 3.8, top-.6, rows=9)
    yield 'ridge', block(-.55, .55, top+3.2, top+3.6, -.55, .55)
    yield from dai.hafu(-7.7, top-.22, levels == 2)


def members():
    yield from main_keep()
    for x, z, levels in ((40, 0, 3), (40, 36, 2), (0, 36, 3)):
        yield from placed(turret(1 if x else -1, bool(z), levels), x, z)
    for x, z, length, turn in ((10.2, 0, 23.6, False), (0, 8.2, 21.6, True),
                                (6.2, 36, 27.6, False), (40, 6.2, 23.6, True)):
        yield from placed(watari(length, 2 if x*z == 0 else 0), x, z, turn)
