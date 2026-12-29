"""Two complete fighting circuits around a four-turret great tower. Metres, Y up."""
from math import pi

from .castle import Castle
from .donjon import great_tower
from .scarp import lifting_houses
from .grammar import Bounds, paved_below
from .garrison import chapel
from .foregate import foregate
from .horse_gate import spur
from .remount import remount
from .bakehouse import bakehouse
from .wardways import streets
from .siege_cistern import reservoirs
from .water_gate import collar
from .chainhaven import haven
from .kran import kran
from .tallage import tallage
from .schleuse import schleuse
from .multure import multure
from .marstall import marstall
from .backburg import backburg
from .felsenwerk import felsenwerk
from .flutburg import flutburg
from .historic import Voids
from .schema import BuildRequest


WARDS = ((36, 41, 6), (22, 25, 11))  # half-width, half-depth, patrol datum


def salient(c, x, z, walk):
    """Half-round spur: concentric rubble lifts inside a dressed radial skin."""
    mid = 0 if x > 0 else pi
    arc = mid-pi/2, mid+pi/2
    for r in (1, 2, 3):
        c.ring('core_fill', x, z, r, min(r-.01, 1), 0, walk-.3, arc=arc, core=True)
        c.ring('wall_walk', x, z, r, min(r-.01, 1), walk-.3, walk, arc=arc)
    c.ring('mural_tower', x, z, 3.6, .6, 0, walk, arc=arc)
    c.ring('parapet', x, z, 3.6, .5, walk, walk+.9, arc=arc)
    for i in range(6):
        start = arc[0] + i*pi/6
        c.ring('merlon', x, z, 3.6, .5, walk+.9, walk+1.8, arc=(start, start+.32))


def ward(c, a, b, walk, outer):
    front = -b-1.8
    c.gate_tower(0, front, 6.4, 6.5, 0, walk+5, 1.25, patrol=walk,
                 open_passage=outer, barbican=outer, grille=None if outer else 'raised')
    for s in (-1, 1):
        for end in (-1, 1):
            start = len(c.placements)
            c.square_tower(end*s*a, b, 5, walk+4, c.grade, turn=walk)
            if end < 0:
                c.turn(start, 2)
        c.curtain('x', *sorted((s*3.2, s*(a-2.5))), -b, -1, walk, 2.2, c.grade)
        mouths = []
        if outer:
            for z in (-23, 0, 23):
                salient(c, s*a, z, walk)
                mouths.append((z-3.1, z+3.1))
            c.drum_tower(3*s, front-20.3, 2.5, 9, c.grade)
        transfer = [(10.5,13.5)] if s == 1 else []
        c.curtain('z', -b+2.5, b-2.5, s*a, s, walk, 2.2, c.grade, overhead=transfer if outer else (), salients=sorted(mouths+transfer))
    if outer:
        for lo, hi in ((-a+2.5, -14), (14, a-2.5)):
            c.curtain("x", lo, hi, b, 1, walk, 2.2, c.grade)
        collar(c)
    else:
        c.curtain("x", -a+2.5, a-2.5, b, 1, walk, 2.2, c.grade)


def build_document():
    c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=13,
                            parameters={'variation': 0}))
    for i, dims in enumerate(WARDS):
        ward(c, *dims, outer=i == 0)
    lifting_houses(c)
    for x in (-2.7, 2.7):
        sortie = Voids(0)
        if x < 0:
            sortie.arch(-2.45, .85, 0, 2.2, .3, 'sortie', 'door_arch')
        c.run('curtain_wall', 'z', -31.55, x, 9.5, 0, 5, 1, sortie)
        c.crenellate('merlon', 'z', -36.3, -26.8, x, 5, .6)
    c.ashlar("bridge_bed", (0, -.15, -28.3), (4.4, .3, 16))
    reservoirs(c)
    keep = great_tower(c)
    chapel(c)
    streets(c)
    foregate(c)
    spur(c)
    remount(c)
    bakehouse(c)
    haven(c)
    kran(c)
    tallage(c)
    schleuse(c)
    multure(c)
    marstall(c)
    backburg(c)
    felsenwerk(c)
    flutburg(c)
    return c.document({'typology': 'concentric citadel', 'wards': WARDS, 'keep': keep})


def patrols(boxes):
    """Continuous 80 cm lane, including all eight corner turns and both gates."""
    for a, b, y in WARDS:
        x, z = a-1.12, b-1.12
        for s in (-1, 1):
            for lane in (Bounds((-x-.4, y, s*z-.4), (x+.4, y+2, s*z+.4)),
                         Bounds((s*x-.4, y, -z-.4), (s*x+.4, y+2, z+.4))):
                if not paved_below(lane, boxes) or any(lane.intersects(box) for box in boxes):
                    yield lane


def approach(boxes):
    """Check the dogleg from the barbican side door through both gatehouses."""
    for lane in (Bounds((-5, 0, -55.55), (.75, 2, -54.05)),
                 Bounds((-.75, 0, -55.55), (.75, 2, -20.3))):
        if not paved_below(lane, boxes) or any(lane.intersects(b) for b in boxes):
            yield lane
