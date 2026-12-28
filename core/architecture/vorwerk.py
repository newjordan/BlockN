"""Imagined southern bridgehead for the Swabian hill seat (north-positive plan)."""
from .historic import Voids
from .grammar import Bounds, paved_below


def bridgehead(c, X, Y, N, segment):
    c.PALETTE.update(rib=(171, 92, 60, 255), web=(229, 202, 158, 255),
                     pavement=(138, 129, 117, 255))
    # Four parallel arch barrels carry the four-metre carriageway.
    for row in range(4):
        holes = Voids(0)
        for bay in range(3):
            holes.arch(N(8*(bay-1)), N(3), 0, Y(8.3), N(.52), f'span:{row}:{bay}', 'dress')
        c.run('curtain', 'z', N(-37), X(15.5+row), N(24), 0, Y(13.6), X(1), holes,
              crossing='span', grade='concept')
    c.slab('pavement', X(15), X(19), N(-49), N(-24.65), Y(13.6), Y(14), crossing='road')
    for side in (-1, 1):
        edge = 17+2*side
        for a, b in ((-49, -38), (-30, -25)):
            if a == -49:
                a = -43
            segment('curtain', (edge, a), (edge, b), 14, 14.95, coping=True)
        # Each shoulder is a traverse with a deep bombproof gallery. Its
        # narrower end arches leave firing ports facing across the ravine.
        left, right = sorted((edge, edge+9*side))
        for offset in (-3.6, 3.6):
            c.run('curtain', 'x', X((left+right)/2), N(-34+offset), X(9), 0, Y(13.6), N(.8), grade='concept')
        for j in range(9):
            c.run('curtain', 'z', N(-34), X(edge+side*(j+.5)), N(6.4), 0, Y(13.6), X(1), grade='concept')
        c.slab('pavement', X(left), X(right), N(-38), N(-30), Y(13.6), Y(14))
        for j in range(9):
            holes = Voids(Y(14))
            radius = min(N(1.42 if j == 0 or (side > 0 and j == 8) else .72 if j == 8 and side < 0 else 2.64), Y(3.1))
            holes.arch(0, radius, Y(15 if j == 8 and side < 0 else 14), Y(16.4), N(.42),
                       f'vault:{side}:{j}', 'rib' if j % 4 == 0 else 'web')
            c.run('gate', 'z', N(-34), X(edge+side*(j+.5)), N(8), Y(14), Y(20.2), X(1), holes,
                  crossing='vault')
        c.slab('pavement', X(left), X(right), N(-38), N(-30), Y(20.2), Y(20.55))
        for z in (-38, -30):
            segment('curtain', (left, z), (right, z), 20.55, 21.15, crenel=True)
        for x in (left, right):
            segment('curtain', (x, -38), (x, -30), 20.55, 21.15, crenel=True)
        # Two swept faces form a salient protecting the forward battery wall.
        for x in (left, right):
            segment('curtain', (x, -38), (edge+side*5.5, -43), 0, 19, crenel=True)


def keyed(parts):
    required = {f'span:{i}:{j}' for i in range(4) for j in range(3)}
    required.update(f'vault:{s}:{j}' for s in (-1, 1) for j in range(9))
    return required == {p.parameters['opening_id'] for p in parts
                        if p.parameters.get('crossing') and p.parameters.get('keystone')}


def passage(boxes):
    """Canonical approach and linked vaulted rooms in reflected GLB coordinates."""
    for lane in (Bounds((16.3, 14, 24), (17.7, 16.1, 49)),
                 Bounds((7.2, 14, 33.4), (26.8, 16.1, 34.6))):
        if not paved_below(lane, boxes) or any(lane.intersects(b) for b in boxes):
            return False
    return True
