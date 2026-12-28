"""The Spur: a high drawspan between two descending cavalry posterns.

Local d runs outwards from the Norman foregate, opposite world Z.
"""
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile


def postern(c, side):
    x = side*5.5
    for i in range(20):
        z = -8.5-i
        y = -.15*i
        c.run('plinth', 'x', x, z, 6, -5, y-.55, 1)
        for j in range(4):
            profile = [(-.5,y-.55), (.5,y-.55), (.5,y), (-.5,y-.15)]
            c.mesh('stair', oriented_profile(profile, 1, 'z', z, x+j-1.5),
                   hoof=(side,i,j))
        for dx in (-2.5,2.5):
            c.run('gate_passage', 'z', z, x+dx, 1, y-.55, y+3.2, 1)
        c.arch_head('gate_passage', 'x', x, z, 1, 2, y+3.2, .5,
                    voussoir_role='gate_arch', spur=(side,i))
        for dx in (-2.75,2.75):
            c.run('gate_tower', 'z', z, x+dx, 1, y+3.2, y+5.7, .5)
        c.member('wall_walk', x-3,x+3,y+5.7,y+6,z-.5,z+.5)
        edge = x+side*2.7
        c.run('parapet', 'z', z, edge, 1, y+6, y+6.8, .6)
        if i % 2 == 0:
            c.member('merlon', edge-.3,edge+.3,y+6.8,y+7.7,z-.5,z+.5)
    c.run('plinth', 'z', -30, x, 4, -5, -3.4, 6)
    c.slab('bridge_bed', x-3,x+3,-32,-28,-3.4,-3)
    for i in range(4):
        opening = Voids(-3)
        opening.arch(0, 1.65, -3, .25, .48, f'rider:{side}:{i}', 'gate_arch')
        c.run('gate_tower', 'x', x, -28.5-i, 6, -3, 6, 1, opening, spur=(side,20+i))
    c.slab('wall_walk', x-3,x+3,-32,-28,6,6.4)
    c.battlement(x-3,x+3,-32,-28,6.4,.8,.9,.65)
    for j in range(3):
        c.run('buttress', 'z', -30, side*(9.25-.15*j), 4, -5+3*j,-2+3*j,1.5-.3*j)


def spur(c):
    start = len(c.placements)
    # The deep lined slot continues under the short arm of the bascule.
    c.slab('bridge_bed', -2.5,2.5,-18,-4,-5,-4.5)
    c.run('plinth', 'x', 0,-2,17,-5,-.4,4)
    c.slab('bridge_bed', -8.5,8.5,-4,0,-.4,0)
    for side in (-1,1):
        postern(c,side)
        x = 5.5*side
        c.run('plinth','x',x,-6,6,-5,-.4,4)
        c.slab('bridge_bed',x-3,x+3,-8,-4,-.4,0)
        c.run('curtain_wall','z',-5,8*side,6,0,6,1)
        c.crenellate('merlon','z',-8,-2,8*side,6,.7)
        c.member('bridge_socket', *sorted((2*side,2.5*side)), -4.5,-.2,-8,-4)
        c.member('bridge_leaf', x/4-.2,x/4+.2,-.65,-.2,-18,-4)
    c.member('bridge_pin',-2.5,2.5,-.55,-.25,-8.15,-7.85)
    c.member('bridge_socket',-1.75,1.75,-1.95,-.65,-6,-4.2, ballast=True)
    for i in range(35):
        c.member('bridge',-2,2,-.2,0,-4.4-.4*i,-4-.4*i, bascule=i)
    c.run('plinth','z',-25,0,14,-5,-.4,5)
    c.slab('bridge_bed',-2.5,2.5,-32,-18,-.4,0)
    for side in (-1,1):
        c.run('parapet','z',-25,2.25*side,14,0,1,.5)
    c.shift(start,-18,-88)


def lanes():
    def lane(x, width, y, a, b):
        return Bounds((x-width-18,y,-88-b),(x+width-18,y+3,-88-a))
    yield lane(0,1,0,-4,32)
    yield lane(0,6.5,0,2,4)
    for x in (-5.5,5.5):
        yield lane(x,1,0,2,8)
        for i in range(20):
            yield lane(x,1,-.15*i,8+i,9+i)
        yield lane(x,1,-3,28,32)


def faults(boxes):
    local = [b for b in boxes if b.low[2] < -84]
    for lane in lanes():
        if not paved_below(lane,local) or any(lane.intersects(b) for b in local):
            yield lane
    pit = Bounds((-19.8,-4.5,-105.9),(-16.2,-2,-92.1))
    if not paved_below(pit,local) or any(pit.intersects(b) for b in local):
        yield pit
