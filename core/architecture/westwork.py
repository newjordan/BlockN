"""West choir: segmental ashlar vault carrying opposed organ ranks."""
from math import acos, cos, sin
from collections import Counter

from .cathedral import _profile_mesh
from .grammar import Bounds, paved_below
from .royal_portal import king


def tribunes(c):
    z = c.front
    # Radial joints stop at a horizontal skewback on each side.
    angle = acos(2/3.45)
    def point(i, radius):
        t = (2*i/19-1)*angle
        return radius*sin(t), .75+radius*cos(t)

    half = point(19,3.45)[0]
    for row in range(12):
        center = z+.55+.5*row
        for j in range(19):
            a,b = point(j,3.45),point(j+1,3.45)
            d,e = point(j,3.75),point(j+1,3.75)
            c.mesh('vault_rib' if row%3 == 2 else 'vault_web',
                   _profile_mesh([a,b,e,d],.5,z=center), narthex=(row,j))
            if j != 9:
                c.mesh('wall_spandrel',_profile_mesh([d,e,(e[0],4.5),(d[0],4.5)],.5,z=center))
            else:
                c.add('wall_spandrel',(0,(4.5+d[1])/2,center),(2*e[0],4.5-d[1],.5))
        for s in (-1,1):
            x,y = point(19,3.75)
            poly = [(half,2.75),(3.45,2.75),(3.45,4.5),(x,4.5),(x,y)]
            c.mesh('wall_spandrel',_profile_mesh([(s*u,v) for u,v in poly],.5,z=center))
    c.ashlar('floor',(0,4.665,z+3.3),(6.9,.33,6))
    for s in (-1,1):
        c.ashlar('nave_pier',(s*(half+3.45)/2,1.6,z+3.3),(3.45-half,2.3,6))
        c.ashlar('floor',(s*4.05,4.665,z+.95),(1.2,.33,1.3))
        # The return landing bears on masonry, not on the portal mouldings.
        c.ashlar('nave_pier',(s*4.05,2.475,z+.95),(1.2,4.05,1.3))
        for i in range(24):
            h = .1825*(i+1)
            c.ashlar('approach_step',(s*4.05,.45+h/2,z+8.18-.28*i),
                     (1.2,h,.28), tribune=(s,i))
        if c.parousia:
            continue
        c.ashlar('sill',(s*3.33,5.31,z+3.95),(.24,.96,4.7))
        c.ashlar('sill',(s*2.67,5.15,z+3.5),(.8,.64,2.6))
        for j in range(13):
            height = 1.45+.32*abs(j-6)
            c.stack_member('bell',s*2.67,5.47,z+2.36+.19*j,.17,.17,height,
                           'CYLINDER',sections=12,rank=(s,j))
    if c.parousia:
        from .parousia import screen
        return screen(c)
    c.ashlar('sill',(0,5.15,z+6.08),(6.42,.64,.44))
    for i in range(7):
        x = (i-3)*.9
        c.arch('facade_gallery',x,5.47,z+6.08,.90,1.82,.32,.09,cusped=True)
        king(c,x,5.47,z+6.08,.48,10+i)


def intact(parts):
    return (Counter(p.parameters['narthex'] for p in parts if 'narthex' in p.parameters)
            == Counter((i,j) for i in range(12) for j in range(19)) and
            Counter(p.parameters.get('effigy') for p in parts if 'effigy' in p.parameters)
            == Counter(range(17)))


def routes(front):
    def lane(x,y,a,b,w=.36):
        return Bounds((x-w,y,front+a),(x+w,y+2,front+b))
    for s in (-1,1):
        yield lane(s*1.55,.45,-2,9.3)
        yield lane(s*2.75,.45,8.32,9.3,1.65)
        for i in range(24):
            yield lane(s*4.05,.45+.1825*(i+1),8.04-.28*i,8.32-.28*i)
        yield lane(s*4.05,4.83,.57,1.6)
        yield lane(s*2.2,4.83,.57,1.45,2.2)
        yield lane(s*1.4,4.83,1.4,5.55)
    yield lane(0,4.83,4.95,5.75,2.8)


def faults(boxes, front):
    local = [b for b in boxes if b.low[1]<7 and b.low[2]<front+10 and b.high[0]>-5 and b.low[0]<5]
    for path in routes(front):
        if not paved_below(path,local) or any(path.intersects(b) for b in local):
            yield path
