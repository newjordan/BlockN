"""Three thermal chambers in the western service court of an Ottoman külliye."""
from copy import copy
from math import cos, sin, pi

import numpy as np

from .coursed import Lights, hull


FLUES = (-5, -3, -1, 1, 3, 5)
ROOMS = ((-14, 7), (0, 4), (14, 5.5))


def cap(m, x, z, spring):
    """Squinch courses loft the inner square to a circle; leave an eight-ray eye."""
    for k in range(48):
        def edge(j):
            a = pi*j/24
            u, v = cos(a), sin(a)
            sec = 1/max(abs(u), abs(v))
            for i in range(5):
                t = i/4
                yield spring+2*t, 6*sec*(1-t)+5.8*t, 7*sec*(1-t)+6.4*t
            for i in range(1, 13):
                q = i*pi/28
                yield spring+2+5*sin(q), 5.8*cos(q), 6.4*cos(q)
            # Alternating peaks and re-entrant angles, open through both skins.
            r = (.48, .68, .88, 1.08, .88, .68)[j%6]
            yield spring+7, r, r

        def pair(j, row):
            y, ri, ro = row
            a = pi*j/24
            return [(x+r*cos(a), h, z+r*sin(a)) for r,h in
                    ((ri,y), (ro,y+max(0,y-spring-2)*.1))]

        rings = [pair(k,a)+pair(k+1,b) for a,b in zip(edge(k),edge(k+1))]
        for i, (low, high) in enumerate(zip(rings,rings[1:])):
            role = 'wall' if i < 4 else 'faience' if i in (4,16) else 'bath_cap'
            m.mesh(role, hull(low+high), shell=(z,k,i))


def baths(mosque):
    m = copy(mosque)  # share placement list and host counters, not wall gauge
    start = len(m.placements)
    m.T = 1
    m.pitch = .45
    x = -m.w/2-14
    # Continuous fire races under the warm and hot rooms, level extrados at -.18.
    for j in range(28):
        z = j-6.5
        for u in FLUES:
            m.arch('flue','x',x+u,z,.72,-1.18,.28,f'fire.{u}.{j}',thick=1)
        for u in range(-6,7,2):
            width = .56 if abs(u)<6 else .28
            center = u if abs(u)<6 else u*5.86/6
            m.row('wall','z',z,x+center,1,width,-2,-1.18)
    for z, spring in ROOMS:
        base = -2 if z==-14 else -.18
        for j in range(14):
            m.row('paving','x',x,z+j-6.5,14,1,base,.12)
        for side in (-1,1):
            if base > -2:
                m.row('wall','z',z,x+6.5*side,14,1,-2,base)
            door = Lights(.12)
            if z!=14 or side<0:
                door.arch(0,1,.12,2.37,.32,f'bath.{z}.{side}','door_arch')
            m.wall('wall','x',x,z+6.5*side,14,.12,spring,door)
            lights = Lights(.12)
            for u in (-3,0,3):
                lights.arch(u,.49,1.85,2.7,.2,f'foam.{z}.{side}.{u}','window_arch')
            m.wall('wall','z',z,x+side*6.5,12,.12,spring,lights)
            m.row('faience','z',z,x+side*5.95,12,.1,.12,1.35)
            m.row('column_base','z',z,x+side*5.4,11,1,.12,.57)
            for u in (-3,0,3):
                # Hollow marble kurnas on the bench.
                for sign in (-1,1):
                    m.add('column_base',(x+side*5.4+sign*.42,.8,z+u),(.16,.46,1))
                    m.add('column_base',(x+side*5.4,.8,z+u+sign*.42),(.68,.46,.16))
                m.add('finial',(x+side*5.72,1.22,z+u),(.36,.09,.09))
        cap(m,x,z,spring)
    for i in range(5):
        m.row('column_base','x',x,12+i,5,1,.12,.84)

    # Raise the whole thermal podium above grade, with a twelve-rise approach.
    for p in m.placements[start:]:
        a,b,c = p.position
        p.position = (a,b+2,c)
    if m.request.parameters.get('kiln'):
        service_range(m, x)
        return
    for i in range(12):
        m.row('paving','x',x,-21-.32*(11.5-i),3,.32,0,2.12*(i+1)/12)


def intact(placements):
    crowns = {tuple(p.parameters['shell']) for p in placements if 'shell' in p.parameters}
    keys = {p.parameters['opening_id'] for p in placements if p.role=='flue' and p.parameters.get('keystone')}
    return (crowns == {(z,k,i) for z,_ in ROOMS for k in range(48) for i in range(17)}
            and keys == {f'fire.{u}.{j}' for u in FLUES for j in range(28)})


def clear(x, boxes):
    b = np.asarray(boxes)-[0,2,0]
    def free(u,y,z,w,h,d):
        return not np.any(np.all((b[:,0]<[x+w,h,d]) & (b[:,1]>[x+u,y,z]),axis=1))
    return (free(-.7,.13,-22,.7,2.3,11) and free(-4,.13,10,4,2.3,11)
            and all(free(s*3.5-.5,.13,10,s*3.5+.5,2.3,18) for s in (-1,1))
            and all(free(u-.5,-1.9,-7,u+.5,-.85,21) for u in FLUES)
            and all(free(-.25,1,z-.25,.25,16,z+.25) for z,_ in ROOMS))


def service_range(m, x):
    """A covered dogleg from the west revak and three parallel firing aisles."""
    m.T = .8
    z = -23.4
    for i in range(16):
        a = x+13.5-i
        m.arch('door_arch', 'z', z, a, 1.6, 6, .4, f'steam.walk.{i}', thick=1)
        if i not in range(1, 5):
            m.row('paving', 'z', z, a, 3.2, 1, 0, .12 if not i else 2.12)
    for i in range(12):
        top = .12+(i+1)/6
        for j in range(3):
            m.add('column_base', (x+13-(i+.5)/3, top/2, z+(j-1)*3.2/3),
                  (1/3, top, 3.2/3), steam_step=(i,j))
    m.wall('wall', 'z', z, x-2.4, 4.8, 0, 8)
    for side in (-1,1):
        lights = Lights(0)
        if side == 1:
            lights.arch(-6, 1, 2.12, 4.62, .3, 'steam.turn', 'door_arch')
        for u in (-3, 0, 3, 6):
            lights.arch(u, .55, 3, 4.17, .22, f'lamp.{side}.{u}', 'window_arch')
        m.wall('wall', 'x', x+6, z+2*side, 16, 0, 6, lights)

    # Party walls stand over flue webs. Cross arches admit the stokers
    # between the three tunnels without crossing the furnace mouths.
    m.T = .6
    for u in (-6,-2,2,6):
        openings = Lights(0)
        for v in (-2.5,2.5):
            openings.arch(v, 1, .12, 2.37, .3, f'stoke.cross.{u}.{v}', 'door_arch')
        m.wall('wall','z',26,x+u,10,0,3.8,openings)
    for u in (-4,0,4):
        for i in range(10):
            m.arch('door_arch','x',x+u,21.5+i,1.7,3.8,.3,f'stoke.roof.{u}.{i}',thick=1)
            m.row('paving','x',x+u,21.5+i,3.4,1,0,.12)
        for side in (-1,1):
            m.row('column_base','z',26,x+u+side*1.59,10,.22,3.46,3.8)
    for u in FLUES:
        for side in (-1,1):
            m.row('wall','z',21.5,x+u+side*.86,1,.28,.12,.82)
        m.arch('door_arch','x',x+u,21.5,.72,.82,.28,f'stoke.throat.{u}',thick=1)


def service_intact(ps):
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')}
    steps = {tuple(p.parameters['steam_step']) for p in ps if 'steam_step' in p.parameters}
    return (steps == {(i,j) for i in range(12) for j in range(3)}
            and {'steam.gate','steam.turn', *(f'steam.walk.{i}' for i in range(16)),
                 *(f'stoke.roof.{u}.{i}' for u in (-4,0,4) for i in range(10)),
                 *(f'stoke.cross.{u}.{v}' for u in (-6,-2,2,6) for v in (-2.5,2.5)),
                 *(f'stoke.throat.{u}' for u in FLUES)} <= keys)


def service_clear(boxes):
    b = np.asarray(boxes)
    def free(x,y,z,w,h,d):
        return not np.any(np.all((b[:,0]<[w,h,d]) & (b[:,1]>[x,y,z]),axis=1))
    return (free(-21.99,.13,-24,-9,2.3,-22.8)
            and all(free(-22.32-i/3,.13+(i+1)/6,-24,-22.01-i/3,2.4+i/6,-22.8)
                    for i in range(12))
            and free(-35.6,2.13,-24,-26,4.3,-22.8)
            and free(-35.6,2.13,-23,-34.4,4.3,-20)
            and all(free(-41.5,.13,z-.6,-28.5,2.3,z+.6) for z in (23.5,28.5))
            and all(free(x-.7,.13,22.1,x+.7,2.3,32) for x in (-39,-35,-31))
            and all(free(u-35.5,.13,20,u-34.5,1.1,22.5) for u in FLUES))
