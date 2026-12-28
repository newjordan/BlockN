"""Six hearths of the imperial soup kitchen, east of the ablution court."""
from copy import copy
from math import cos, pi, sin

import numpy as np

from .coursed import Lights, hull


ROWS = (-23.4, -13.4, -3.4)
BAYS = [(x, z) for x in (32, 42) for z in ROWS]


def hearth(m, x, z):
    # Radial sections: square haunch, segmental cap, smoke throat, open
    # lantern and oversailing lip. The firebox opens towards the serving side.
    def roof(scale):
        yield 5.5, 4.5*scale, 5*scale
        yield 6, 2.25*scale+2.15, 2.5*scale+2.4
        for j in range(11):
            t = 1.35*j/10
            yield 6.5+4*sin(t), 4.3*cos(t), 4.8*cos(t)
        yield 10.7, .75, 1.18
        yield 12.7, .75, 1.18
        yield 13.6, .75, 1.18
        yield 13.9, .71, 1.44

    def stove(_):
        yield .12, .97, 1.55
        yield .87, .97, 1.55
        yield 1, .76, 1.55
        yield 1.64, 1.18, 1.31
        yield 1.77, 1.18, 1.45

    for tag, profile in [('hood', roof), ('kettle', stove)]:
        def section(k):
            u, v = cos(k*pi/16), sin(k*pi/16)
            return [[(x+r*u, y, z+r*v) for r in (a,b)]
                    for y,a,b in profile(1/max(abs(u),abs(v)))]

        for k in range(32):
            rings = [a+b for a,b in zip(section(k), section(k+1))]
            for i, (a,b) in enumerate(zip(rings, rings[1:])):
                if tag == 'hood':
                    if i == 14 and k%4 in (1,2):
                        continue
                    role = ('faience' if i in (1,12,15) else 'bath_cap' if 2 <= i < 12
                            else 'wall' if i == 0 else 'flue')
                else:
                    if i == 0 and 14 <= k < 18:
                        continue
                    role = ('flue','column_base','cauldron','cauldron')[i]
                m.mesh(role, hull(a+b), **{tag:(x,z,k,i)})
    # Dished iron bowl bottom above the firing void.
    m.mesh('cauldron', hull([(x+.76*cos(k*pi/16), 1, z+.76*sin(k*pi/16))
                           for k in range(32)]+[(x,.79,z)]), basin_key=(x,z))


def imaret(mosque):
    m = copy(mosque)
    m.T, m.pitch = 1, .44
    for j in range(31):
        m.row('paving','x',34.25,j-28.4,26.5,1,0,.12)
    for x,z in BAYS:
        hearth(m,x,z)
    for j in range(4):
        z = -28.4+10*j
        for x in (32,42):
            lights = Lights(.12)
            for u in (-2.6,2.6):
                lights.arch(u,.84,.12 if j in (1,2) else 1.4,3,.28,
                            f'aisle.{j}.{x}.{u}', 'door_arch' if j in (1,2) else 'window_arch')
            m.wall('wall','x',x,z,10,.12,5.5,lights)
        for x in (27,37,47):
            if x != 37:
                m.row('wall','z',z,x+(.25 if x==47 else -.25),1,.5,.12,5.5)
    for j,z in enumerate(ROWS):
        for x in (27,37,47):
            lights = Lights(.12)
            lights.arch(0,1.14,.12,2.9,.32,f'soup.{x}.{j}','door_arch')
            for s in (-1,1):
                lights.arch(s*3,.88,1,2.7,.26,f'hatch.{x}.{j}.{s}','window_arch')
                if x == 27:
                    m.row('column_base','z',z+s*3,26.1,2,.8,.12,.9)
                    m.row('faience','z',z+s*3,26.1,2,.8,.9,1)
            m.wall('wall','z',z,x,9,.12,5.5,lights)

    # Nine arched lights on the queue side carry a thirty-ring barrel.
    lights = Lights(.12)
    for i in range(9):
        lights.arch((i-4)*10/3,1.25,.12,3,.3,f'queue.{i}','door_arch')
    m.wall('wall','z',-13.4,21.5,31,.12,5.5,lights)
    for i in range(30):
        m.arch('door_arch','x',24.25,i-27.9,2.25,5.5,.45,f'porch.soup.{i}',thick=1)


def intact(ps):
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')}
    if not {'soup.gate', *(f'queue.{i}' for i in range(9)),
            *(f'porch.soup.{i}' for i in range(30)),
            *(f'soup.{x}.{j}' for x in (27,37,47) for j in range(3)),
            *(f'aisle.{j}.{x}.{u}' for j in (1,2) for x in (32,42) for u in (-2.6,2.6))} <= keys:
        return False
    for tag,n in [('hood',16),('kettle',4)]:
        required = {(x,z,k,i) for x,z in BAYS for k in range(32) for i in range(n)
                    if not (i==14 and k%4 in (1,2) or tag=='kettle' and i==0 and 14<=k<18)}
        if {tuple(p.parameters[tag]) for p in ps if tag in p.parameters} != required:
            return False
    return {tuple(p.parameters['basin_key']) for p in ps if 'basin_key' in p.parameters} == set(BAYS)


def faults(boxes):
    b = np.asarray(boxes)
    def blocked(lo,hi):
        return np.any(np.all((b[:,0]<hi) & (b[:,1]>lo),axis=1))
    if blocked((9,.13,-24),(25,2.3,-22.8)):
        yield 'gate'
    if blocked((23,.13,-29),(25,2.3,3)):
        yield 'porch'
    for x,z in BAYS:
        if blocked((x-.4,1.8,z-.4),(x+.4,14,z+.4)):
            yield 'draft',x,z
        if blocked((x-2,.2,z-.24),(x,.7,z+.24)):
            yield 'fire',x,z
        for s in (-1,1):
            a = x+2.6*s
            if blocked((a-.55,.13,z-4.4),(a+.55,2.3,z+4.4)):
                yield 'cook',a,z
            if blocked((x-3,.13,z+3*s-.55),(x+3,2.3,z+3*s+.55)):
                yield 'turn',x,z,s
        if blocked((x-8,.13,z-.6),(x-2,2.3,z+.6)):
            yield 'service',x,z
    for x in (29.4,34.6,39.4,44.6):
        if blocked((x-.55,.13,-24),(x+.55,2.3,-3)):
            yield 'aisle',x
