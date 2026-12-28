"""The Seven Keys han: two ranks of stables under private sleeping cells."""
from copy import copy
from math import cos, sin, pi

import numpy as np

from .coursed import Lights, hull

Z = -23.4
BAYS = range(43, 80, 6)
SIDES = (-1, 1)


def toll(m):
    for s in SIDES:
        door = Lights(.12)
        door.arch(0, 2.6, .12, 4.62, .47, f'toll.{s}', 'door_arch')
        m.wall('wall', 'z', Z, 34+5*s, 11, .12, 9, door)
        lights = Lights(.12)
        for i in (-2, 2):
            lights.arch(i, .66, 2, 4.17, .28, f'clerk.{s}.{i}', 'window_arch')
        m.wall('wall', 'x', 34, Z+5*s, 9, .12, 9, lights)
        m.row('column_base', 'x', 34, Z+3.8*s, 5, 1.4, .12, 1.13)
    # Project each bed from the bearing square towards a circular lantern.
    def edge(k, j):
        u, v = cos(k*pi/24), sin(k*pi/24)
        f = (1-j/5)/max(abs(u), abs(v))+j/5
        return [(34+r*u*f, 9+j*.4, Z+r*v*f) for r in (4.5, 5.5)]
    for k in range(48):
        for j in range(5):
            pts = [p for a in (k,k+1) for b in (j,j+1) for p in edge(a,b)]
            m.mesh('wall', hull(pts), toll_sail=(k,j))
    lights = [(k*pi/6,11.4,.56,12.6,.23,f'han.light.{k}') for k in range(12)]
    m.curved('wall', (34,Z), 5.4, 11, 14, lights=lights, thick=.85)
    top, r = m.dome('bath_cap', (34,Z), 14, 5.25, .55, toll_cap=True)
    m.add('faience', (34,top+.16,Z), (2*r,.32,2*r), crown_plug=True)
    m.add('finial', (34,top+.92,Z), (.22,1.2,.22))


def wing(m, s):
    for floor in (0, 1):
        base = .12+5.4*floor
        for x in BAYS:
            name = f'han.{s}.{floor}.{x}'
            for offset, radius, spring, sill in [(12,2.33,2.25,0),(16,.86 if floor else 1.68,2.25,0),
                                                  (22,.62,2.7,1.36)]:
                light = Lights(base)
                light.arch(0,radius,base+sill,base+spring,.32,f'{name}.{offset}',
                           'window_arch' if sill else 'door_arch')
                m.wall('wall','x',x,Z+s*offset,6,base,base+5,light)
            # Back-to-front barrels; one deep partition serves adjacent keys.
            for i in range(5):
                m.arch('flue','x',x,Z+s*(17+i),2.55,base+2.08,.37,f'{name}.ring.{i}',thick=1)
            for i in range(10):
                m.row('gallery_roof' if floor else 'paving','x',x,Z+s*(12+i),6,1,base+5,base+5.4)
            if floor:
                m.row('column_base','z',Z+s*19,x-1.78,3,1.2,base,base+.52,divan=x*s)
                for i in (-1,1):
                    m.row('faience','x',x+i*2,Z+s*11.62,1.4,.24,base,base+.86)
                if x != 61:
                    m.row('column_base','x',x,Z+s*11.62,2.6,.24,base,base+.86)
            else:
                for i in (-1,1):
                    m.row('column_base','z',Z+s*19,x+i*2,3,.85,base,base+.84)
        for x in range(40,83,6):
            m.row('wall','z',Z+s*19,x,5,.9,base,base+2.08)
            if x in (40,82):
                m.row('wall','z',Z+s*14,x,3,.9,base,base+5)
        m.row('faience','x',61,Z+s*22,42,1,base+5,base+5.4)
    # Stair rises along the arcade, then turns through the central opening.
    for n in range(30):
        x, y = 50.67+.34*n, .12+.18*(n+1)
        m.row('wall','z',Z+s*7.3,x,2.4,.34,.12,y-.15)
        for i in (-1,1):
            m.add('column_base',(x,y-.075,Z+s*7.3+i*.6),(.34,.15,1.2),han_step=(s,n,i))
    m.row('wall','z',Z+s*7.3,61.45,2.4,1.5,.12,5.52)
    m.row("paving","z",Z+s*10,61.45,3,1.5,5.14,5.52)


def feeder(m):
    for i in range(7):
        x = 77+6*i
        m.row('wall','z',Z,x,2,1.2,.12,3.5)
        if i < 6:
            for s in SIDES:
                m.arch('door_arch','x',x+3,Z+s*.5,2.4,3.5,.6,f'han.feed.{i}.{s}',thick=1)
    for n in range(39):
        x = 74.5+n
        for s in SIDES:
            m.add('faience',(x,6.72,Z+s*.5),(1,.44,1),channel=(n,s))
            m.add('wall',(x,7.32,Z+s*.84),(1,.76,.32))
    for s in SIDES:
        m.row('column_base','x',74,Z+s*1.84,4,.32,.12,1.2)
        m.row('column_base','z',Z,74+s*1.84,3.36,.32,.12,1.2)


def karavan(mosque):
    m = copy(mosque)
    m.T, m.pitch = 1, .45
    for i in range(-22,23):
        m.row('paving','x',61,Z+i,43,1,0,.12)
        if abs(i)<=5:
            m.row('paving','x',30.25,Z+i,18.5,1,0,.12)
        if abs(i)<2:
            m.row('paving','x',98,Z+i,31,1,0,.12)
    toll(m)
    for s in SIDES:
        wing(m,s)
        m.row('wall','z',Z+s*8.5,40,6,1,.12,5.52)
        m.row('wall','z',Z+s*6.25,82,10.5,1,.12,5.52)
    feeder(m)


def intact(ps):
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')}
    required = {'han.gate','toll.1','toll.-1',*(f'han.feed.{n}.{s}' for n in range(6) for s in SIDES)}
    for s in SIDES:
        for x in BAYS:
            for level in (0,1):
                required.update(f'han.{s}.{level}.{x}.{part}' for part in
                                [12,16,22,*(f'ring.{i}' for i in range(5))])
    if not required <= keys or sum('divan' in p.parameters for p in ps) != 42:
        return False
    for tag, expected in [('han_step',{(s,n,i) for s in SIDES for n in range(30) for i in SIDES}),
                          ('toll_sail',{(k,j) for k in range(48) for j in range(5)}),
                          ('channel',{(n,s) for n in range(39) for s in SIDES}),('crown_plug',{True}),
                          ('divan',{s*x for s in SIDES for x in BAYS})]:
        if {p.parameters[tag] for p in ps if tag in p.parameters} != expected:
            return False
    return True


def faults(boxes):
    b = np.asarray(boxes)
    def hit(x,y,z,w,d,h=2):
        return np.any(np.all((b[:,0] < (x+w,y+h,Z+z)) & (b[:,1] > (x-w,y,Z+z-d)),axis=1))
    if hit(44,.13,.6,27,.6*2) or hit(50,.13,1.8,21,3.6,4):
        yield 'toll'
    if hit(93,6.95,.53,18.98,1.06,.6) or hit(73.6,1.21,.5,.36,1,6):
        yield 'water'
    for s in SIDES:
        if hit(61,.13,s*10+.85,18.6,1.7,3.6):
            yield 'camel road',s
        for n in range(30):
            if hit(50.67+.34*n,.13+.18*(n+1),s*7.3+.6,.16,1.2):
                yield 'stair',s,n
        if hit(61.4,5.53,s*10.5+3.8,.54,7.6) or hit(61,5.53,s*14+.6,18.6,1.2):
            yield 'gallery',s
        for x in BAYS:
            if hit(x,.13,s*15+5,.62,10,3.22) or hit(x,5.53,s*17+3,.62,6):
                yield 'room',s,x
