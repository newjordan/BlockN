"""Edo Matoi — imagined fire brigades' muster before the castle. Y up, metres.
Rigid lacquered standards and prescribed three-link silk waves, not cloth physics.
"""
import numpy as np
from . import renritsu
from .garan import gallery, place
from .kiso_kujaku import turned
from .woolhall import block, cut_stock

SITES = [(20+11*i,15-abs(i),-31+2*abs(i)) for i in range(-4,5)]
RAYS = 16
LINK = 1.65


def vertical(a,b,r,hole=None):
    m = turned(a,b,r,hole)
    m.vertices[:,1:] = m.vertices[:,[2,1]]*[1,-1]
    return m


def keeper(w=.08):
    """Square neck on the journal, thrust cap and two parallel through keys."""
    xs = [-.69,-.24,.24,.69]
    ys = [.46,.78-w,.78+w,1.1]
    zs = [-.69,-.24,-.12-w,-.12+w,.12-w,.12+w,.24,.69]
    for neck in (True,False):
        def keep(i,j,k):
            return ((i==1 and 0<k<6)==neck and not(j==1 and k in (2,4)))
        yield 'neck' if neck else 'thrust',cut_stock(xs,ys,zs,keep)
    for z in (-.12,.12):
        yield 'key',block(-.84,.84,.78-w,.78+w,z-w,z+w)


def standard(height):
    yield 'mast',vertical(-height+.6,-.46,.32)
    yield 'foot',vertical(-height,-height+.6,1.3)
    yield 'seat',vertical(-.46,-.23,.78)
    yield 'journal',vertical(-.23,.46,.4)
    yield from keeper()
    for i in range(3):
        yield 'gold',vertical(1.1+i*.28,1.38+i*.28,.64-.13*i)
    for j in range(12):
        yield 'binding',vertical(-height+1+j*.65,-height+1.14+j*.65,.36,.32)


def groups():
    for bay,site in enumerate(SITES):
        hub = [('rotor',vertical(-.23,.44,.94,.406)),('hoop',vertical(-.16,.16,2.18,2.02))]
        rays = []
        for i in range(RAYS):
            a = i*2*np.pi/RAYS
            d = np.array([np.cos(a),0,np.sin(a)])
            def radial(role,m):
                m.vertices[:,[0,2]] = m.vertices[:,[0,2]] @ [[d[0],d[2]],[-d[2],d[0]]]
                return role,m
            hub.append(radial('spoke',block(.93,2.03,-.11,.11,-.09,.09)))
            for k in range(3):
                p = np.array(site)+2.1*d-[0,.16+k*LINK,0]
                color = ('scarlet','indigo','teal')[bay%3] if (i+k)%2 else 'silk'
                rays.append((p,[radial(color,block(-.025,.025,-LINK+.14,0,-.31,.31)),
                                radial('gold',block(-.025,.025,-LINK,-LINK+.14,-.31,.31))]))
        yield np.array(site),hub
        yield from rays


def parade():
    for pivot,parts in groups():
        for role,m in parts:
            yield role,m.apply_translation(pivot)


def members():
    yield from renritsu.members()
    yield 'earth',block(-31,71,-.6,0,-40,-14)
    yield from place(gallery(-48,48),20,-37)
    for x,h,z in SITES:
        for role,m in standard(h):
            yield role,m.apply_translation([x,h,z])
        for j in range(18):
            a = -22+j*.44
            for k in range(11):
                u = x-5.5+k
                yield 'tread' if k==5 else 'bench',block(u,u+.99,0,.25*(j+1),a,a+.43)
    yield from parade()
