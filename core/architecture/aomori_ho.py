"""Aomori Hō — imagined lantern regatta. Metres, Y up, audience at -Z.
A descending nine-tooth comb spreads the phoenix train. Each round tooth
runs along a straight through-slot; the lift is prescribed, not dynamic.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, ukai
from .nagoya_enso import beam, rod
from .hikone_kaidan import journal
from .kigumi import block
from .takayama_shishi import oval

SITES = [(18+22*i,4,-21-11*j-abs(i)) for j in range(3) for i in range(-2,3)]
TEETH = range(-4,5)


def slot(r=.065):
    # Map concentric rings to nested rectangular boundaries with flat ends.
    m = journal(-.08,.08,r+.003,.4)
    v = m.vertices
    v[:] = v[:,[1,2,0]]
    xy = v[:,:2]
    size = abs(xy).max(1)
    outer = size>.3
    xy /= size[:,None]
    xy[outer] *= [.16,1.735]
    xy[~outer] *= [r+.003,1.575]
    return m.apply_translation([0,2.675,0])


def feather(i,r=.065):
    foot = beam(0,0,r)
    foot.vertices[foot.vertices[:,1]>.159,1] = .94
    yield 'ankle',foot
    yield 'slot',slot(r)
    h = 8.8-.45*abs(i)
    yield 'shaft',block(-.089,.089,4.41,h,-.08,.08)
    for k in range(7):
        y = 4.48+k*(h-4.75)/7
        for s in (-1,1):
            yield ('beni' if k%2 else 'gold'),ukai.rod((0,y,0),(s*(.34+.045*k),y+.49,0),.073)
    yield oval('jade',[0,h,0],[.56,.98,.18])
    yield oval('gold',[0,h,-.12],[.42,.74,.14])
    yield oval('indigo',[0,h,-.22],[.32,.55,.1])
    yield oval('lantern',[0,h,-.31],[.2,.32,.08])


def comb(r=.065):
    yield 'comb',beam(8,.23,r).apply_translation([-4.8,0,0])
    for i in TEETH:
        x = i*1.2
        yield 'tooth',rod(x,-.11,.31,r)
        yield 'button',rod(x,-.16,-.11,.121)
    for s in (-1,1):
        yield 'runner',block(*sorted([s*4.96,s*5.36]),-.16,.16,.15,.39)
        shoe = beam(0,0,.088).apply_transform(rotation_matrix(np.pi/2,[1,0,0]))
        yield 'shoe',shoe.apply_translation([s*5.2,0,.55])


def ship():
    for role,m in ukai.boat(0):
        if role in ('sole','strake','seat','transom'):
            yield role,m.apply_transform(rotation_matrix(-np.pi/2,[0,1,0])).apply_translation([7.45,-4,0])
    yield 'sill',block(-5.52,5.52,-.49,-.16,.15,.31)
    for i in TEETH:
        x = .7*i
        yield 'bearing',beam(0,.23).apply_translation([x,0,0])
        yield 'peg',rod(x,-.11,.31,.065)
        yield 'cap',rod(x,-.16,-.11,.12)
        yield 'mast',block(x-.09,x+.09,-4.2,-.49,.15,.31)
    for s in (-1,1):
        yield 'guide',ukai.rod((s*5.2,-3.63,.55),(s*5.2,3.8,.55),.088)
        yield 'stay',ukai.rod((s*5.2,3.79,.55),(s*3.6,-3.3,1.36),.09)
        for k in range(10):
            x = s*(.3+.5*k)
            yield 'stile',block(x-.035,x+.035,-3.22,-2.32,-1.43,-1.36)
            yield oval('lantern',[x,-2.12,-1.4],[.206,.31,.206])
        yield oval('beni',[s*1.04,.08,-1],[1.06,.57,.33])
        for k in range(6):
            yield 'gold',ukai.rod((s*(.48+.26*k),.23,-1.1),(s*(1.23+.35*k),1.75-.15*k,-1.13),.11)
        yield oval('ink',[s*.25,2.29,-1.81],[.09,.12,.09])
    yield 'mast',block(-.14,.14,-4.2,0,-1.16,-.92)
    yield oval('beni',[0,.12,-1.08],[.89,1.33,.76])
    yield oval('gold',[0,1.34,-1.23],[.41,1,.42])
    yield oval('beni',[0,2.24,-1.36],[.59,.57,.56])
    yield 'gold',ukai.rod((0,2.19,-1.74),(0,1.92,-2.54),.19)
    for i in (-1,0,1):
        yield 'lantern',ukai.rod((0,2.64,-1.34),(.42*i,3.52-.26*abs(i),-1.21),.095)


def fixed():
    yield from renritsu.members()
    yield 'water',block(-40,76,-1,0,-51,-12)
    for site in SITES:
        for role,m in ship():
            yield role,m.apply_translation(site)


def groups(t):
    for j,site in enumerate(SITES):
        lift = 2.4-.95*np.cos(np.pi*t/5+.8*(j-2))
        yield site+np.column_stack([0*t,lift,0*t]),0,None,comb()
        for i in TEETH:
            p = np.broadcast_to(np.array(site)+[.7*i,0,0],(len(t),3))
            yield p,0,-np.arctan2(.5*i,lift),feather(i)


def members():
    yield from fixed()
    for p,_,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(0 if a is None else a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
