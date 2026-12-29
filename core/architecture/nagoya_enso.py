"""Nagoya Ensō — imagined New Year writing dolls. Metres, Y up, front -Z.
Paired inverse-driven pantographs; ink revealed through the paper, not fluid.
"""
import numpy as np
import trimesh
from . import renritsu
from .hikone_kaidan import journal
from .kigumi import block
from .takayama_shishi import oval

SITES = [(20+12*i,0,-23-1.6*abs(i)) for i in range(-4,5)]
L = 1.2
DOTS = 72


def beam(n,z,r=.065):
    """Continuous hinoki blank drilled at n+1 stations, no internal caps."""
    cells = []
    for i in range(n+1):
        m = journal(z-.08,z+.08,r+.003,.4)
        v = m.vertices
        v[:] = v[:,[1,2,0]]
        outer = abs(v[:,:2]).max(1)>.39
        v[outer,:2] *= .4
        for s in (-1,1):
            if 0<=i+s<=n:
                side = v[:,0]*s>.159
                m.update_faces(~side[m.faces].all(1))
                v[side,0] = s*L/2
        cells.append(m.apply_translation([i*L,0,0]))
    m = trimesh.util.concatenate(cells)
    m.merge_vertices()
    return m


def rod(x,a,b,r):
    m = journal(a,b,r)
    m.vertices[:] = m.vertices[:,[1,2,0]]+[x,0,0]
    return m


def lock(x,r=.065):
    yield 'peg',rod(x,-.3,.1,r)
    for z in (-.36,.1):
        yield 'gilt',rod(x,z,z+.06,.11)


def stock(k,r=.065):
    if k==4:
        yield 'handle',rod(0,-.94,.12,r)
        yield 'ferrule',rod(0,.12,.18,.096)
        yield 'sumi',rod(0,.18,.228,.074)
        yield oval('hand',[0,0,-.52],[.23,.18,.2])
        return
    high = k%2
    yield ('rouge' if high else 'cypress'),beam(2 if k in (0,3) else 1,-.2*high,r)
    if not high:
        for i in range(3 if k==0 else 2):
            if i==0 and k==0:
                yield 'pivot',rod(0,-.12,.51,r)
                yield 'gilt',rod(0,-.18,-.12,.13)
            else:
                yield from lock(i*L,r)


def stroke(phi,s):
    return np.stack([s*(3.85+.92*np.sin(phi)),3.7+.92*np.cos(phi),phi*0],axis=-1)


def groups(t):
    for site in SITES:
        for s in (-1,1):
            base = np.broadcast_to(np.add(site,[s,5,0]),(len(t),3))
            tip = site+stroke(t*np.pi/5,s)
            d = tip-base
            mid = np.arctan2(d[:,1],d[:,0])
            spread = s*np.arccos(np.linalg.norm(d,axis=1)/(4*L))
            a,b = mid+spread,mid-spread
            u = L*np.column_stack([np.cos(a),np.sin(a),t*0])
            for k,(p,w) in enumerate([(base,a),(base+u,b),((base+tip)/2,a),(base+2*u,b),(tip,None)]):
                yield p,w,lambda k=k: stock(k)


def moving():
    for p,w,parts in groups(np.array([0.])):
        for role,m in parts():
            if w is not None:
                m.apply_transform(trimesh.transformations.rotation_matrix(w[0],[0,0,1]))
            yield role,m.apply_translation(p[0])
    for i in range(DOTS):
        phi = i*2*np.pi/DOTS
        for site in SITES:
            for s in (-1,1):
                yield 'sumi',rod(0,.229,.239,.088+.033*np.sin(phi)).apply_translation(site+stroke(phi,s))


def booth():
    for s in (-1,1):
        x = s*3.85
        yield 'washi',block(x-1.42,x+1.42,1.6,6.4,.24,.28)
        for y in (1.53,6.47):
            yield 'gilt',journal(x-1.6,x+1.6,.07).apply_translation([0,y,.26])
        for a in (x-1.48,x+1.48):
            yield 'post',block(a-.12,a+.12,0,7,.33,.57)
            for j in range(8):
                yield 'rouge',block(a-.15,a+.15,.8*j+.7,.8*j+.8,.3,.6)
        yield 'lintel',block(x-1.7,x+1.7,7,7.25,.2,.7)
        yield 'sleeve',block(s*1.35-.57,s*1.35+.57,2.4,5.4,.56,1.94)
        yield oval('hair',[s*.34,6.63,-.38],[.13,.052,.06])
    for i in range(32):
        w = 1.67-.023*i
        yield ('gilt' if 15<=i<=18 else 'robe'),block(-w,w,i*.18,i*.18+.18,.51,2.65)
    yield oval('face',[0,6.6,.64],[1.09,1.21,1.06])
    yield oval('hair',[0,7.26,.95],[1.21,.82,1.16])
    yield oval('hair',[0,8.19,1.16],[.52,.42,.56])
    yield oval('rouge',[0,6.14,-.33],[.17,.041,.06])
    for i in range(40):
        x = -6+i*.3
        yield 'board',block(x,x+.3,-.22,0,-2,4)
    for x in range(-5,6,2):
        yield 'joist',block(x-.17,x+.17,-.58,-.22,-2,4)
        for z in (-1,1,3):
            yield 'pile',block(x-.15,x+.15,-2,-.58,z-.15,z+.15)


def members():
    yield from renritsu.members()
    yield 'water',block(-39,79,-2.4,-2,-37,-12)
    for site in SITES:
        for role,m in booth():
            yield role,m.apply_translation(site)
    yield from moving()
