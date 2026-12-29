"""Sado Kuruma — imagined gold mountain pageant. Polygonal chain drive, Y up."""
import numpy as np
from trimesh.transformations import rotation_matrix
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock, brace
from .bonsho import rod

BAYS = (-24,-12,0,12,24)
STEP = np.pi/6
R = .6/np.sin(STEP/2)


def spindle(w=.13):
    """Square drive trapped by two transverse cheek cotters."""
    yield 'shaft',cut_stock([-3,-1,-.8,.8,1,3],[-.32,-w,w,.32],[-.32,.32],
                            lambda i,j,k: not (i in (1,3) and j==1))
    yield 'hub',cut_stock([-.8,.8],[-.68,-.32,.32,.68],[-.68,-.32,.32,.68],
                          lambda i,j,k: j!=1 or k!=1)
    for s in (-1,1):
        yield 'cotter',block(s*.9-.1,s*.9+.1,-w,w,-.9,.9)


def drum():
    yield from spindle()
    for s in (-1,1):
        yield 'journal',rod((3*s,0,0),(4.45*s,0,0),.31)
        for i in range(12):
            t = rotation_matrix((i+.5)*STEP,[1,0,0])
            x = s*1.45
            yield 'tooth',block(x-.11,x+.11,-.15,.15,.46,R+.12).apply_transform(t)
            m = block(x-.11,x+.11,-1,1,1.83,2.03)
            m.vertices[:,1] *= m.vertices[:,2]*np.tan(STEP/2)
            yield 'rim',m.apply_transform(t)
        yield 'boss',cut_stock([x-.11,x+.11],[-.46,-.32,.32,.46],[-.46,-.32,.32,.46],
                               lambda i,j,k: j!=1 or k!=1)


def scoop():
    yield 'pin',rod((-1.62,0,0),(1.62,0,0),.09)
    for s in (-1,1):
        x = 1.15*s
        yield 'link',block(x-.08,x+.08,0,1.2,-.085,.085)
        yield 'end',block(1*s-.07,1*s+.07,.18,1.02,-.05,.74)
    for i in range(6):
        a = -.93+.31*i
        yield 'board',block(a,a+.31,.18,.26,.05,.74)
        for z in (.05,.66):
            yield 'lacquer' if i%2 else 'sugi',block(a,a+.31,.26,1.02,z,z+.08)
    yield 'gold',block(-.93,.93,.94,1.02,.66,.76).apply_translation([0,.08,0])


def pins(phase):
    # Shift both straight runs laterally with the chord as a tooth enters mesh.
    n = np.floor(phase+.5)
    u = (phase-n)*STEP
    k = (np.arange(42)+n[...,None])%42
    a = np.clip(k-15,0,6)*STEP + np.maximum(k-36,0)*STEP + u[...,None]
    h = 4+1.2*(np.minimum(k,15)-np.clip(k-21,0,15))
    return h+R*np.sin(a),R*np.cos(a)


def poses(x,phase):
    y,z = pins(phase)
    for h in (4,22):
        yield np.stack([phase*0+x,phase*0+h,phase*0],-1),-phase*STEP
    a = np.arctan2(np.roll(z,-1,axis=-1)-z,np.roll(y,-1,axis=-1)-y)
    for i in range(42):
        yield np.stack([phase*0+x,y[...,i],z[...,i]],-1),a[...,i]


def moving():
    for x in BAYS:
        for i,(p,a) in enumerate(poses(x,np.array(0.))):
            for r,m in drum() if i<2 else scoop():
                yield r,m.apply_transform(rotation_matrix(a,[1,0,0])).apply_translation(p)


def members():
    yield 'ishi',block(-42,42,-1,-.2,-20,20)
    for i in range(200):
        x = -40+i*.4
        yield 'board',block(x,x+.4,-.2,0,-17,17)
    for x in BAYS:
        for s in (-1,1):
            a = x+4*s
            for lo,hi in [(0,3.68),(4.32,21.68),(22.32,28)]:
                yield 'mast',block(a-.36,a+.36,lo,hi,-.64,.64)
            for h in (4,22):
                for b in (-.48,.48):
                    yield 'bearing',block(a-.36,a+.36,h-.32,h+.32,b-.16,b+.16)
            for h in range(4,28,4):
                yield 'tie',block(a-.18,a+.18,h-.48,h-.12,.64,8)
                yield 'brace',brace(0,h-3,0,7.36,2.52).apply_transform(rotation_matrix(-np.pi/2,[0,1,0])).apply_translation([a,0,.64])
        yield 'tie',block(x-6,x+6,28,28.5,-.45,.45)
    # Stepped audience gallery.
    for j in range(16):
        z,h = -5-j*.72,j*.42
        yield 'step',block(-34,34,0,h+.32,z-.72,z)
        for k in range(78):
            a = -33+k*.85
            yield 'seat',block(a,a+.74,h+.32,h+.43,z-.61,z-.11)
    for b,h,run,rise in [(16,10,6,3),(12,19,6,3),(8,29,9.98,7)]:
        a = b+22
        for s in (-1,1):
            z = b*s
            for x in range(-a,a+1,4):
                yield 'mast',block(x-.21,x+.21,0,h,z-.21,z+.21)
                yield from tokyo(x,h,z,s)
                if x<a:
                    yield 'brace',brace(x,h-5,z,4,4)
            yield 'plate',block(-a,a,h+.64,h+.94,z-.19,z+.19)
            for y in (h-1.75,h-.42):
                yield 'lacquer',block(-a,a,y,y+.18,z-.27,z+.27)
            for x in np.arange(-a,a,.24):
                yield 'gold',block(x,x+.06,h-1.57,h-.42,z-.05,z+.05)
            for c in range(-b+4,b,4):
                yield 'mast',block(s*a-.2,s*a+.2,0,h,c-.2,c+.2)
                yield 'tie',block(s*a-.15,s*a+.15,h-.2,h+.2,c-4,c+4)
        yield from sori(a+2,b+2,run,rise,h+.4,rows=13)
    yield 'ridge',block(-23,23,36.4,37,-.3,.3)
    yield from moving()
