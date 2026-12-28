"""Mino ceremonial paper palace. Conjectural common-arbor rocking moulds, Y up."""
from math import sin
import numpy as np
import trimesh
from .kigumi import block, sori, wedged_bent, tokyo


def sleeve(width, inner, outer, square_in=False, square_out=False):
    """Concentric stock along X. Preserve corresponding flats across the square drive."""
    m = trimesh.creation.annulus(r_min=inner,r_max=outer,height=width,sections=48)
    p = m.vertices[:,:2]
    inside = np.linalg.norm(p,axis=1)<(inner+outer)/2
    for mask,r,square in ((inside,inner,square_in),(~inside,outer,square_out)):
        if square:
            p[mask] *= r/np.abs(p[mask]).max(axis=1)[:,None]
    m.vertices[:] = m.vertices[:,[2,0,1]]
    return m


def row(angle):
    if abs(angle)>.16:
        raise ValueError('mould stroke exceeded')
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])

    def swing(m,x=0):
        return m.apply_transform(turn).apply_translation([x,3.6,0])

    yield 'arbor',swing(block(-7.6,7.6,-.14,.14,-.14,.14))
    for x in (-7,7):
        yield 'journal',swing(sleeve(.64,.14,.26,True),x)
        yield 'bearing',sleeve(.56,.265,.41,False,True).apply_translation([x,3.6,0])
        yield 'standard',block(x-.28,x+.28,0,3.19,-.41,.41)
    for x in (-4.4,0,4.4):
        yield 'vat',block(x-2,x+2,0,.16,-1.6,1.6)
        yield 'pulp',block(x-1.86,x+1.86,.16,.86,-1.46,1.46)
        for s in (-1,1):
            a = x+1.58*s
            yield 'socket',swing(sleeve(.2,.14,.27,True,True),a)
            yield 'sling',swing(block(a-.1,a+.1,-2.45,-.27,-.14,.14))
            yield 'batten',swing(block(a-.1,a+.1,-2.57,-2.45,-.95,.95))
            yield 'vat',block(x-2,x+2,.16,1,s*1.53-.07,s*1.53+.07)
            yield 'vat',block(x+s*1.93-.07,x+s*1.93+.07,.16,1,-1.46,1.46)
        for j in range(60):
            z = -.93+j*.031
            yield 'reed',swing(block(x-1.72,x+1.72,-2.61,-2.57,z,z+.027))


def lantern(r,h,base):
    head = h+(6 if base else 3)
    for z in range(-r,r+1,2):
        yield from wedged_bent(r,z,h,head)
        for s in (-1,1):
            yield from tokyo(s*r,head,z,s)
            if z<r and not (base and -2<=z<2):
                for j in range(5):
                    a = z+.2+j*.32
                    yield 'paper',block(s*r-.04,s*r+.04,h+.25,head-1,a,a+.29)
                    yield 'renji',block(s*r-.06,s*r+.06,h+.25,head-1,a+.29,a+.32)
        if abs(z)==r:
            for x in range(2-r,r,2):
                if base and abs(x)<3:
                    continue
                yield 'pier',block(x-.16,x+.16,h,head-1,z-.16,z+.16)
                for j in range(5):
                    a = x+.16+j*.336
                    if a<r-.52 and (not base or abs(a)>3):
                        yield 'paper',block(a,a+.3,h+.25,head-1,z-.04,z+.04)
                        yield 'renji',block(a+.3,a+.336,h+.25,head-1,z-.06,z+.06)
    y = head+1.12
    for s in (-1,1):
        yield 'keta',block(s*r-.24,s*r+.24,head+.64,y-.18,-r-.6,r+.6)
        yield 'lintel',block(-r,r,head-1,head-.85,s*r-.16,s*r+.16)
    for role,m in sori(r+2,r+2,8 if r>4 else 5.8,4,y,10):
        if role=='taruki':
            # Cut a sloped saddle directly from the underside of each side
            # rafter where its course straddles the longitudinal plate.
            x = abs(m.vertices[:,0])
            if x.min()<r<x.max() and abs(m.vertices[:,2]).max()<r:
                bed = m.copy()
                bed.vertices[[2,3,6,7]] = m.vertices[[0,1,4,5]]
                bed.vertices[[0,1,4,5],1] = y-.18
                yield 'saddle',bed
        yield role,m
    if r==4:
        yield 'spire',block(-.2,.2,y+4,y+6,-.2,.2)
        for i in range(6):
            w = .8-.09*i
            yield 'kusabi',block(-w,w,y+4.2+.27*i,y+4.31+.27*i,-w,w)
    else:
        q = r-6
        for s in (-1,1):
            yield 'transfer',block(s*q-.22,s*q+.22,head-.21,y+4,-q-.2,q+.2)
        yield from lantern(q,y+4,False)


def hall(r):
    yield 'ishi',block(-r-1,r+1,-.86,-.22,-r-1,r+1)
    for j in range(-4*r-4,4*r+4):
        yield 'board',block(-r-1,r+1,-.22,0,j/4,(j+1)/4)
    for j in ((-12,-6,6,12) if r==16 else (-6,0,6)):
        for role,m in row(.16*sin(j+1)):
            yield role,m.apply_translation([0,0,j])
    yield from lantern(r,0,True)


def members():
    yield from hall(16)
    for s in (-1,1):
        for dx,dz in ((s,0),(0,s)):
            for role,m in hall(10):
                if dx:
                    m.vertices[:] = m.vertices[:,[2,1,0]]*[1,1,-1]
                yield role,m.apply_translation([35*dx,0,35*dz])
            for i in range(28):
                a = s*(17.125+i/4)
                yield 'tread',block(a-.125,a+.125,-.25,0,-3,3) if dx else block(-3,3,-.25,0,a-.125,a+.125)
