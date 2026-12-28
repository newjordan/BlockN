"""Crow keep and Asahi crossing study. Butterfly-stitched crib piers, Y up."""
from . import tenshukaku
from .garan import place
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock


PIERS = range(-24,25,6)


def flared(mesh):
    x,_,z = mesh.vertices.T
    lip = (abs(z)<.2) & (abs(x)<=.3)
    z[lip] *= 1+abs(x[lip])/.3
    return mesh


def stitch():
    """Two half-wales and a double dovetail dropped from above."""
    for role,xs,outer in [('left',[-2,-.3,0],0),('right',[0,.3,2],1)]:
        yield role,flared(cut_stock(xs,[0,.4],[-.32,-.1,.1,.32],
                                  lambda i,j,k: i==outer or k!=1))
    yield 'butterfly',flared(cut_stock([-.3,0,.3],[0,.4],[-.1,.1],lambda *_: True))


def crib():
    yield 'ishi',block(-2.3,2.3,-2,-1,-4.6,4.6)
    for i in range(15):
        y = .4*i-1
        # Alternate the full-width face each lift, breaking the corner seam.
        for s in (-1,1):
            for role,m in stitch():
                if i%2 and role!='butterfly':
                    x = m.vertices[:,0]
                    x[abs(x)>1] *= .68
                yield role,m.apply_translation([0,y,s*3.68])
            d = 4 if i%2 else 3.36
            for j in range(2):
                x = s*1.68
                yield 'return',block(x-.32,x+.32,y,y+.4,(j-1)*d,j*d)
        yield 'fill',block(-1.36,1.36,y,y+.4,-3.36,3.36)
    yield 'bolster',block(-1,1,5,5.5,-4,4)


def crossing():
    for x in PIERS:
        yield from place(crib(),x,0)
    for x in range(-24,24,6):
        for j in range(-4,5):
            z = j*.85
            yield 'girder',block(x,x+6,5.5,6,z-.19,z+.19)
        for j in range(24):
            u = x+j*.25
            yield 'board',block(u,u+.25,6,6.18,-3.65,3.65)
    for x in range(-24,25,2):
        yield 'tie',block(x-.16,x+.16,10.18,10.54,-3.55,3.55)
        for s in (-1,1):
            z = s*3.25
            yield 'post',block(x-.16,x+.16,6.18,10.18,z-.16,z+.16)
            yield from tokyo(x,10.54,z,s)
            if x==24:
                continue
            for h in (6.35,7.5,9.54,10.06):
                yield 'rail',block(x+.16,x+1.84,h,h+.12,z-.09,z+.09)
            for j in range(9):
                u = x+.28+j*.18
                yield 'renji',block(u-.04,u+.04,6.47,7.5,z-.05,z+.05)
                yield 'gold',block(u-.04,u+.04,9.66,10.06,z-.05,z+.05)
        # Short king posts follow the end hips down to the last bent.
        t = min(1,(26-abs(x))/5)
        yield 'king',block(x-.15,x+.15,10.54,10.82+3*(.48*t+.52*t*t),-.15,.15)
    for s in (-1,1):
        z = 3.57*s
        yield 'keta',block(-24.4,24.4,11.18,11.36,z-.16,z+.16)
    yield from sori(26,5,4.99,3,11,rows=20)
    yield 'ridge',block(-21.1,21.1,14,14.42,-.31,.31)
    for s in (-1,1):
        yield 'gold',block(21*s-.24,21*s+.24,14.42,15,-.24,.24)


def members():
    yield 'river',block(-26,26,-2.3,-2,-11,8)
    yield 'bank',block(-26,26,-2.3,0,8,42)
    for s in (-1,1):
        x = s*28
        yield 'ishi',block(x-2,x+2,-2.3,6.18,-5,8)
        yield 'landing',block(x-4,x-2,6,6.18,-3.65,3.65) if s==1 else block(x+2,x+4,6,6.18,-3.65,3.65)
        for i in range(32):
            yield 'tread',block(x-2,x+2,0,6.18*(32-i)/32,8+i*.35,8+(i+1)*.35)
    yield from crossing()
    yield from place(tenshukaku.members(),0,26)
