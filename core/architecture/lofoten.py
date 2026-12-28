"""Lofoten festival naust: a clinker roof turned keel skyward over twin ships."""
import numpy as np
from .garan import place
from .kigumi import block
from .skeidheim import hull
from .woolhall import cut_stock


def knee():
    """Grown crook let into both forks, pinned across the grain at each end."""
    thin = [0,.31,.49,.8]
    long = [0,.31,.49,.8,2.91,3.09,4]
    depth = [-.42,-.16,.16,.42]
    yield 'stave',cut_stock(thin,[0,8,8.91,9.09,12],depth,
                           lambda i,j,k: not (k==1 and j or i==1 and j==2))
    yield 'tie',cut_stock(long+[12],[12+y for y in thin],depth,
                         lambda i,j,k: not (k==1 and i<6 or i==4 and j==1))
    levels = sorted([8.91,9.09,*np.linspace(8,12,17)])
    m = cut_stock(long,levels+[12.31,12.49,12.8],depth[1:3],
                  lambda i,j,k: not (i==1 and levels[j:j+2]==[8.91,9.09]
                                     or i==4 and j==len(levels)))
    # Sweep the inside arris from the post to the soffit; leave both bores square.
    x,y,_ = m.vertices.T
    mask = (x>.8)&(y<12)
    x[mask] = .8+(x[mask]-.8)*(.01+.99*((y[mask]-8)/4)**4)
    yield 'crook',m
    for a,b in ((.4,9),(3,12.4)):
        yield 'trenail',block(a-.09,a+.09,b-.09,b+.09,-.62,.62)


def breadth(t):
    return 12*(1-.35*t-.65*t*t)


def shell(a,b,z,w,offset,thickness):
    m = block(a,b,offset,offset+thickness,z,z+w)
    t,h,_ = m.vertices.T.copy()
    m.vertices[:,0] = breadth(t)+h
    m.vertices[:,1] = 12.8+16*t
    # t runs inward and h outward: reverse the parameter-space winding.
    m.invert()
    return m


def flank():
    joint = list(knee())
    for z in range(-32,33,4):
        for role,m in joint:
            yield role,m.copy().apply_translation([-12,0,z])
        yield 'foot',block(-12.4,-10.8,-.6,0,z-.7,z+.7)
        for j in range(16):
            m = shell(j/16,(j+1)/16,z-.26,.52,-.56,0.56)
            m.vertices[:,0] *= -1
            if j==15:
                top = m.vertices[:,1]>28
                m.vertices[top,1] -= (.24+m.vertices[top,0])/1.6
                m.vertices[top,0] = -.24
            m.invert()
            yield 'futtock',m
        for j in (4,8,12):
            x = -breadth(j/16)+.56
            web = block(x,x+.32,12.8,12.8+j,z-.18,z+.18)
            slope = breadth(j/16)-breadth((j+1)/16)
            web.vertices[web.vertices[:,1]>13,1] += (web.vertices[web.vertices[:,1]>13,0]-x)/slope
            yield 'web',web
        yield 'aisle',block(18,18.55,0,6,z-.26,z+.26)
        m = block(12,19,0,.36,z-.2,z+.2)
        m.vertices[:,1] += 24-m.vertices[:,0]
        yield 'spar',m
    for j in range(16):
        yield 'purlin',shell(j/16,j/16+.0125,-34,68,0,.24)
        for k in range(4):
            a = (4*j+k)/64
            for z in range(-68,68):
                yield ('tar','pine','tar','umber')[k],shell(a,a+1/64,z/2,.496,.24,.12)
    for z in range(-128,128):
        yield 'red',block(18.55,18.7,0,5.65,z/4,z/4+.24)
        m = block(12,19,0,.16,z/4,z/4+.247)
        m.vertices[:,1] += 24.36-m.vertices[:,0]
        yield 'umber',m
    for z in range(-32,32):
        for j in range(24):
            yield 'board',block(8+j*.42,8.414+j*.42,-.2,0,z,z+1)
    for i in range(-48,48):
        x = (i+.5)/4
        t = (np.sqrt(.35**2+2.6*(1-abs(x)/12))-.35)/1.3
        yield 'red',block(x-.12,x+.12,11 if abs(x)<9 else 0,12.8+16*t,-32.6,-32.42)
        if i%4==0:
            yield 'gold',block(x-.06,x+.06,12,12.8+15*t,-32.7,-32.6)
    for s in (-1,1):
        yield 'jamb',block(s*9-.32,s*9+.32,0,11,-32.9,-32.6)
    yield 'lintel',block(-10,10,11,11.6,-32.9,-32.6)
    for j in range(12):
        yield 'crest',block(-.29,.29,28.8+j*.39,29.3+j*.39,-34-j*.31,-33-j*.31)
    yield 'gold',block(-.42,.42,33,34,-39,-36.8)


def members():
    for turn in (0,2):
        yield from place(flank(),0,0,turn)
        yield from place(hull(5),0,0,turn)
    yield 'keelson',block(-.38,.38,28.8,29.5,-34,34)
    for z in range(-32,33,4):
        yield 'king',block(-.24,.24,12.8,28.8,z-.24,z+.24)
    yield 'slip',block(-8,8,-.6,0,-38,38)
