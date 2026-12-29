"""Uji tea auction riverfront. Speculative cable tramways, metres Y up."""
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .woolhall import cut_stock, brace


def taper(m):
    # Matching driven pins and mortises: wider at the head.
    for p in m.vertices:
        if abs(p[0]) < .3:
            p[0] *= 1+.35*p[1]
    return m


def jaw():
    """Split at the track centre. Two tapered through pins flank the cable shoe."""
    for role,y in [('sole',[-.6,-.18,0]),('lid',[0,.18,.6])]:
        m = cut_stock([-.72,-.16,.16,.72],y,[-1,-.77,-.51,-.22,.22,.51,.77,1],
                      lambda i,j,k: not (i==1 and k in (1,5) or k==3 and y[j]>=-.18 and y[j+1]<=.18))
        yield role,taper(m)
    for s in (-1,1):
        yield 'pin',taper(cut_stock([-.16,.16],[-.74,-.6,-.18,0,.18,.6,.84],
                                   [.64*s-.13,.64*s+.13],lambda *a: True))


def ferry(offset):
    if abs(offset)>16:
        raise ValueError('past landing')
    for z in (-3,3):
        yield 'track',block(-22,22,13.82,14.18,z-.22,z+.22)
        for x in (offset-3,offset+3):
            for role,m in jaw():
                yield role,m.apply_translation([x,14,z])
            yield 'hanger',block(x-.16,x+.16,2.4,13.4,z-.16,z+.16)
            for s in (-1,1):
                yield 'knee',brace(x,10,z,offset-x,3.4).apply_translation([0,0,.26*s])
        yield 'beam',block(offset-4,offset+4,2.4,2.8,z-.2,z+.2)
        yield 'red',block(offset-4,offset+4,4,4.2,z-.12,z+.12)
        for i in range(-15,16):
            yield 'pale',block(offset+i/4-.04,offset+i/4+.04,3,4,z-.05,z+.05)
    for i in range(-20,20):
        yield 'plank',block(offset+i/5,offset+i/5+.2,2.8,3,-3.6,3.6)
    for x in (-2,0,2):
        for z in (-1,1):
            yield 'chest',block(offset+x-.75,offset+x+.75,3,4.25,z-.72,z+.72)
            yield 'gold',block(offset+x-.78,offset+x+.78,4.25,4.36,z-.75,z+.75)


def pavilion(levels):
    yield 'ishi',block(-8,8,-1,2.7,-10,10)
    for i in range(-50,50):
        yield 'board',block(-8,8,2.7,3,i/5,i/5+.2)
    for j in range(levels):
        r,h = 6-3*j,16+8*j
        foot = 3 if not j else h-5
        if j:
            yield 'floor',block(-4,4,18.7,19,-5,5)
        for z in range(-r,r+1,3):
            yield from wedged_bent(r,z,foot,h)
            for s in (-1,1):
                yield from place(tokyo(z,h,-s*r,-s),0,0,1)
                yield 'knee',brace(r*s,h-4,z,-3*s,3.3)
                if not j:
                    yield 'anchor',block(r*s-.34,r*s+.34,13.6,14.4,z-.36,z+.36)
        for s in (-1,1):
            x = r*s
            yield 'red',block(x-.21,x+.21,h-.28,h,-r-1,r+1)
            yield 'purlin',block(x-.24,x+.24,h+.64,h+.98,-r-1,r+1)
            for i in range(-4*r,4*r):
                if j or s==1 or abs(i+.5)>16:
                    yield 'paper',block(x-.06,x+.06,foot,h-2,i/4,i/4+.25)
                    yield 'renji',block(x-.1,x+.1,foot,h-2,i/4,i/4+.04)
            for y in (h-4,h-2):
                yield 'red',block(x-.13,x+.13,y,y+.16,-r,r)
            for i in range(-4*r,4*r):
                yield 'screen',block(i/4,i/4+.235,foot,h-3,r*s-.08,r*s+.08)
            if not j:
                for z in (-5,5):
                    yield 'cord',block(x-.04,x+.04,10,h,z-.04,z+.04)
                    yield 'lantern',block(x-.4,x+.4,8,10,z-.4,z+.4)
        if j+1<levels:
            yield from sori(8,9,4,2.4,16.6,10)
            for x in (-3,3):
                yield 'king',block(x-.2,x+.2,3,18.7,-.2,.2)
                yield 'bearer',block(x-.2,x+.2,18.3,18.7,-5,5)
        else:
            yield from sori(r+2,r+3,r+2-.1,5,h+.6,14)
            yield 'ridge',block(-.25,.25,h+5.56,h+6,-1.6,1.6)
            for s in (-1,1):
                yield 'gold',block(-.21,.21,h+6,h+6.8,1.5*s-.17,1.5*s+.17)


def members():
    yield 'water',block(-20,20,-1,0,-53,53)
    for i,z in enumerate(range(-40,41,20)):
        yield from place(ferry((12,-7,0,10,-14)[i]),0,z)
        for s in (-1,1):
            yield from place(pavilion(2-i%2),28*s,z,1-s)
