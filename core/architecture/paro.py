"""Paro-inspired cliff retreat. Three temples above one another, Y up, front +Z.
The side-loaded console is a carpentry study, not a surveyed historical detail.
"""
from .kigumi import block, sori
from .woolhall import cut_stock


def console():
    """Two undercut T hooks slide in across the grain before driving the drift."""
    for level,(role,end) in enumerate(zip(('heel','knuckle','reach'),(1.2,2,3))):
        base = .5*level-1.5
        ys = [base+d for d in (0,.12,.24,.5,.62,.74)]
        zs = [-3,-.6,-.4,.3,.5,.7,.9,1.1,1.3,1.5,1.7,3]

        def keep(i,j,k):
            if i==1 and k==1:
                return False
            def hook(row,neck):
                return (row==0 and k==neck) or (row==1 and abs(k-neck)<=1)
            if j>=3:
                return level<2 and hook(j-3,4+4*level)
            return not (level and hook(j,4*level))

        yield role,cut_stock([-.3,-.1,.1,.3],ys,[z for z in zs if z<end]+[end],keep)
    yield 'drift',block(-.1,.1,-1.68,.16,-.6,-.4)


AXES = range(-12,13,3)


def gallery(upper):
    for x in AXES:
        for role,m in console():
            yield role,m.apply_translation([x,0,0])
        yield "pillar",block(x-.2,x+.2,.16,5 if upper else 3.5,-2.3,-1.7)
        for z in (-10,-6,2.7):
            yield 'pillar',block(x-.18,x+.18,.16,4.5,z-.18,z+.18)
            for j in range(3):
                w = .32+.23*j
                yield 'capital',block(x-w,x+w,4.5+.1*j,4.6+.1*j,z-.26,z+.26)
        for a,b in ((-11,-10.22),(-9.78,-6.22),(-5.78,-3)):
            yield 'joist',block(x-.16,x+.16,4.8,5,a,b)
    for z in (-10,-6):
        yield 'lintel',block(-12.6,12.6,4.8,5,z-.22,z+.22)
    for i in range(56):
        z = -11+i*.25
        if i in (41,42):
            edges = [-12.5]+[u for x in AXES for u in (x-.1,x+.1)]+[12.5]
            spans = zip(edges[::2],edges[1::2])
        else:
            spans = [(-12.5,12.5)]
        for a,b in spans:
            yield 'board',block(a,b,0,.16,z,z+.25)
    for x in range(-12,12,3):
        yield 'lintel',block(x+.3,x+2.7,4.8,5,2.48,2.92)
        yield 'rail',block(x+.18,x+2.82,1.2,1.36,2.62,2.78)
        for j in range(11):
            u = x+.3+.24*j
            yield 'spindle',block(u-.04,u+.04,.16,1.2,2.66,2.74)
            yield 'gold',block(u-.09,u+.09,.59,.77,2.61,2.79)
        if x not in (-3,0):
            yield 'panel',block(x,x+3,.16,1,-.15,.15)
            for j in range(15):
                u = x+j*.2
                yield 'screen',block(u,u+.08,1,3.5,-.08,.08)
        for j in range(6):
            u = x+j*.5
            yield 'frieze',block(u,u+.5,3.5,5,-.2,.2)
            yield 'gold',block(u+.1,u+.4,3.78,4.6,.2,.27)
            yield 'paint',block(u+.15,u+.35,3.89,4.49,.27,.31)
    for s in (-1,1):
        yield 'plaster',block(s*12.35-.15,s*12.35+.15,.16,5,-10.6,0)
    yield 'plaster',block(-12.5,12.5,.16,5,-11,-10.6)
    yield 'altar',block(-5,5,.16,1.2,-9,-7)
    for i in range(-4,5):
        for j,w in enumerate((.5,.42,.3,.22,.08)):
            yield 'gold',block(i-w,i+w,1.2+.4*j,1.6+.4*j,-8-w,-8+w)


def hall():
    for h in (0,5):
        for role,m in gallery(h==5):
            yield role,m.apply_translation([0,h,0])
    for y,a,b in ((10.4,15,9),(14,6,3.5)):
        for role,m in sori(a,b,b-.25,2.2,y,rows=16):
            yield role,m.apply_translation([0,0,-4])
        yield 'gold',block(-a+b-.25,a-b+.25,y+2.2,y+2.56,-4.25,-3.75)
    for x in AXES:
        yield 'truss',block(x-.2,x+.2,10,10.4,-12.5,4.5)
        yield 'king',block(x-.15,x+.15,10.4,12.6 if abs(x)<=6 else 10.8,-4.15,-3.85)
    for x in (-4,4):
        for z in (-6,-2):
            yield 'lantern',block(x-.2,x+.2,11.9,14.6,z-.2,z+.2)
    for i in range(9):
        w = .7-.075*i
        yield 'gold',block(-w,w,16.56+.26*i,16.82+.26*i,-4-w,-4+w)


def members():
    for n in range(3):
        origin = (0,14*n,-20*n)
        for role,m in hall():
            yield role,m.apply_translation(origin)
        for x in AXES:
            yield 'sleeper',block(x-.25,x+.25,-1.5,0,-11,-3).apply_translation(origin)
        for i in range(-9,9):
            for j in range(6+7*n):
                y = -13.5+2*j
                face = -.8-.23*((i*7+j*3)%6)
                yield 'ishi',block(i*2,i*2+2,y,y+2,-20-20*n,face-20*n)
        for s in (-1,1):
            x = s*16
            yield 'landing',block(min(s*12.5,x+s),max(s*12.5,x+s),0,.16,1.5,2.5).apply_translation(origin)
            yield 'prop',block(x-.2,x+.2,-1.5,0,1.6,2.4).apply_translation(origin)
            if n<2:
                for u in (x-.75,x+.75):
                    beam = block(u-.1,u+.1,-.3,.16,-17.5,1.5)
                    beam.vertices[:,1] += (1.5-beam.vertices[:,2])*14/19
                    yield 'stringer',beam.apply_translation(origin)
                for j in range(80):
                    z = 1.5-.2375*j
                    y = .16+.175*(j+1)
                    yield 'tread',block(x-1,x+1,y-.175,y,z-.2375,z).apply_translation(origin)
                    if j%4==0:
                        yield 'prop',block(x-.2,x+.2,-1.5,y-.175,z-.2375,z).apply_translation(origin)
