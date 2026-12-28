"""Mountain watershed: three stacked trestles, split reservoirs. Metres, Y up."""
from .garan import place
from .kigumi import block, sori, tokyo
from .uto import bored


def saddle():
    """Six metre module. Opposing half-width laps between two oak ears."""
    yield 'shoe',block(-.92,.92,-.3,0,-.6,.6)
    for side in (-1,1):
        for role,a,b,c,d in [('lap',-.74,3,0,.32),('ear',-.92,.92,.32,.6)]:
            l,r = sorted((side*a,side*b))
            f,h = sorted((side*c,side*d))
            m = bored(l/2,r/2,-.2,.2,f,h,0)
            m.vertices[:,:2] = 2*m.vertices[:,:2]+[0,.4]
            yield role,m
        a,b = sorted((side*.74,side*3))
        yield 'heel',block(a,b,0,.8,min(0,-side*.32),max(0,-side*.32))
    yield 'lock',block(-.08,.08,.32,.48,-.83,.83)


def trestles():
    for x in range(-48,49,6):
        yield 'ishi',block(x-1,x+1,0,.9,-6,6)
        for tier in range(3):
            y = .9+10*tier
            drop = .6 if tier<2 else 0
            radius = 5-tier*1.5
            for s in (-1,1):
                z = radius*s
                yield 'mast',block(x-.42,x+.42,y,y+8.3-drop,z-.42,z+.42)
                yield from ((r,m.apply_translation([x,y+9.2-drop,z])) for r,m in saddle())
                if x<48:
                    for k in (-1,1):
                        u = z+k*.54
                        brace = block(x,x+6,y+.2,y+.63,u-.12,u+.12)
                        brace.vertices[:,1] += (7.4-drop)*(.5+k*(brace.vertices[:,0]-x-3)/6)
                        yield 'shore',brace
                # Short transverse knees against the underside of the cap.
                knee = block(x-.22,x+.22,y+5.1,y+5.6,-radius+.42,-radius+min(radius,2.8))
                knee.vertices[:,1] += (2.7-drop)*(knee.vertices[:,2]+radius-.42)/(min(radius,2.8)-.42)
                if s>0:
                    knee.apply_scale([-1,1,-1])
                    knee.apply_translation([2*x,0,0])
                yield 'knee',knee
            yield 'cap',block(x-.55,x+.55,y+8.3-drop,y+8.9-drop,-radius-1,radius+1)
            if tier<2:
                yield 'transfer',block(x-.55,x+.55,y+9.4,y+10,-radius-.5,radius+.5)


def conduit(length):
    for i in range(length*4):
        x = i/4-length/2
        yield 'board',block(x,x+.25,31.3,31.5,-3.6,3.6)
        if i%3==0:
            yield 'joist',block(x,x+.25,30.9,31.3,-3.6,3.6)
            for s in (-1,1):
                z = 3.45*s
                yield 'picket',block(x,x+.13,31.5,32.7,z-.075,z+.075)
    for s in (-1,1):
        z = 3.45*s
        yield 'rail',block(-length/2,length/2,32.7,32.84,z-.1,z+.1)
        for j in range(6):
            z = 1.6*s
            yield 'lining',block(-length/2,length/2,31.5+.2*j,31.7+.2*j,z-.1,z+.1)
    yield 'water',block(-length/2,length/2,31.5,32.32,-1.5,1.5)


def distributor():
    # Local inlet at -X, opposed outlets on Z.
    yield 'ishi',block(-6,6,0,2,-6,6)
    for s in (-1,1):
        for x in (-5,-4,4,5):
            for z in (4*s,5*s):
                yield 'pillar',block(x-.3,x+.3,2,37,z-.3,z+.3)
            yield from tokyo(x,37,5*s,s)
        yield 'purlin',block(-6,6,37.64,38,5*s-.32,5*s+.32)
        for j in range(4):
            h = 7+j*7
            yield 'girt',block(-5.6,5.6,h,h+.45,5*s+.3,5*s+.65)
            yield 'girt',block(5*s-.32,5*s+.32,h+.45,h+.9,-5.6,5.6)
        yield from place(conduit(12),0,9*s,1)
        for x in (-2,2):
            yield 'outlet',block(x-.25,x+.25,30.3,30.9,min(0,s*15),max(0,s*15))
            for z in (7*s,14*s):
                yield 'pillar',block(x-.3,x+.3,0,30.3,z-.3,z+.3)
        for a,b in [(-6,-1.5),(1.5,3)]:
            yield 'lining',block(a,b,31.5,32.7,2.9*s-.1,2.9*s+.1)
        yield 'lining',block(-6,-5.8,31.5,32.7,2.15*s-.65,2.15*s+.65)
    for z in (-2,2):
        yield "bearer",block(-6,4.3,30.3,30.9,z-.25,z+.25)
        for x in (-5,4):
            yield "pillar",block(x-.3,x+.3,2,30.3,z-.3,z+.3)
    yield 'tank',block(-6,3,30.9,31.5,-3,3)
    yield 'lining',block(2.8,3,31.5,32.7,-2.8,2.8)
    yield 'water',block(-5.8,2.8,31.5,32.32,-2.8,2.8)
    yield 'water',block(-6,-5.8,31.5,32.32,-1.5,1.5)
    for s in (-1,1):
        yield 'water',block(-1.5,1.5,31.5,32.32,2.9*s-.1,2.9*s+.1)
    yield from sori(8,8,7.95,5,37.9,20)


def members():
    yield from trestles()
    yield from conduit(102)
    for s in (-1,1):
        yield from place(distributor(),57*s,0,0 if s>0 else 2)
