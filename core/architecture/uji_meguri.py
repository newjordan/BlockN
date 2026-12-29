"""Uji Meguri — speculative tea grading exchange. Counter-level circular lifts, metres Y up."""
from math import cos, sin, pi, tan
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock
from .kigumi import wedged_bent

BAYS = range(-28,29,14)


def yoke(p=.05):
    """Two shouldered drops pierce a longitudinal bearer; cross drifts lock both."""
    x = [-.26,-.12,.12,.26]
    y = [-1.64,-1.52,-1.3-p,-1.3+p,-1.08,.18]
    z = [-2.36]+[a+d for a in (-2,2) for d in (-.16,-p,p,.16)]+[2.36]
    yield 'bearer',cut_stock(x,y[1:-1],z,lambda i,j,k:
        not (i==1 and k%4!=0 or j==1 and k in (2,6)))
    for a in (-2,2):
        yield 'drop',cut_stock(x,y,[a-.16,a-p,a+p,a+.16],lambda i,j,k:
            j==4 or i==1 and not (j==2 and k==1))
        yield 'peg',block(-.38,.38,-1.3-p,-1.3+p,a-p,a+p)


def tray(i):
    yield from yoke()
    for s in (-1,1):
        yield 'journal',block(-.09,.09,-.09,.09,2.30*s-.14,2.30*s+.14)
    for j in range(14):
        a = (j-7)*.25
        yield 'board',block(-1,1,-1.08,-.98,a,a+.25)
    for s in (-1,1):
        yield 'red',block(.94*s-.06,.94*s+.06,-.98,-.73,-1.75,1.75)
    for j in range(-5,6):
        z = j*.31
        for k in range(-2,3):
            x = k*.34
            yield 'silk',block(x-.16,x+.16,-.98,-.85,z-.15,z+.15)
            yield ('tea','jade','amber')[(i+k)%3],block(x-.13,x+.13,-.85,-.76,z-.12,z+.12)


def pivot(i):
    return (8*cos(i*pi/6),8*sin(i*pi/6),0)


def lift():
    yield 'axle',block(-.36,.36,-.36,.36,-4,4)
    for s in (-1,1):
        z = s*2.6
        for i in range(12):
            cheek = cut_stock([-.32,-.14,.14,.32],[-.32,-.14,.14,.32],
                              [s*2.34-.11,s*2.34+.11],lambda a,b,c: a!=1 or b!=1)
            yield 'gold',cheek.apply_translation([8,0,0]).apply_transform(rotation_matrix(i*pi/6,[0,0,1]))
        for j in range(48):
            turn = rotation_matrix(j*pi/24,[0,0,1])
            for r,w,role in [(7.72,.45,'red'),(8.17,.12,'gold')]:
                m = block(r,r+w,-1,1,z-.15,z+.15)
                m.vertices[:,1] *= m.vertices[:,0]*tan(pi/48)
                yield role,m.apply_transform(turn)
            if j%4==0:
                yield 'shinbashira',block(.8,7.72,-.12,.12,z-.12,z+.12).apply_transform(turn)
            m = block(.35,.8,-1,1,z-.18,z+.18)
            m.vertices[:,1] *= m.vertices[:,0]*tan(pi/48)
            yield 'sill',m.apply_transform(turn)
    for i in range(12):
        for role,m in tray(i):
            yield role,m.apply_translation(pivot(i))


def roof(x,z):
    return 30-.62*x+.013*x*x+max(0,abs(z)-36)**2*.035


def members():
    for z in BAYS:
        for s in (-1,1):
            a = z+s*3.6
            yield 'ishi',block(-1,1,0,.65,a-1,a+1)
            yield 'hashira',block(-.5,.5,.65,10.64,a-.34,a+.34)
            for h in range(6):
                w = 1.8-.21*h
                yield 'nuki',block(-w,w,2+h*1.4,2.36+h*1.4,a-.36,a+.36)
        for role,m in lift():
            yield role,m.apply_translation([0,11,z])
    for z in range(-40,41,4):
        for role,m in wedged_bent(11,z,.6,21):
            yield role,m
        for x in (-11,11,-19,19):
            yield 'ishi',block(x-.7,x+.7,0,.6,z-.7,z+.7)
            if abs(x)==19:
                yield 'hashira',block(x-.32,x+.32,.6,21,z-.32,z+.32)
        yield 'nuki',block(-21,21,21,21.5,z-.26,z+.26)
        for x in range(-20,21,2):
            yield 'shinbashira',block(x-.18,x+.18,21.5,roof(abs(x),0)-.77,z-.18,z+.18)
        for s in (-1,1):
            for h in (1,7,13):
                yield 'nuki',block(15*s-4.65,15*s+4.65,h,h+.4,z-.22,z+.22)
    for x in range(-20,21,2):
        h = roof(abs(x),0)-.48
        yield 'nuki',block(x-.21,x+.21,h-.29,h,-40,40)
    for j in range(-84,84):
        z = j*.5
        yield 'approach',block(-21,21,-.4,0,z,z+.5)
        for s in (-1,1):
            for h in (1,7,13):
                yield 'board',block(s*15-4,s*15+4,h+.4,h+.56,z,z+.5)
                for x in (12,16):
                    yield 'sill',block(s*x-.2,s*x+.2,h+.56,h+1.25,z,z+.5)
                    yield 'tread',block(s*x-.58,s*x+.58,h+1.25,h+1.36,z,z+.5)
                if j%8:
                    yield 'renji',block(19*s-.1,19*s+.1,h+1.56,h+5.3,z,z+.07)
            for k in range(44):
                x = (k+.5)*.5*s
                for role,lo,hi in [('kawara',0,.17),('sill',-.48,0)]:
                    if lo and j%4:
                        continue
                    m = block(x-.25,x+.25,lo,hi,z,z+(.5 if not lo else .23))
                    for v in m.vertices:
                        v[1] += roof(abs(v[0]),v[2])
                    yield role,m
        yield 'ridge',block(-.35,.35,30.17,30.8,z,z+.5).apply_translation([0,roof(0,z)-30,0])
    for s in (-1,1):
        for h in (1,7,13):
            for y in (h+1.4,h+5.3):
                yield 'red',block(s*19-.16,s*19+.16,y,y+.16,-42,42)
            for j in range(20):
                z = 4*j-38
                yield 'jade' if j%2 else 'tea',block(s*19-.05,s*19+.05,h+5.46,h+6,z-1.7,z+1.7)
