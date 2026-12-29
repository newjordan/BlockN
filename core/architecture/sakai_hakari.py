"""Sakai Hakari — interpretive incense bourse, compound demonstration scales. Y up."""
from math import cos, sin, pi
import trimesh
from .akita import rod
from .garan import place, slope
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock

BAYS = [(x,6,z) for z in (-5,5) for x in range(-35,36,14)]
# Parent index and local pivot, breadth first.
TREE = [(None,0,0),(0,-3.4,-1.4),(0,3.4,-1.4)]+[
    (p,x,0) for p in (1,2) for x in (-1.3,1.3)]


def fulcrum(w=.05):
    """A broad V bed allows the narrower knife to roll either way about Z."""
    for x in (-.5,0):
        _,bed = slope('bed',x,x+.5,-.42,.42,lambda u,v: abs(u)*.6-.5,.5)
        bed.vertices[bed.vertices[:,1]<0,1] = -.5
        yield 'bed',bed
    yield 'knife',trimesh.convex.convex_hull([[x,y,z] for z in (-.35,.35)
        for x,y in [(0,0),(-.32,.4),(.32,.4)]])
    ys = [.4,.56,.7-w,.7+w,.94,1.04]
    yield 'shoe',cut_stock([-.32,-.14,-w,w,.14,.32],ys,[-.35,-.12,.12,.35],
        lambda i,j,k: not j or (0<i<4 and k==1 and not (i==2 and j==2)))
    yield 'lever',cut_stock([-3.6,-.14,-w,w,.14,3.6],ys[1:-1],[-.26,-.12,.12,.26],
        lambda i,j,k: not (0<i<4 and k==1 or i==2 and j==1))
    yield 'pin',block(-w,w,.7-w,.7+w,-.38,.38)


def scale():
    yield from list(fulcrum())[2:]
    for s in (-1,1):
        x = 3.4*s
        for z in (-.29,.29):
            yield 'strap',rod([x,.75,z],[x,-1.4,z],.047)
        yield 'axle',rod([x,-1.4,-.4],[x,-1.4,.4],.08)
        yield 'bolt',rod([x,.75,-.4],[x,.75,.4],.08)
    for s in (-1,1):
        yield 'branch',block(-1.45,1.45,-.13,.13,-.16,.16)
        for x in (-1.3,1.3):
            yield 'stud',rod([x,0,-.34],[x,0,.34],.07)
    for j in range(4):
        yield 'pan',rod([0,-2.52,0],[0,-2.4,0],.83)
        for i in range(16):
            a = i*pi/8
            x,z = .81*cos(a),.81*sin(a)
            yield 'lip',rod([x,-2.39,z],[.81*cos(a+pi/8),-2.39,.81*sin(a+pi/8)],.055)
            if i%4==2:
                yield 'silk',rod([0,0,.26 if z>0 else -.26],[x,-2.39,z],.029)
        for k in range(-4,5):
            yield 'aloes' if j%2 else 'weight',block(-.46,.46,-2.4,-2.24,k*.12-.053,k*.12+.053)


def moving():
    for origin in BAYS:
        pivots = []
        for role,m in scale():
            if role in ('knife','branch','pan'):
                parent,x,y = TREE[len(pivots)]
                a,b,z = origin if parent is None else pivots[parent]
                pivots.append((a+x,b+y,z))
            yield role,m.apply_translation(pivots[-1])


def storey(n,d,h,height,last):
    a = n*7
    for x in range(-a,a+1,7):
        if h or x%14==0:
            yield from place(wedged_bent(d,0,h,h+height),x,0,1)
            for s in (-1,1):
                yield from mitesaki(x,h+height,s*d,s)
        yield 'joist',block(x-.25,x+.25,h-.59,h-.19,-d-1,d+1)
    if h:
        # Carry the inset post rows back to the wider bent below.
        for x in range(-a-7,a+8,7):
            yield 'transfer',block(x-.22,x+.22,h-1.7,h-1.24,-d-3,d+3)
        for z in (-d-3,d+3):
            yield 'sill',block(-a-7.3,a+7.3,h-2.39,h-1.7,z-.21,z+.21)
        for s in (-1,1):
            for i in range(24):
                x = s*(a+1)+(.25*i if s>0 else -.25*(i+1))
                yield 'board',block(x,x+.25,h-.19,h,-d-1,d+1)
            x = s*(a+6.6)
            for z in range(-d,d+1):
                yield 'vermilion',block(x-.09,x+.09,h,h+1.25,z-.09,z+.09)
            yield 'rail',block(x-.13,x+.13,h+1.25,h+1.42,-d-.2,d+.2)
            for z in range(-d,d+1,3):
                yield 'joist',block(min(s*a,s*(a+7)),max(s*a,s*(a+7)),h-.59,h-.19,z-.18,z+.18)
        for z in (-d,d):
            yield "girder",block(-a-7.3,a+7.3,h-1.24,h-.59,z-.24,z+.24)
    for i in range(-4*d-4,4*d+4):
        yield 'board',block(-a-1,a+1,h-.19,h,i/4,(i+1)/4)
    y = h+height+1.8
    for s in (-1,1):
        z = (d+1.2)*s
        yield 'keta',block(-a-2,a+2,y,y+.4,z-.23,z+.23)
        if h:
            for i in range(-4*a,4*a):
                x = i/4
                yield 'renji',block(x,x+.09,h,h+height-1,d*s-.06,d*s+.06)
            for t in (1,3,height-1):
                yield 'vermilion',block(-a,a,h+t,h+t+.16,d*s-.2,d*s+.2)
        else:
            for i in range(-41,42):
                yield 'paper' if i%3 else 'seal',rod([i,7.7,z],[i,8.9,z],.38)
                yield 'cord',rod([i,8.9,z],[i,y,z],.034)
    yield from sori(a+3,d+3,d+2.95 if last else 3,5 if last else 1.5,y+.4,10 if last else 6)
    if last:
        yield 'ridge',block(-a+d-.5,a-d+.5,y+5.4,y+6,-.24,.24)


def members():
    yield 'sea',block(-54,54,-5,-4,-28,28)
    for x in range(-42,43,7):
        for z in range(-12,13,6):
            yield 'pile',rod([x,-4,z],[x,-.59,z],.45)
    yield from storey(6,12,0,10,False)
    yield from storey(5,9,12.39,5,False)
    yield from storey(4,6,19.78,5,True)
    for x,y,z in BAYS:
        yield 'plinth',block(x-1,x+1,0,.45,z-1,z+1)
        yield 'mast',block(x-.5,x+.5,.45,y-.5,z-.42,z+.42)
        for r,m in list(fulcrum())[:2]:
            yield r,m.apply_translation([x,y,z])
    yield from moving()
