"""Nagasaki Ja — imagined Kunchi wharf and serial lantern puppet. Y up, m."""
from math import sin, cos, tau
import trimesh
from .awa_fusuma import pavilion
from .bonsho import rod
from .garan import place
from .mino import sleeve
from .woolhall import block, cut_stock

PIVOTS = [(6*i-48,10,-12) for i in range(16)]


def fork():
    """Hinoki jaws with a square headed pin, removable cross key and round bush."""
    xs = [-.42,-.22,-.09,.09,.22,.42]
    zs = [-1.14,-.92,.92,1.02,1.19,1.38]
    yield 'pin',cut_stock(xs,[-.42,-.22,.22,.42],zs,lambda i,j,k:
                          not k or (0<i<4 and j==1 and not (i==2 and k==3)))
    yield 'key',block(-.09,.09,-.64,.64,1.02,1.19)
    for s in (-1,1):
        yield 'jaw',cut_stock([-1.35,-.22,.22,.48],[-.46,-.22,.22,.46],
                              sorted([.5*s,.92*s]),lambda i,j,k:i!=1 or j!=1)
    yield 'heel',block(-1.65,-1.35,-.46,.46,-.92,.92)
    yield 'bush',sleeve(1,.22,.36,True).apply_transform(trimesh.transformations.rotation_matrix(tau/4,[0,1,0]))


def globe(x,y,z,a,b,c):
    return trimesh.creation.icosphere(subdivisions=2).apply_scale([a,b,c]).apply_translation([x,y,z])


def link(i):
    yield 'eye',sleeve(.96,.37,.56,False,True).apply_transform(trimesh.transformations.rotation_matrix(tau/4,[0,1,0]))
    yield 'spine',block(.56,4.35,-.24,.24,-.24,.24)
    if i<15:
        for role,m in fork():
            yield role,m.apply_translation([6,0,0])
        yield 'jade',globe(2.66,0,0,2,1.69,1.69)
        for j in range(16):
            a = tau*j/16
            for k in range(-2,3):
                r = 1.65-.09*k*k
                yield ('gold','scale','flame')[(j+k)%3],globe(2.66+.61*k,r*cos(a),r*sin(a),.45,.35,.35)
        yield 'flame',rod((2,1.6,0),(1,3,0),.32)
    else:
        yield 'flame',globe(3,0,0,2.52,2.85,2.7)
        for y in (-1.7,.1):
            yield 'flame',globe(5.6,y,0,2.65,.75,2)
        for s in (-1,1):
            yield 'gold',rod((3,2,s),(1,5,s*2),.33)
            yield 'gold',rod((2,3.5,s*1.5),(3,4.7,s*2),.22)
            yield 'pearl',globe(4,1,s*2.1,1,1,.8)
            yield 'ink',globe(4.38,1,s*2.76,.4,.52,.24)
            yield 'gold',rod((7,0,s),(3,-3,s*4),.11)
            for j in range(6):
                yield 'pearl',rod((5+j*.49,-.3,s),(5+j*.49,-1,s),.18)


def dance():
    for i,p in enumerate(PIVOTS):
        for r,m in link(i):
            yield r,m.apply_translation(p)


def members():
    yield 'sea',block(-70,70,-4,-3,-31,42)
    for x in range(-56,57,4):
        for z in range(-18,31,6):
            yield 'pile',block(x-.43,x+.43,-4,-.9,z-.43,z+.43)
            for s in (-1,1):
                yield 'brace',rod((x,-2.6,z),(x+s*1.9,-.9,z),.16)
        yield 'beam',block(x-.42,x+.42,-.9,-.3,-20,32)
    for i in range(-116,116):
        yield 'board',block(i/2,i/2+.5,-.3,0,-20,32)
    for x,w,l,h,r,n in [(0,19,16,18,9,40),(0,17,14,25,9,36),(0,15,12,32,12,32),
                         (-38,19,10,10,7,30),(38,19,10,10,7,30)]:
        for role,m in place(pavilion(w,l,h,r,n,h>18),x,14):
            if h>18 and role=='red':
                u,v,d = m.vertices.T
                bottom = v<h-2
                v[bottom] = h-6.29+9*(1-abs(d[bottom]-14)/(l+2))**1.55+.6*(u[bottom]/(w+2))**8
            yield role,m
        for j in range(-w+5,w-4,4):
            for k in range(-1,2):
                a,b = x+j+k,17-l
                yield 'cord',rod((a,h-.4,b),(a,h-3,b),.045)
                yield 'lamp',globe(a,h-3,b,.47,1,.47)
    # Raked viewing boxes with a central stair between the two banks.
    for j in range(12):
        z,h = 4+j*1.6,(j+1)*.54
        for k in range(3):
            yield 'step',block(-2,2,0,h-.18*(2-k),z+k*1.6/3,z+(k+1)*1.6/3)
        for side in (-1,1):
            a = -16 if side<0 else 2
            yield 'tier',block(a,a+14,0,h,z,z+1.6)
            for i in range(10):
                u = a+1.4*i
                yield 'mat',block(u,u+1.38,h,h+.08,z,z+1.56)
                yield 'jade' if (j+i)%2 else 'flame',block(u+.22,u+1.16,h+.08,h+.21,z+.3,z+1.25)
            for u in (a,a+14):
                yield 'red',block(u-.08,u+.08,h,h+1,z,z+.16)
                yield 'gold',rod((u,h+.92,z),(u,h+1.46,z+1.6),.075)
    yield 'red',block(-50,-49.35,0,9.54,-12.9,-11.1)
    yield 'rail',block(-50,-49.65,9.54,10.46,-12.9,-11.1)
    for r,m in fork():
        yield r,m.apply_translation(PIVOTS[0])
    yield from dance()
