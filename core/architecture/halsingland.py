"""Hälsingland wedding court. Imagined winter estate, metres, Y up."""
from math import sqrt, pi
from trimesh.transformations import rotation_matrix
from .kigumi import block, wedged_bent
from .woolhall import cut_stock

P = sqrt(8)
SIGNS = (-1,1)


def height(i):
    return 25-i*i/4


def lamella(left=True,right=True):
    """One two-pitch rib. Central through housing, two independent keyways.

    Ends entering the next rib are reduced to half-depth tongues; perimeter
    ribs instead finish square at the edge of their own central housing.
    """
    grid = [-.27,-.095,-.04,.04,.095,.27]
    if left:
        grid = [-P,-P+.095,-P+.175,-P+.27]+grid
    if right:
        grid += [P-.27,P-.175,P-.095,P]
    def keep(i,j,k):
        x = abs(grid[i]+grid[i+1])/2
        if x>P-.27:
            return j==1 and 2<=k<=4 and (k!=3 or abs(P-x-.135)>.035)
        if x<.095 and j==1:
            return False
        return not (x<.04 and k in (1,5))
    return cut_stock(grid,[-.45,-.2,.2,.45],[-.27,-.175,-.095,-.04,.04,.095,.175,.27],keep)


def node(i,j):
    """Alternate the unbroken diagonal each column. Flat land at each key."""
    d = -1 if i%2 else 1
    m = lamella(i>-7 and abs(j-d)<=11,i<7 and abs(j+d)<=11)
    x,y,_ = m.vertices.T
    for s in SIGNS:
        y += ((s*x-.27)/(P-.54)).clip(0,1)*(height(i+s)-height(i))
    frame = rotation_matrix(-d*pi/4,[0,1,0])
    frame[:3,3] = [2*i,height(i),2*j]
    yield 'spruce' if d==1 else 'pine',m.apply_transform(frame)
    yield "pad",block(-.12,.12,.45,.56,-.08,.08).apply_transform(frame)
    for s in SIGNS:
        if abs(i-s*d)<=7 and abs(j+s)<=11:
            yield 'key',block(-.04,.04,-.56,.54,.135*s-.04,.135*s+.04).apply_transform(frame)


def vault():
    for i in range(-7,8):
        for j in range(-11,12):
            if (i+j)%2==0:
                yield from node(i,j)
        h = height(i)
        yield 'purlin',block(2*i-.14,2*i+.14,h+.56,h+.96,-23,23)
        if i==7:
            continue
        for k in range(8):
            for n in range(92):
                m = block(k/4,k/4+.25,.96,1.11,n/2-23,n/2-22.5)
                m.vertices[:,1] += m.vertices[:,0]*(height(i+1)-h)/2
                yield 'frost' if (k+n)%5 else 'snow',m.apply_translation([2*i,h,0])
    for s in SIGNS:
        yield 'plate',block(14*s-.46,14*s+.46,11.6,12.3,-23,23)
        for j in range(-11,12,2):
            z = j*2
            yield 'ishi',block(14*s-.65,14*s+.65,0,.6,z-.65,z+.65)
            yield 'falun',block(14*s-.36,14*s+.36,.6,11.6,z-.36,z+.36)
            for a in SIGNS:
                m = block(-.22,.22,8,11.6,-.2,.2)
                m.vertices[:,2] += a*(m.vertices[:,1]-8)*.53
                yield 'brace',m.apply_translation([14*s,0,z])
    for i in range(112):
        yield 'board',block(i/4-14,i/4-13.75,0,.4,-23,23)
    for z in range(-18,19,6):
        for s in SIGNS:
            x = s*9
            yield 'linen',block(x-1,x+1,1.31,1.45,z-2.5,z+2.5)
            for a in SIGNS:
                yield 'bench',block(x+1.6*a-.27,x+1.6*a+.27,.84,.97,z-2.5,z+2.5)
                for b in SIGNS:
                    for offset,h in ((1.6,.84),(.8,1.31)):
                        yield 'leg',block(x+a*offset-.1,x+a*offset+.1,.4,h,z+2*b-.1,z+2*b+.1)
            for k in range(7):
                yield 'gold',block(x-.1,x+.1,1.45,2.1,z+.65*(k-3)-.1,z+.65*(k-3)+.1)


def hall(h):
    for z in range(-18,19,3):
        yield from wedged_bent(6,z,0,h)
        for s in SIGNS:
            yield 'ishi',block(6*s-.55,6*s+.55,-.5,0,z-.55,z+.55)
        yield 'king',block(-.15,.15,h-.39,h+6.55,z-.15,z+.15)
    for s in SIGNS:
        yield 'sill',block(6*s-.26,6*s+.26,h,h+.55,-19,19)
        for i in range(76):
            z = i/2-19
            m = block(0,7,.55,.88,z,z+.19)
            m.vertices[:,1] += 6-m.vertices[:,0]
            yield 'rafter',m.apply_translation([0,h,0]) if s==1 else m.apply_scale([-1,1,1]).apply_translation([0,h,0])
            for k in range(39):
                m = block(k*.18,k*.18+.18,6.88,7.04,z,z+.5)
                m.vertices[:,1] -= m.vertices[:,0]
                if s<0:
                    m.apply_scale([-1,1,1])
                yield 'shake' if (k+i)%3 else 'slate',m.apply_translation([0,h,0])
        for n in range(-6,6):
            if n in (-1,0):
                continue
            z = n*3+1.5
            for k in range(10):
                yield 'falun',block(6*s-.1,6*s+.1,0,h,z-1.3+.26*k,z-1.04+.26*k)
            for level in (2,h-3.4):
                for a in range(-1,2):
                    for b in range(4):
                        yield 'glass',block(6.16*s-.06,6.16*s+.06,level+.48*b,level+.48*b+.41,z+a*.52-.22,z+a*.52+.22)
                for a in SIGNS:
                    yield 'cream',block(6.2*s-.08,6.2*s+.08,level-.15,level+2,z+.86*a-.08,z+.86*a+.08)
                for b in (-.15,1.92):
                    yield 'cream',block(6.2*s-.08,6.2*s+.08,level+b,level+b+.12,z-.8,z+.8)
        for k in range(48):
            x = k/4-6
            yield 'falun',block(x,x+.25,0,h+6.55-abs(x+.125),18.35*s-.13,18.35*s+.13)
        for r in range(16):
            m = block(-.1,.1,1,3.8,-.08,.08)
            yield 'cream' if r%2 else 'gold',m.apply_transform(rotation_matrix(r*pi/8,[0,0,1])).apply_translation([0,h-.5,18.57*s])


def members():
    yield 'snow',block(-54,54,-1,-.5,-56,56)
    yield 'base',block(-15,15,-.5,0,-24,24)
    yield from vault()
    for i,(x,z) in enumerate(((0,-40),(40,0),(0,40),(-40,0))):
        frame = rotation_matrix((1-i)*pi/2,[0,1,0])
        frame[:3,3] = [x,0,z]
        for role,m in hall(10+i*1.5):
            yield role,m.apply_transform(frame)
