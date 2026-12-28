"""Speculative Gipuzkoa cider guild: five stepped baserri, Y up, metres."""
from math import tau, sin, cos
import numpy as np
import trimesh
from .akita import rod
from .hida_school import sector
from .kigumi import block

LEAD = .6
N = 16


def thread(half=None):
    """Continuous triangular thread. Two removable square-backed die halves.

    Grid diagonals follow constant phase, so no facet bridges a crest.
    """
    screw = half is None
    height = 6 if screw else 2
    n = N if screw else N//2
    width = n if screw else n+1
    rows = height*N+1
    v, f = [], []
    def quad(a,b,c,d):
        f.extend([(a,b,c),(a,c,d)])
    for j in range(rows):
        y = (j/N-height/2)*LEAD
        for i in range(width):
            u = tau*i/N+(half or 0)*tau/2
            r = .54-.36*abs(((j-i)/N-(half or 0)/2)%1-.5)
            r += 0 if screw else .012
            v.append((r*cos(u),y,r*sin(u)))
    size = len(v)
    if not screw:
        for x,y,z in v[:size]:
            s = 1.1/max(abs(x),abs(z))
            v.append((x*s,y,z*s))
    else:
        v.extend([(0,-1.8,0),(0,1.8,0)])
    for i in range(n):
        k = (i+1)%width
        for j in range(rows-1):
            a,b = j*width+i,j*width+k
            quad(a,b,b+width,a+width)
            if not screw:
                quad(size+a,size+a+width,size+b+width,size+b)
        a,b = size-width+i,size-width+k
        if screw:
            f.extend([(size,k,i),(size+1,a,b)])
        else:
            quad(i,i+size,k+size,k)
            quad(a,b,b+size,a+size)
    if not screw:
        for j in range(rows-1):
            a,b = j*width,(j+1)*width-1
            quad(a,a+width,a+width+size,a+size)
            quad(b,b+size,b+width+size,b+width)
    mesh = trimesh.Trimesh(v,f,process=False)
    if mesh.volume<0:
        mesh.invert()
    return mesh


def press():
    for name,h in [('spindle',None),('near',0),('far',1)]:
        yield name,thread(h).apply_translation([6,6,0])
    yield 'handle',rod((6,8,-2.7),(6,8,2.7),.16)
    yield 'boss',rod((6,7.8,0),(6,8.35,0),.42)
    yield 'weight',block(5,7,2,4.2,-1,1)
    yield 'beam',block(-9,4.9,5.4,6.6,-1.1,1.1)
    for s in (-1,1):
        z = s*1.35
        yield 'strap',block(-9,7.8,5.4,6.6,z-.25,z+.25)
        z = s*2
        yield 'anchor',block(-8.6,-7.4,0,9,z-.4,z+.4)
    yield 'pivot',rod((-8,6,-2.6),(-8,6,2.6),.23)
    yield 'platen',block(-6,0,4.6,5.4,-3,3)
    yield 'pomace',block(-5.8,-.2,1,4.6,-2.8,2.8)
    for i in range(20):
        yield 'bed',block(-7,1,0,1,-4+i*.4,-3.6+i*.4)


def hall(level):
    bays = 16-2*level
    end = bays*3
    h = 22-5*level
    for i in range(-7,8):
        x = i*1.55
        y = h+9-.75*abs(x)
        yield "purlin",block(x-.13,x+.13,y+.06,y+.38,-end-1.5,end+1.5)
    for j in range(bays+1):
        z = j*6-end
        yield 'tie',block(-11,11,h,h+.6,z-.28,z+.28)
        yield 'king',block(-.3,.3,h+.6,h+9,z-.3,z+.3)
        for s in (-1,1):
            x = s*10
            yield 'post',block(x-.4,x+.4,0,h,z-.4,z+.4)
            yield 'brace',rod((x,h-4,z),(s*5,h,z),.29)
            yield 'rafter',rod((0,h+9,z),(s*12,h,z),.36)
            yield 'strut',rod((0,h+1,z),(s*5,h+5.25,z),.25)
            if j==bays:
                continue
            for y in range(0,h,4):
                yield 'rail',block(x-.25,x+.25,y,y+.35,z,z+6)
                yield 'plaster',block(x-.09,x+.09,y+.35,min(h,y+4),z+.4,z+5.6)
                yield 'red',rod((x,y+.35,z+.4),(x,min(h,y+4),z+5.6),.19)
        if j==bays:
            break
        for i in range(20):
            yield 'board',block(-10,10,-.25,0,z+.3*i,z+.3*(i+1))
        if j%2==0:
            for role,m in press():
                yield role,m.apply_translation([0,0,z+6])
        for s in (-1,1):
            for i in range(32):
                x = s*i*.375
                for k in range(10):
                    a = z-1.5+(6+3/bays)*(j+k/10)-6*j
                    m = block(*sorted((x,x+s*.375)),h+9.46,h+9.61,a,a+(6+3/bays)/10)
                    m.vertices[:,1] -= .75*np.abs(m.vertices[:,0])
                    yield ('clay','rust','ochre')[(i*7+k*k+j)%3],m
    for s in (-1,1):
        z = s*end
        for i in range(-20,20):
            x = i*.5
            top = h+9-.75*max(abs(x),abs(x+.5))
            yield 'gableboard',block(x,x+.49,h+.6,top,z-.49,z-.31)
        for i in range(-5,6):
            x = i*1.8
            yield 'red',block(x-.13,x+.13,0,h,z-.2,z+.2)
        for y in range(4,h,4):
            yield 'rail',block(-10,10,y,y+.32,z-.31,z+.31)
            for i in range(-49,50):
                x = i*.2
                yield 'baluster',block(x-.045,x+.045,y+.32,y+1.48,z-.06,z+.06)
            yield 'red',block(-10,10,y+1.48,y+1.62,z-.12,z+.12)
        for i in range(32):
            m = sector(1.75,2.1,0,.22,tau*i/32,tau*(i+1)/32)
            m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]
            yield 'gold',m.apply_translation([0,h+4,z-.3+.12*s+.11])


def members():
    for i in range(-2,3):
        for role,m in hall(abs(i)):
            yield role,m.apply_translation([25*i,0,0])
