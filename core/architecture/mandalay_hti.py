"""Mandalay Hti — imagined teak audience dais and two herald halls, metres Y up."""
from math import pi, tan, sqrt
import trimesh
from .woolhall import cut_stock, block
from .huanghe import turn


def collar(draft=.06):
    """One eighth of a mitred mast band. Vertical drift crosses both mortise walls."""
    if not .03 <= draft <= .09:
        raise ValueError('drift slope')
    x = [-.18,-.09,.09,.18]
    z = [1.1,1.5,1.72,2.1]
    band = cut_stock([-.9,*x,.9],[-.45,-.2,.2,.45],z,
                     lambda i,j,k:not (j==1 and 1<=i<=3 or i==2 and k==1))
    u,_,v = band.vertices.T
    edge = abs(u)>.8
    u[edge] *= v[edge]*tan(pi/8)/.9
    spoke = cut_stock(x,[-.2,.2],[*z,2.45],lambda i,j,k:not i==k==1)
    key = block(-.09,.09,-.68,.68,1.5,1.72)
    for role,m in [('band',band),('spoke',spoke),('drift',key)]:
        _,y,v = m.vertices.T
        mask = abs(v-1.72)<1e-8
        v[mask] += draft*y[mask]
        yield role,m


def shaft(radius,lo,hi,n=16):
    m = trimesh.creation.cylinder(radius,hi-lo,sections=n)
    m.vertices = m.vertices[:,[0,2,1]]*[1,1,-1]+[0,(hi+lo)/2,0]
    return m


def slope(r):
    # Fan the sheathing boards from the lantern sill; raised seams follow the hip.
    count = 4*r
    for j in range(count):
        a = 2*j/count-1
        for role,w,lo,hi in [('lacquer',2/count,0,.14),('rib',.32/count,.14,.21)]:
            m = block(a,a+w,lo,hi,2.45,r)
            x,y,z = m.vertices.T
            x *= z
            y += 4*(r-z)/(r-2.45)
            yield role,m
    for j in range(1,r):
        if 2*j==r:
            continue
        a = 2*j/r-1
        m = block(a-.036,a+.036,-.34,0,2.45,r)
        x,y,z = m.vertices.T
        x *= z
        y += 4*(r-z)/(r-2.45)
        yield 'rafter',m
    for y,w,role in [(-.56,.36,'red'),(-.2,.2,'gold')]:
        yield role,block(-r,r,y,y+w,r-.16,r+.16)
    # Pierced flame cresting and swept corner blades.
    for j in range(-2*r,2*r):
        x = (j+.5)*.5
        height = .36+.68*(abs(x)/r)**6+.24*(j%2)
        for sign in (-1,1):
            m = block(-.034,.034,0,height,r+.035,r+.115)
            m.vertices[:,0] += x+sign*.21*(1-m.vertices[:,1]/height)
            yield 'gold',m
    for j in range(10):
        m = block(-.15,.15,.31*j,.31*(j+1),-.15,.15)
        x,y,z = m.vertices.T
        x += r+.16*y*y
        z += r+.16*y*y
        yield 'gold' if j%3 else 'red',m


def crown(tiers):
    for i in range(tiers):
        r = 6+3*(tiers-i-1)
        h = 15+i*5.5
        for k in range(4):
            yield from turn(slope(r),k*pi/2,h)
            yield from turn([('sill',block(-2.45,2.45,-.75,0,2.12,2.45))],k*pi/2,h+4)
        for k in range(8):
            yield from turn(collar(),k*pi/4,h+3.5)
            scale = sqrt(2) if k%2 else 1
            m = block(-.18,.18,-.4,0,2.45,r*scale)
            m.vertices[:,1] += 3.7*(r*scale-m.vertices[:,2])/(r*scale-2.45)
            yield from turn([('hip',m)],k*pi/4,h)
        if i:
            for k in range(4):
                for j in range(-8,9):
                    x = j*.27
                    yield from turn([('red',block(x-.135,x+.135,-1.5,0,2.2,2.32)),
                                     ('gold',block(x-.045,x+.045,-1.5,0,2.32,2.4))],k*pi/2,h)
    yield from turn([('mast',shaft(1.1*sqrt(1+tan(pi/8)**2),3,h+4.4,8))],pi/8)
    yield 'spire',shaft(.23,h+4.4,h+14)
    for j in range(6):
        a = h+4.4+j*1.35
        w = 2.7-.4*j
        yield 'gold',shaft(w,a,a+.23,32)
        for k in range(24):
            yield from turn([('bell',block(-.055,.055,a-.48,a,w-.12,w))],k*pi/12)


def hall(tiers):
    b = tiers  # outer column line at 3*tiers
    for i in range(3):
        w = 3*b+2-i*.5
        yield 'base',block(-w,w,i,i+1,-w,w)
    for k in range(4):
        for j in range(16):
            z = 3*b+1+j*.38
            y = 3-j*3/16
            yield from turn([('tread',block(-3,3,0,y,z,z+.38))],k*pi/2)
    for i in range(-b,b+1,2):
        for j in range(-b,b+1,2):
            x,z = 3*i,3*j
            for a,c,w,role in [(3,3.7,.77,'base'),(3.7,4,.64,'gold'),(4,12,.44,'red'),
                               (12,12.6,.56,'gold'),(12.6,13,.8,'teak'),(13,13.4,1,'gold')]:
                yield role,shaft(w,a,c).apply_translation([x,0,z])
            for k in range(4):
                m = block(-.14,.14,11,13.4,.31,.67)
                m.vertices[:,2] += .85*(m.vertices[:,1]-11)
                for role,p in turn([('teak',m)],k*pi/2):
                    yield role,p.apply_translation([x,0,z])
        w = 3*b+1
        yield 'teak',block(-w,w,13.4,14.2,x-.34,x+.34)
        yield 'red',block(x-.34,x+.34,14.2,15,-w,w)
    for i in range(-3*b+3,3*b,6):
        for j in range(-3*b+3,3*b,6):
            if i==j==0:
                continue
            for k in range(12):
                x = i-3+k*.5
                yield 'board',block(x,x+.5,15,15.13,j-3,j+3)
            for k in range(4):
                for role,m in turn([('gold',block(-2.45,2.45,14.78,15,2.3,2.45))],k*pi/2):
                    yield role,m.apply_translation([i,0,j])
            yield 'gold',shaft(.76,14.64,15).apply_translation([i,0,j])
    for k in range(4):
        for i in range(-b,b,2):
            x = 3*i
            top = 15+12/(3*b+.55)-.4
            yield from turn([('prop',block(x-.24,x+.24,15,top,3*b-.24,3*b+.24))],k*pi/2)
        yield from turn([('plate',block(-3*b,3*b,top,top+.23,3*b-.22,3*b+.22))],k*pi/2)
    yield from crown(tiers)


def members():
    yield 'court',block(-58,58,-.4,0,-33,33)
    yield from hall(7)
    for s in (-1,1):
        for role,m in hall(3):
            yield role,m.apply_translation([s*40,0,0])
