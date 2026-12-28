"""Sazae-dō study: two interleaved pilgrimage stairs and a summit crossing.
Y up. Each opposed pair of radial frames has six independently keyed lifts.
"""
from math import pi, tan
import numpy as np
import trimesh
from .kigumi import _U, _V, _W, solid, block, wedged_bent, tokyo

ANGLE = pi/24
SUMMIT = 1.2 + 140*.15


def fan(a,b,y,h,left=-.5,right=.5):
    r = a+(b-a)*_U
    z = r*tan(ANGLE/2)*2*(left+(right-left)*_W)
    return solid(np.column_stack((r,y+h*_V,z)))


def turn(parts,i):
    rot = trimesh.transformations.rotation_matrix(-ANGLE*i,[0,1,0])
    for role,m in parts:
        yield role,m.apply_transform(rot)


def flight(i):
    # First and last three treads are level entries. The 24-step phase
    # difference leaves 3.6 m between successive decks away from landings.
    foot = .2
    for j in range(6):
        step = i%24+24*j
        y = 1.2+.15*min(140,max(0,step-2))
        head = y+.23
        for role,m in wedged_bent(2,0,foot,head):
            if step>=141 and role=='hashira' and m.bounds[1,0]<0:
                m.vertices[:,1] = np.minimum(m.vertices[:,1],y)
            yield role,m.apply_translation([6.5,0,0])
        foot = head
        for k in range(4):
            yield 'tread',fan(4.7+.9*k,5.6+.9*k,y-.16,.16)
        for r in (4.5,8.5):
            gate = (r==8.5 and step<3) or (r==4.5 and step>=141)
            if gate:
                if r<5:
                    m = fan(3.5,4.7,y,.12)
                    # Clip the three inner edges to one bridge chord.
                    t = (step-142)*ANGLE
                    m.vertices[_U==0] *= (3.4/(m.vertices[_U==0,0]*np.cos(t)-
                        m.vertices[_U==0,2]*np.sin(t)))[:,None]*[1,0,1]+[0,1,0]
                    yield 'landing',m
                else:
                    yield 'landing',fan(8.7,9.8,y-.16,.16)
                    yield 'shoe',fan(8.7,9.8,.2,y-.36)
                    for sign in (-1,1):
                        m = fan(8.3,8.7,y-.16,.16)
                        m.vertices[:,2] = sign*np.where(_W,m.vertices[:,2],.2)
                        if sign<0:
                            m.invert()
                        yield 'landing',m
                continue
            rail = 4.79 if r<5 else 8.21
            yield 'baluster',block(rail-.045,rail+.045,y,y+.94,-.045,.045)
            yield 'rail',fan(rail-.07,rail+.07,y+.94,.11)


def crossing():
    # Three-facet cheeks meet the long planks on a straight chord.
    half = 3.4*tan(1.5*ANGLE)
    for s in (-1,1):
        x = 2.9*s
        for r in (-.49,.49):
            yield 'pier',block(x-.15,x+.15,.2,SUMMIT-.42,r-.15,r+.15)
        yield 'bolster',block(x-.17,x+.17,SUMMIT-.42,SUMMIT-.12,-half,half)
    for j in range(8):
        yield 'bridge',block(-3.4,3.4,SUMMIT-.12,SUMMIT+.12,half*(j/4-1),half*((j+1)/4-1))
    for s in (-1,1):
        z = s*(half-.045)
        for x in np.linspace(-3.2,3.2,13):
            yield 'baluster',block(x-.04,x+.04,SUMMIT+.12,SUMMIT+1.1,z-.04,z+.04)
        yield 'rail',block(-3.4,3.4,SUMMIT+1.1,SUMMIT+1.2,z-.05,z+.05)


def shell(i):
    yield 'ishi',fan(.4,11,0,.2)
    if i%24 in (1,2):
        for j in range(6):
            yield 'step',fan(9.8+.36*j,10.16+.36*j,0,1.2-.17*j,.14,.86)
    yield 'mast',block(9.83,10.17,.2,25.36,-.17,.17)
    for level in (8,16,25.36):
        for role,m in tokyo(0,level,-10,-1):
            yield role,m.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[0,1,0]))
        yield 'ring',fan(10.46,10.82,level+.64,.32)
        if level<25 and not (level==8 and i%24 in (1,2)):
            yield 'sill',fan(9.7,9.83,level-7.2,.2)
            yield 'sill',fan(9.7,9.83,level-.1,.1)
            for k in range(6):
                yield 'lath',fan(9.72,9.82,level-7,6.9,k/6-.49,k/6-.43)
        if level==25.36:
            yield 'tie',fan(.6,10.46,26,.32)
            for r,h in [(1,32),(4,29.4),(7,27.6)]:
                yield 'strut',fan(r-.08,r+.08,26.32,h-26.62)
                yield 'purlin',fan(r-.12,r+.12,h-.3,.3)
            runs = [(1,4,32,29.4),(4,7,29.4,27.6),(7,10.64,27.6,26.32),(10.64,13,26.32,26.08)]
        else:
            runs = [(10.64,12.6,level+.96,level+.45)]
        for a,b,y,end in runs:
            for k in range(6):
                m = fan(a,b,y+.16,.12,k/6-.5,k/6-1/3)
                m.vertices[:,1] += (end-y)*_U
                yield 'kawara',m
            m = fan(a,b,y,.16,-.08,.08)
            m.vertices[:,1] += (end-y)*_U
            yield 'taruki',m
        yield 'fascia',fan(b,b+.1,end-.16,.44)
    yield 'crown',fan(.18,1,32,.44)
    for j in range(7):
        yield 'gilt',fan(.18,.92-.09*j,32.44+j*.32,.13)


def members():
    for i in range(48):
        yield from turn(flight(i),i-1)
        yield from turn(shell(i),i-1)
    yield from turn(crossing(),21)
    yield 'spire',trimesh.creation.cylinder(.181,3.6,sections=48).apply_transform(
        trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,33.8,0])
