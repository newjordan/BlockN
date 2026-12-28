"""Haguro-inspired cedar ascent. Local +Z faces outward; metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, wedged_bent
from .stave import _pierced


def rect(a,b,c,d):
    return [(a,c),(b,c),(b,d),(a,d)]


def shoe():
    """Vertical tusk through a bridge seat; tangential oak key beneath."""
    yield 'heel',block(-.09,.09,5.2,5.4,0,.5)
    seat = _pierced(rect(-.16,.16,-.5,0),rect(-.06,.06,-.35,-.15),4.9,.3)
    seat.vertices[:] = seat.vertices[:,[0,2,1]]*[1,1,-1]
    yield 'seat',seat
    tusk = _pierced(rect(.15,.35,4.64,5.2),rect(.19,.31,4.8,4.9),-.06,.12)
    tusk.vertices[:] = tusk.vertices[:,[2,1,0]]*[-1,1,1]
    yield 'tusk',tusk
    yield 'lock',block(-.19,.19,4.8,4.9,.19,.31)
    for z in (0,.39):
        yield 'foot',block(-.16,.16,4.6,4.9,z,z+.11)


def fan(u,r):
    # Shear the entire mortise and its mating parts together, not just the spar.
    for role,m in shoe():
        m.vertices[:,2] += r
        m.vertices[:,0] += u*m.vertices[:,2]
        yield role,m


def roof(r):
    def panel(role,a,b,j,h,d):
        m = block(a,b,h,h+d,j/4,(j+1)/4)
        u,_,z = m.vertices.copy().T
        t = np.maximum(z-.5,0)/3.5
        m.vertices[:,1] += 5.4-1.5*t+.56*t*t+.85*t**2*abs(u)**8
        m.vertices[:,2] += r
        m.vertices[:,0] *= r+z
        return role,m
    for i in range(-9,10):
        u = 2*i/19
        yield from fan(u,r)
        for j in range(16):
            for k in (-1,0):
                yield panel('kawara',u+k/19,u+(k+1)/19,j,0,.13)
            if j>=2:
                yield panel('taruki',u-.09/(r+.5),u+.09/(r+.5),j,-.2,.2)
        yield panel('fascia',u-1/19,u+1/19,15,-.36,.16)
        yield panel('gold',u-1/19,u+1/19,15,-.42,.06)
    for j in range(2,16):
        yield panel('ridge',.978,1,j,.13,.2)


def face(r):
    a = r-.48
    for x in (-a,-a/3,a/3,a):
        for j in range(4):
            z = a+.18*j
            w = .26+.12*j
            yield 'masu',block(x-.19,x+.19,3.1+j*.3,3.23+j*.3,z-.2,z+.2)
            yield 'hijiki',block(x-w,x+w,3.23+j*.3,3.4+j*.3,z-.5,z+.5)
    plate = block(-1,1,4.3,4.6,r,r+.5)
    plate.vertices[:,0] *= plate.vertices[:,2]
    yield 'plate',plate
    for x in (-a/3,a/3):
        yield 'pillar',block(x-.2,x+.2,.2,3.1,a-.2,a+.2)
    for s in (-1,1):
        pitch = (2*a/3-.4)/16
        for j in range(16):
            x = s*(a/3+.2+(j+.5)*pitch)
            yield 'door',block(x-pitch/2,x+pitch/2,.2,2.44,a-.08,a+.08)
            yield 'renji',block(x-.024,x+.024,.2,2.44,a+.08,a+.14)
    yield from roof(r)


def tier(r):
    a = r-.48
    for z in (-a,a):
        yield from wedged_bent(a,z,.2,3.1)
    for turn in range(4):
        yield from place(face(r),0,0,turn)
    for x in (-1.6,1.6):
        for z in (-1.6,1.6):
            yield 'core',block(x-.22,x+.22,.2,5.6,z-.22,z+.22)
        yield 'girder',block(x-.22,x+.22,5.6,5.95 if r==4 else 6,-r,r)
    for i in range(40):
        z = r*(i/20-1)
        end = z+r/20
        spans = [(-r,r)] if z>=.6 or end<=-.6 else [(-r,-.6),(.6,r)]
        for l,h in spans:
            yield 'board',block(l,h,0,.2,z,end)


def ascent():
    for x in (-3,0,3):
        beam = block(x-.22,x+.22,-1.7,-1.02,-46.4,-8)
        beam.vertices[:,1] += .45*(beam.vertices[:,2]+8)
        yield "stringer",beam
        for i in range(96):
            z,y = -8-.4*i,-1-.18*i
            pad = block(x-.22,x+.22,y-.20,y,z-.4,z)
            lower = pad.vertices[:,1]<y
            pad.vertices[lower,1] += .45*(pad.vertices[lower,2]-z+.4)
            yield "cleat",pad
    for i in range(96):
        z,y = -8-.4*i,-.18*i
        yield 'approach',block(-4,4,y-1,y,z-.4,z)
        if i%6==0:
            for x in (-3.36,3.36):
                c = z-.4
                for role,w,lo,hi in [('ishi',.4,-.18,.3),('pillar',.16,.3,2.2),
                                     ('sill',.46,2.2,2.36),('light',.32,2.36,3.16),
                                     ('cap',.55,3.16,3.36),('gold',.17,3.36,3.68)]:
                    yield role,block(x-w,x+w,y+lo,y+hi,c-w,c+w)
                for dx in (-.35,.35):
                    for dz in (-.35,.35):
                        yield 'renji',block(x+dx-.03,x+dx+.03,y+2.36,y+3.16,c+dz-.03,c+dz+.03)


def members():
    yield from ascent()
    yield 'ishi',block(-8,8,-1,0,-8,8)
    yield 'shinbashira',block(-.55,.55,0,29.95,-.55,.55)
    for i in range(5):
        for role,m in tier(6-i*.5):
            yield role,m.apply_translation([0,6*i,0])
    for j in range(10):
        w = 4-.36*j
        yield 'cap',block(-w,w,29.95+.18*j,30.13+.18*j,-w,w)
    yield 'gold',block(-.13,.13,31.75,38,-.13,.13)
    for j in range(9):
        yield 'gold',trimesh.creation.cylinder(1.15-.085*j,segment=[[0,y,0] for y in (32+j*.57,32.14+j*.57)])
