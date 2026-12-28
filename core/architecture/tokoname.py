"""Tokoname fantasy: nine firing courts climbing between twin throwing schools. Y up."""
import numpy as np
import trimesh
from .garan import place, slope
from .kigumi import block, wedged_bent, tokyo
from .stave import _round_stock


def half_shell(side):
    """Removable semicircular lignum shoe with a wider thrust ledge above the neck."""
    profile = [(.095,.05),(.23,.05),(.23,.15),(.31,.15),(.31,.2),(.095,.2)]
    verts, faces = [], []
    for j,a in enumerate(np.linspace(0,np.pi,17)):
        verts.extend((side*r*np.cos(a),y,side*r*np.sin(a)) for r,y in profile)
        if j:
            for i in range(6):
                u,v = 6*j+i,6*j+(i+1)%6
                faces.extend([(u-6,v-6,v),(u-6,v,u)])
    for a,b,c in [(0,1,2),(0,2,5),(2,3,4),(2,4,5)]:
        faces.extend([(a,c,b),(96+a,96+b,96+c)])
    return trimesh.Trimesh(verts,faces,process=False)


def wheel():
    yield 'sole',block(-.36,.36,0,.05,-.36,.36)
    for s in (-1,1):
        yield 'shoe',half_shell(s)
    for role,r,a,b in [('journal',.09,.06,.2),('collar',.18,.2,.25),
                       ('kick',.74,.25,.36),('shaft',.11,.36,1),('head',.44,1,1.09)]:
        yield role,_round_stock((0,a,0),(0,b,0),r)
    pot = trimesh.creation.revolve([(0,1.09),(.14,1.09),(.23,1.26),(.18,1.41),
                                   (.1,1.46),(.11,1.5),(.08,1.5),(.07,1.45),
                                   (.15,1.4),(.2,1.26),(.12,1.12),(0,1.12)],sections=16)
    pot.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    yield 'clay',pot


def kiln():
    for s in (-1,1):
        for j in range(8):
            yield 'brick',block(*sorted((3*s,3.5*s)),j*.25,(j+1)*.25,-5,5)
        # Raised floor and a fire channel through each step.
        yield 'hearth',block(*sorted((1*s,3*s)),0,.5,-5,5)
    for a in np.arange(24)*np.pi/24:
        for j in range(12):
            m = block(3,3.5,0,1,-5+j*10/12,-5+(j+1)*10/12)
            r,t,_ = m.vertices.copy().T
            m.vertices[:,0] = r*np.cos(a+t*np.pi/24)
            m.vertices[:,1] = 2+r*np.sin(a+t*np.pi/24)
            yield 'brick' if j%3 else 'clay',m


def hall(central):
    h = 10 if central else 6
    for z in (-4,0,4):
        yield from wedged_bent(6,z,0,h)
        for s in (-1,1):
            yield from tokyo(6*s,h,z,-np.sign(z))
        yield 'king',block(-.22,.22,h-.39,h+3.6,z-.2,z+.2)
    def pitch(x,z):
        return h+4-.5*np.abs(x)
    for s in (-1,1):
        for role,a,b,base in [('keta',5.78,6.22,h+.64),('ridge',0,.22,h+3.6)]:
            beam = block(*sorted((a*s,b*s)),base,h+4,-4.9,4.9)
            x,y,z = beam.vertices.T
            y[y>base] = pitch(x[y>base],0)
            yield role,beam
        for z in np.linspace(-4.75,4.75,20):
            yield slope('rafter',*sorted((0,8*s)),z-.09,z+.09,pitch,.24)
        for j in range(20):
            for k in range(28):
                yield slope('kawara',*sorted((j*.4*s,(j+1)*.4*s)),
                            -5+k*10/28,-5+(k+1)*10/28,lambda x,z:pitch(x,z)+.24,.12)
        yield slope('cap',*sorted((0,.22*s)),-5,5,lambda x,z:pitch(x,z)+.36,.42)
    if central:
        yield from kiln()
    else:
        for x in (-4,0,4):
            for z in (-3,0,3):
                yield from place(wheel(),x,z)
                yield 'seat',block(x-.55,x+.55,0,.55,z+.88,z+1.32)


def members():
    for i in range(9):
        y,z = 2*i,10*i
        yield 'ishi',block(-27,27,-1,y-.2,z-5,z+5)
        for j in range(40):
            yield 'board',block(-27,27,y-.2,y,z-5+j/4,z-5+(j+1)/4)
        for x in (-18,0,18):
            for role,m in place(hall(x==0),x,z):
                m.vertices[:,1] += y
                yield role,m
        if i<8:
            for s in (-1,1):
                for j in range(12):
                    yield 'tread',block(9*s-1,9*s+1,y,y+(j+1)/6,z+1+j/3,z+1+(j+1)/3)
