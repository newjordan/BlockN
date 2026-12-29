"""Zaan wind court. Imaginary yawing saw cages, direct windshaft drive, Y up."""
import numpy as np
import trimesh
from .kigumi import block


def turn(m,t,axis=(0,1,0)):
    return m.apply_transform(trimesh.transformations.rotation_matrix(t,axis))


def pierced(radius,x,bore,a,b,square=False):
    # Matched radial loops; square slipper corners fall on diagonal samples.
    t = np.arange(48)*np.pi/24
    u = np.column_stack((np.cos(t),np.sin(t)))
    outer = radius*u
    if square:
        outer /= np.max(abs(u),axis=1)[:,None]
    loops = [np.column_stack((p,np.full(48,z))) for p,z in
             [(outer,a),(outer,b),(u*bore+[x,0],b),(u*bore+[x,0],a)]]
    faces = []
    for i in range(192):
        j = i+1 if i%48!=47 else i-47
        k,l = (i+48)%192,(j+48)%192
        faces.extend([(i,j,k),(j,l,k)])
    return trimesh.Trimesh(np.vstack(loops),faces,process=False)


def rotor():
    yield 'wheel',pierced(1.72,1.2,.18,-.4,0)
    yield 'peg',trimesh.creation.cylinder(.18,height=1.2,sections=48).apply_translation([1.2,0,.1])
    yield 'shaft',trimesh.creation.cylinder(.43,height=8,sections=48).apply_translation([0,0,-4.4])
    for i in range(4):
        def blade(m):
            return turn(m,i*np.pi/2,(0,0,1))
        yield 'stock',blade(block(-.2,.2,.4,15,-8.4,-8))
        for j in range(31):
            y = 3+.39*j
            yield 'rung',blade(block(-.55,2.8,y,y+.08,-8,-7.89))
        for j in range(7):
            x = .3+j*.39
            yield 'lath',blade(block(x,x+.07,3,14.8,-7.89,-7.8))
        yield 'sail',blade(block(.32,2.69,6,14.8,-7.8,-7.77))


def yoke():
    yield 'jaw_start',block(-2,2,.34,.68,.08,.6)
    yield 'jaw',block(-2,2,-.68,-.34,.08,.6)
    for s in (-1,1):
        x = 1.8*s
        yield 'cheek',block(x-.2,x+.2,-.34,.34,.08,.6)
        yield 'stile',block(x-.2,x+.2,-13,-.68,.08,.6)
    for y in (-13,-5):
        yield 'rail',block(-1.6,1.6,y,y+.4,.08,.6)
    for x in np.linspace(-1.4,1.4,15):
        yield 'blade',block(x-.018,x+.018,-12.6,-5,.18,.5)


def cage():
    yield 'crown',turn(trimesh.creation.annulus(3.8,5.25,height=.4,sections=64),np.pi/2,(1,0,0)).apply_translation([0,-2.8,0])
    for z in (-4,-1):
        yield 'bearing',pierced(.83,0,.44,z-.25,z+.25,True)
        yield 'bed',block(-4.5,4.5,-1.4,-.83,z-.28,z+.28)
        for s in (-1,1):
            x = s*(2.1 if z==-4 else 4.2)
            yield 'stool',block(x-.24,x+.24,-2.6,-1.4,z-.25,z+.25)
    for s in (-1,1):
        x = s*2.2
        yield 'guide',block(x-.2,x+.2,-15,2,.08,.6)
        for z in (-.01,.69):
            yield 'lip',block(x-.52,x+.52,-14,-3,z-.09,z+.09)
        x = s*4.2
        yield 'mast',block(x-.28,x+.28,-2.6,2,-.28,.95)
        for j in range(40):
            z = j*.3-6
            m = block(0,5.7,5,5.24,z,z+.299)
            m.vertices[:,1] -= m.vertices[:,0]*3/5.7
            if s<0:
                m.apply_scale([-1,1,1])
            yield 'kawara',m
    yield 'hanger',block(-4.6,4.6,2,2.42,-.3,.96)
    for x in (-3,0,3):
        y = 5-abs(x)*3/5.7
        yield 'king',block(x-.18,x+.18,2.42,y-.4,-.25,.9)
        beam = block(x-.18,x+.18,y-.4,y,-6,6)
        v = beam.vertices
        v[v[:,1]>y-.1,1] = 5-abs(v[v[:,1]>y-.1,0])*3/5.7
        yield 'purlin',beam
    yield 'ridge',block(-.17,.17,5.24,5.6,-6,6)


def tower(height):
    h = height-3
    yield 'race',turn(trimesh.creation.annulus(3.8,5.25,height=.4,sections=64),np.pi/2,(1,0,0)).apply_translation([0,h-.2,0])
    for i in range(8):
        def face(m):
            return turn(m,i*np.pi/4)
        def taper(m):
            v = m.vertices
            r = 9-4*v[:,1]/(h-.4)
            v[:,0] *= r*np.tan(np.pi/8)
            v[:,2] += r
            return face(m)
        for j in range(96):
            a,b = (h-.4)*np.array([j,j+1])/96
            if j%24 not in range(13,20):
                yield 'clap',taper(block(-1,1,a,b-.009,0,.11))
            else:
                for s in (-1,1):
                    yield 'clap',taper(block(.65*s-.35,.65*s+.35,a,b-.009,0,.11))
            if j%24 in (12,19):
                yield 'fascia',taper(block(-.36,.36,a,b,.11,.23))
        for s in (-1,1):
            yield 'post',taper(block(.79*s-.09,.79*s+.09,0,h-.4,-.55,0))
        for y in np.linspace(0,h-.86,9):
            yield 'tie',taper(block(-.7,.7,y,y+.46,-.55,0))
        for j in range(28):
            m = block(j/14-1,(j+1)/14-1,8,8.3,7.85,12)
            m.vertices[:,0] *= m.vertices[:,2]*np.tan(np.pi/8)
            yield 'board',face(m)
        for j in range(23):
            x = (j-11)*.42
            yield 'renji',face(block(x-.055,x+.055,8.3,9.5,11.6,11.74))
        yield 'fascia',face(block(-4.82,4.82,9.5,9.66,11.55,11.8))
        for x in (-2,2):
            yield 'pier',face(block(x-.25,x+.25,0,8,10,10.5))
            yield 'joist',face(block(x-.19,x+.19,7.5,8,7.9,12))


def members():
    for i in range(-2,3):
        h = 34-3*abs(i)
        base = [36*i,0,7*abs(i)]
        for r,m in tower(h):
            yield r,m.apply_translation(base)
        for stream in (cage(),rotor(),[('slipper',pierced(.34,0,.183,.08,.6,True).apply_translation([1.2,0,0]))],yoke()):
            for r,m in stream:
                yield r,m.apply_translation([base[0],h,base[2]])
        for j in range(-36,36):
            yield 'board',block(base[0]+j*.5,base[0]+j*.5+.498,-.3,0,-16,32)
        for x in range(-16,18,4):
            for z in range(-14,32,4):
                yield 'pier',block(base[0]+x-.3,base[0]+x+.3,-3,-.3,z-.3,z+.3)
