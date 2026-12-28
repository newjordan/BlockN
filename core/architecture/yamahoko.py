"""Five festival floats in an open-front assembly shed. Y up, parade toward -Z."""
from math import pi, tan
import trimesh
from .kigumi import block, wedged_bent, sori


def wheel(x, z):
    yield 'hub', trimesh.creation.cylinder(.34, segment=[[x-.26,1,z],[x+.26,1,z]])
    for i in range(16):
        turn = trimesh.transformations.rotation_matrix(i*pi/8,[1,0,0])
        for role,a,b,w in [('spoke',.32,.85,.085),('felloe',.84,1,.24)]:
            m = block(-w/2,w/2,a,b,-1,1)
            m.vertices[:,2] *= m.vertices[:,1]*tan(pi/16) if role=='felloe' else .05
            yield role,m.apply_transform(turn).apply_translation([x,1,z])


def chassis():
    for x in (-1.18,1.18):
        yield 'runner',block(x-.15,x+.15,1.18,1.52,-3.6,3.6)
    for z in (-2,2):
        yield 'axle',trimesh.creation.cylinder(.18, segment=[[-2.25,1,z],[2.25,1,z]])
        yield 'bolster',block(-1.59,1.59,1.52,1.82,z-.16,z+.16)
        for s in (-1,1):
            yield from wheel(s*1.87,z)
            x = s*1.18
            # Square lashings: pass below the runner and above the crosspiece.
            for i in range(5):
                d = .185+i*.034
                path = [(x-d,1.16,z-d),(x+d,1.16,z-d),
                        (x+d,1.84,z-d),(x+d,1.84,z+d),
                        (x+d,1.16,z+d),(x-d,1.16,z+d),
                        (x-d,1.84,z+d),(x-d,1.84,z-d)]
                for j,p in enumerate(path):
                    yield 'hemp',trimesh.creation.cylinder(.017,sections=8,segment=[p,path[(j+1)%8]])
    for i in range(13):
        x = (i-6)*.25
        yield 'joist',block(x-.12,x+.12,1.92,2.08,-2.8,2.8)
    for z in (-2,2):
        yield 'sleeper',block(-1.59,1.59,1.86,1.92,z-.15,z+.15)
        for a,b in [(-1.59,-1.53),(-1.33,-1.03),(-.83,.83),(1.03,1.33),(1.53,1.59)]:
            yield 'packer',block(a,b,1.82,1.86,z-.15,z+.15)


def float_frame(color):
    yield from chassis()
    for tier,(width,depth) in enumerate(((1.6,2.4),(1.25,2),(.93,1.6))):
        y = 2.08+2.55*tier
        for i in range(24):
            z = (i-12)*depth/12
            yield 'board',block(-width-.5,width+.5,y,y+.1,z,z+depth/12)
        for s in (-1,1):
            x = s*width
            yield 'girder',block(x-.13,x+.13,y+2.3,y+2.55,-depth,depth)
            yield color,block(x-.04,x+.04,y+.1,y+1.34,-depth+.13,depth-.13)
            for h in (.3,1.28):
                yield 'gilt',block(x-.055,x+.055,y+h,y+h+.055,-depth,depth)
            for j in range(-5,6):
                z = j*depth/6
                yield 'lattice',block(x-.035,x+.035,y+1.34,y+2.3,z-.035,z+.035)
            z = s*(depth-.13)
            yield 'lintel',block(-width-.4,width+.4,y+2.06,y+2.3,z-.13,z+.13)
            for u in (-width,width):
                yield 'pillar',block(u-.13,u+.13,y+.1,y+2.06,z-.13,z+.13)
            for j in range(-6,7):
                u = j*width/7
                yield color if j%2 else 'silk',block(u-.49*width/7,u+.49*width/7,y+.1,y+1.2,z-.04,z+.04)
                yield 'cord',block(u-.014,u+.014,y+1.78,y+2.06,z-.014,z+.014)
                yield 'lantern',trimesh.creation.icosphere(subdivisions=1,radius=.11).apply_scale([1,1.6,1]).apply_translation([u,y+1.65,z])
            yield 'rail',block(-width-.27,width+.27,y+1.2,y+1.32,z-.08,z+.08)
    yield 'crown',block(-1.37,1.37,9.73,9.99,-1.8,1.8)
    yield from sori(1.95,2.55,1.84,1.45,9.87)
    yield 'ridge',block(-.13,.13,11.32,11.7,-1,1)
    yield 'gilt',trimesh.creation.cylinder(.085,segment=[[0,11.7,0],[0,13,0]])
    yield 'gilt',trimesh.creation.icosphere(subdivisions=2,radius=.29).apply_translation([0,13,0])


def shed():
    yield 'yard',block(-23,23,-.3,0,-22,11)
    for x in range(-20,21,8):
        for z in range(-9,10,3):
            yield 'ishi',block(x-.48,x+.48,0,.5,z-.48,z+.48)
        for r,m in wedged_bent(9,-x,.5,14):
            m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
            yield r,m
        for z in range(-6,7,3):
            yield 'post',block(x-.2,x+.2,.5,14,z-.2,z+.2)
        yield 'tie',block(x-.23,x+.23,14,14.48,-10,10)
        for z in range(-9,10,3):
            yield 'strut',block(x-.16,x+.16,14.48,18-.35*abs(z),z-.16,z+.16)
    for z in range(-9,10,3):
        h = 18-.35*abs(z)
        yield 'purlin',block(-22,22,h,h+.3,z-.18,z+.18)
    for s in (-1,1):
        for j in range(99):
            x = (j-49)*.45
            for i in range(13):
                a,b = sorted((s*i*.84,s*(i+1)*.84))
                for role,w,h in [('taruki',.065,18.3),('kawara',.225,18.5)]:
                    m = block(x-w,x+w,h,h+(.2 if role=='taruki' else .13),a,b)
                    m.vertices[:,1] -= .35*abs(m.vertices[:,2])
                    yield role,m
        for i in range(60):
            z = -9+i*.3
            yield 'board',block(s*20.26-.06,s*20.26+.06,0,14,z,z+.3)
    for i in range(160):
        x = -20+i*.25
        yield 'plaster',block(x,x+.25,0,14,9.2,9.36)
    yield 'ridge',block(-22.35,22.35,18.55,18.94,-.23,.23)


def members():
    yield from shed()
    for x,z,color in zip(range(-16,17,8),(2,-5,-15,-5,2),('indigo','scarlet','jade','purple','scarlet')):
        for r,m in float_frame(color):
            yield r,m.apply_translation([x,0,z])
