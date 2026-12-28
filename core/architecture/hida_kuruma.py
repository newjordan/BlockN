"""Nine Takayama-inspired giant yatai around a common puppet stage. Y up, metres."""
from math import pi, sin, cos
import trimesh
from .garan import place
from .kigumi import block, wedged_bent, sori, mitesaki
from .kochi_yosakoi import sleeve

LIMIT = 2*pi/5
LANDING = 4.56+6*cos(LIMIT)
RADIUS = 24-6*sin(LIMIT)


def bridge(angle):
    """Paired parallelograms carry a horizontal deck outward as the links descend."""
    if not 0 <= angle <= LIMIT:
        raise ValueError('bridge stroke')
    dy,dz = 6*cos(angle),6*sin(angle)
    rot = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for s in (-1,1):
        for z in (4,7):
            for y,u,role in ((4,z,'foot'),(4+dy,z+dz,'head')):
                yield role,sleeve(s*2-.28,s*2+.28,0,32).apply_translation([0,y,u])
                yield 'eye',sleeve(s*2.64-.24,s*2.64+.24,0,32).apply_transform(rot).apply_translation([0,y,u])
                yield 'pin',trimesh.creation.cylinder(radius=.2,sections=32,
                            segment=[[s*1.57,y,u],[s*3.03,y,u]])
                for x in (1.64,2.96):
                    ring = sleeve(s*x-.06,s*x+.06,0,32)
                    ring.vertices[:,1:] *= .2/.205
                    yield 'stop',ring.apply_translation([0,y,u])
            arm = block(s*2.64-.24,s*2.64+.24,.36,5.64,-.23,.23)
            yield 'link',arm.apply_transform(rot).apply_translation([0,4,z])
        yield 'runner',block(s*2-.28,s*2+.28,4.36+dy,4.46+dy,2+dz,10+dz)
        for i in range(9):
            z = dz+2.1+.97*i
            yield 'upright',block(s*2-.08,s*2+.08,4.56+dy,5.6+dy,z-.08,z+.08)
        yield 'rail',block(s*2-.11,s*2+.11,5.6+dy,5.8+dy,2+dz,10+dz)
    for i in range(40):
        z = dz+2+.2*i
        yield 'plank',block(-2.32,2.32,4.46+dy,4.56+dy,z,z+.2)


def chassis():
    yield 'sole',block(-5.7,5.7,3.2,3.64,-12,2)
    yield 'prow',block(-2.35,2.35,3.2,3.64,2,8)
    for z in (-10,-2):
        yield 'axle',trimesh.creation.cylinder(radius=.28,segment=[[-6.9,1.6,z],[6.9,1.6,z]])
        for s in (-1,1):
            yield 'bolster',block(s*4-.5,s*4+.5,1.88,3.2,z-.45,z+.45)
            for r,R,w,role in ((.28,.52,.84,'hub'),(1.36,1.6,.68,'rim')):
                m = trimesh.creation.annulus(r,R,height=w,sections=48)
                yield role,m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0])).apply_translation([6*s,1.6,z])
            for j in range(12):
                m = block(-.18,.18,.51,1.36,-.08,.08)
                yield 'spoke',m.apply_transform(trimesh.transformations.rotation_matrix(j*pi/6,[1,0,0])).apply_translation([6*s,1.6,z])


def tower(n):
    for j in range(n):
        h = 3.64+7*j
        a = 5-.6*j
        for k in range(-2,3):
            z = k*a/2
            yield from wedged_bent(a,z,h,h+6.4)
            yield 'keta',block(-a-.5,a+.5,h+6.4,h+6.8,z-.2,z+.2)
        for s in (-1,1):
            for k in (-1,0,1):
                x = k*a/2
                yield 'hashira',block(x-.2,x+.2,h,h+6.4,s*a-.2,s*a+.2)
                yield from mitesaki(x,h+3.6,s*a,s)
        for i in range(40):
            x = (a+.5)*(i/20-1)
            yield 'board',block(x,x+(a+.5)/20,h+6.8,h+7,-a-.5,a+.5)
        for turn in range(4):
            def face():
                for i in range(4):
                    x = a*(i/2-.75)
                    w = a/4-.2
                    yield 'brocade',block(x-w,x+w,h,h+1.8,-a-.06,-a+.06)
                    for k in range(-3,4):
                        u = x+k*w/4
                        yield 'gold',block(u-.035,u+.035,h+.9-.21*(4-abs(k)),h+.9+.21*(4-abs(k)),-a-.1,-a-.06)
                    yield 'cord',block(x-.04,x+.04,h+3.35,h+6.4,-a-.49,-a-.41)
                    yield 'lantern',trimesh.creation.cylinder(radius=.36,height=1.2,sections=12,segment=[[x,h+2.15,-a-.45],[x,h+3.35,-a-.45]])
            yield from place(face(),0,0,turn)
        yield from sori(a+2.7,a+2.7,2.8,1.8,h+5.04,rows=7)
    y = 3.64+7*n
    yield from sori(a,a,a-.35,3,y,rows=8)
    yield 'finial',block(-.36,.36,y+3,y+5,-.36,.36)


def members():
    yield 'court',block(-53,53,-.4,0,-53,53)
    for i in range(9):
        angle = i*2*pi/9
        rot = trimesh.transformations.rotation_matrix(angle,[0,1,0])
        for stream in (chassis(),place(tower(3+i%3),0,-6),bridge(LIMIT-i%3*.46)):
            for role,m in stream:
                yield role,m.apply_translation([0,0,-34]).apply_transform(rot)
        for x in range(-5,6,2):
            yield 'stagepost',block(x-.3,x+.3,0,LANDING-.5,-17,-16.4).apply_transform(rot)
    stage = trimesh.creation.cylinder(radius=RADIUS/cos(pi/9),height=.5,sections=9)
    stage.apply_transform(trimesh.transformations.rotation_matrix(-7*pi/18,[0,0,1]))
    yield 'stage',stage.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,LANDING-.25,0])
