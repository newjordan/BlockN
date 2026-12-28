"""Imagined Shan-shan dance palace. Nineteen umbrella courts, metres, Y up."""
from math import cos, sin, tan, tau, hypot
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock

PITCH = tau/16


def bored(xs, zs, keep, radius):
    """Round the eight edges of a gridded through-hole onto one pitch circle."""
    ys = [-.32,-.1,0,.1,.32]
    mesh = cut_stock(xs,ys,zs,lambda i,j,k: keep(i,j,k) and not (xs[i] in (-.1,0) and j in (1,2)))
    for p in mesh.vertices:
        x,y,z = p
        if max(abs(x),abs(y))==.1:
            p[:2] *= radius/hypot(x,y)
    return mesh


def fork(angle):
    """One runner stave. Tangent-cut flanks; an octagonal axle inside a loose eye."""
    cheek = bored([-.86,-.46,-.1,0,.1,.38],[-.5,-.12,.12,.5],
                  lambda i,j,k: i==0 or k!=1,.09)
    for p in cheek.vertices:
        p[0] += 1.6
        if abs(p[2])==.5:
            p[2] *= 2*p[0]*tan(PITCH/2)
    yield 'fork',cheek
    yield 'axle',trimesh.creation.cylinder(.09,height=.58,sections=8).apply_translation([1.6,0,0])
    eye = bored([-.26,-.1,0,.1,7.5],[-.11,.11],lambda *args: True,.104)
    yield 'stay',eye.apply_transform(rotation_matrix(angle,[0,0,1])).apply_translation([1.6,0,0])


def canopy(h,a,scheme):
    if not .18<=a<=1.1:
        raise ValueError('runner out of travel')
    drop = 15*sin(a)
    yield 'mast',rod((0,-3,0),(0,h+2,0),.73)
    yield 'gilt',rod((0,h+2,0),(0,h+3,0),.32)
    for i in range(16):
        u = i*PITCH
        turn = rotation_matrix(-u,[0,1,0])
        for role,m in fork(a):
            yield role,m.apply_transform(turn).apply_translation([0,h-drop,0])
        yield 'boss',sector(.73,1.76,h-.33,.66,u,u+PITCH)
        r = 1.6+15*cos(a)
        yield 'rib',rod((1.6,h,0),(r,h-drop,0),.147).apply_transform(turn)
        yield 'bell',rod((r,h-drop-1,0),(r,h-drop,0),.205).apply_transform(turn)
        for j in range(24):
            role = ('gilt' if j in (3,18,22) else 'ivory' if j in (4,17) else
                    ('red','indigo','jade')[(scheme+i//2+(j>18))%3])
            for k in range(4):
                v = u+k*PITCH/4
                yield role,sector(1.6+j*.625*cos(a),1.6+(j+1)*.625*cos(a),
                                  h+.16-j*.625*sin(a),.085,v,v+PITCH/4,-tan(a))


def court():
    """Hexagonal dance dais, three rising spectator banks between six processional aisles."""
    for i in range(6):
        turn = rotation_matrix(-tau*i/6,[0,1,0])
        for j in range(50):
            r = .75+.335*j
            plank = block(r,r+.335,-.2,0,-1,1)
            plank.vertices[:,2] *= plank.vertices[:,0]*tan(tau/12)
            yield 'board',plank.apply_transform(turn)
        for z in range(-8,9,4):
            start = max(1,abs(z)/tan(tau/12))
            yield 'tie',block(start,17.5,-.72,-.2,z-.19,z+.19).apply_transform(turn)
            for x in range(17,int(start),-4):
                yield 'pile',block(x-.27,x+.27,-3,-.72,z-.27,z+.27).apply_transform(turn)
        for side in (-1,1):
            for j in range(3):
                x = 13+j*1.35
                y = .48*(j+1)
                z,w = sorted((side*1.8,side*(7+j*.7)))
                yield 'tier',block(x,x+1.35,0,y,z,w).apply_transform(turn)
                for k in range(7):
                    b = z+(w-z)*k/7
                    yield 'seat',block(x+.57,x+1.26,y,y+.34,b,b+.68).apply_transform(turn)


def members():
    for i in range(-2,3):
        for j in range(-2,3):
            ring = max(abs(i),abs(j),abs(i+j))
            if ring>2:
                continue
            pos = [35*(i+j/2),0,35*j*sin(tau/6)]
            angle = .24 if not ring else .32 if ring==1 else (.22,.52,.84)[(i-j)%3]
            for stream in (court(),canopy(34-7*ring,angle,ring)):
                for role,m in stream:
                    yield role,m.apply_translation(pos)
