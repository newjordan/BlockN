"""Sibiu Roata — imagined Saxon wheelwrights' guild, metres, Y up."""
from math import pi, tan, sin, cos
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock

TURN = pi/8
T = tan(TURN/2)


def hub(draw=.14):
    """Mitred nave stave and shouldered spoke. Drive the key down inside
    the nave: the outer face stays plumb against the inner arris.
    """
    stave = cut_stock([-.5,-.18,.18,.5],[-.6,-.25,.25,.6],[2,3],
                      lambda i,j,k: (i,j)!=(1,1))
    for p in stave.vertices:
        if abs(p[0])==.5:
            p[0] *= 2*T*p[2]
    yield 'nave',stave
    spoke = cut_stock([-.33,-.18,-.1,.1,.18,.33],[-.4,-.25,.25,.4],
                      [1.42,1.77,2,3,12.5],lambda i,j,k: k==3 or
                      (0<i<4 and j==1 and (i,k)!=(2,1)))
    key = block(-.1,.1,-.81,.81,1.77,2)
    for mesh in (spoke,key):
        for p in mesh.vertices:
            if p[2]==1.77:
                p[2] -= draw*p[1]
    yield 'spoke',spoke
    yield 'draw',key


def plank(a,b,y,d,u=-1,v=1,slope=0):
    m = block(u,v,0,d,a,b)
    x,h,z = m.vertices.T
    x[:] *= T*z
    h[:] += y+slope*(b-z)
    return m


def mantle(r,end,y,rise,rows,cols):
    pitch = rise/(r-end)
    for j in range(rows):
        a,b = (r-(r-end)*k/rows for k in (j+1,j))
        h = y+pitch*(r-b)
        for i in range(cols):
            color = 'copper' if j in (0,rows-1) else ('clay' if (i+j)%3 else 'ember')
            yield color,plank(a,b,h,.105,2*i/cols-1,2*(i+1)/cols-1,pitch)
        yield 'gold',plank(a,b,h+.105,.1,-1,-.92,pitch)
        for i in (-.72,0,.72):
            yield 'rafter',plank(a,b,h-.31,.31,i-.068,i+.068,pitch)


def wheel():
    # Upright sample wheel on the workbench; sixteen mitred felloes.
    yield 'axle',rod((0,2.52,7.64),(0,2.52,8.36),.28)
    for i in range(16):
        turn = rotation_matrix(i*TURN,[0,0,1])
        for role,a,b,w in [('felloe',1.18,1.36,.12),('iron',1.36,1.41,.13)]:
            m = plank(a,b,-w,2*w).apply_transform(rotation_matrix(-pi/2,[1,0,0]))
            yield role,m.apply_transform(turn).apply_translation((0,2.52,8))
        yield 'ray',rod((.27*sin(i*TURN),2.52+.27*cos(i*TURN),8),
                        (1.18*sin(i*TURN),2.52+1.18*cos(i*TURN),8),.048)


def bay(h,door):
    yield 'ishi',plank(.04,13,-.8,.48)
    for j in range(24):
        yield 'board',plank(.04+j*.54,.58+j*.54,-.32,.32)
    if door:
        for x in (-1.74,1.74):
            yield 'ishi',block(x-.49,x+.49,0,.62,11.4,12.6)
            yield 'oak',block(x-.33,x+.33,.62,h-1.6,11.65,12.35)
        yield 'lintel',block(-2.16,2.16,h-1.6,h-1,11.58,12.42)
    else:
        yield 'ishi',block(-.69,.69,0,.62,11.31,12.69)
        yield 'oak',block(-.43,.43,.62,h-1,11.57,12.43)
        for hand in (-1,1):
            yield 'brace',rod((hand*.31,h-3,12),(hand*2.04,h-1,12),.17)
        yield "brace",rod((0,h-4,12),(0,h-1.2,9.25),.19)
    yield 'rim',plank(11.55,12.45,h-1,.6)
    if not door:
        yield 'bench',block(-1.4,1.4,.9,1.11,7.44,8.56)
        for x in (-1,1):
            yield 'oak',block(x-.14,x+.14,0,.9,7.65,8.35)
        yield from wheel()
    yield 'gallery',plank(9,11.57,h-1.2,.2)
    for i in range(-8,8):
        yield 'rail',plank(9,9.12,h-1,.91,i/8,(i+.35)/8)
    yield 'rail',plank(9,9.16,h-.09,.12)
    for role,m in hub():
        yield role,m.apply_translation((0,h,0))
    # Crown over the open well. Outer struts meet the sloping mantle.
    yield 'king',block(-.23,.23,h+.6,h+10,2.27,2.73)
    yield 'brace',rod((0,h+.4,11.7),(0,h+8.9,2.72),.21)
    yield 'rim',plank(2,3,h+10,.49)
    cap = plank(11.55,12.45,h+.4,1)
    for p in cap.vertices:
        if p[1]>h+1:
            p[1] = h+.69+.45*(14-p[2])
    yield 'rim',cap
    yield from mantle(14,10,h+1,1.8,5,18)
    yield from mantle(10,3,h+2.8,7.69,15,14)
    yield 'oak',block(-.14,.14,h+10.49,h+14,2.36,2.64)
    yield 'glass',plank(2.44,2.56,h+10.49,3.51)
    yield 'rim',plank(2,3.95,h+14,.45)
    yield from mantle(3.95,.13,h+14.76,10,12,6)


def members():
    for x,z,h in [(0,0,24),(-25,-25,10),(25,-25,10),(-25,25,16),(25,25,16)]:
        for i in range(16):
            spin = rotation_matrix(i*TURN,[0,1,0])
            for role,m in bay(h,i%4==2):
                yield role,m.apply_transform(spin).apply_translation((x,0,z))
        yield 'gold',rod((x,h+24,z),(x,h+28,z),.17)
        for j,r in enumerate((.45,.69,.45)):
            yield 'gold',rod((x,h+25+j*.35,z),(x,h+25.35+j*.35,z),r)
        if x:
            spin = rotation_matrix((1 if x>0 else -1)*pi/4+(pi/2 if z<0 else 0)*(1 if x>0 else -1),[0,1,0])
            for j in range(24):
                yield 'tread',block(-2,2,-.8,0,13+j*.39,13.39+j*.39).apply_transform(spin)
