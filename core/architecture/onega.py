"""Onega: a northern lake church of hewn pine and silver aspen, Y up."""
from math import pi, sin, cos, sqrt, tan
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W

T = tan(pi/8)
STAGES = ((12, 0, 30), (8, 12, 25), (4, 22, 25), (1.8, 32, 18))


def turn(mesh, i):
    c,s = cos(i*pi/4),sin(i*pi/4)
    mesh.vertices = mesh.vertices @ np.array([[c,0,-s],[0,1,0],[s,0,c]])
    return mesh


def log(radius, upper, jamb=0):
    """Two skew saddles, or a single saddle and a square door reveal.

    Along each face of the log solve the two adjacent wall strip equations
    for x. The tails run past the outer shoulders by at least 300 mm.
    """
    cells = {(i,j,0) for i in range(5) for j in range(2)
             if i%2==0 or j==int(upper)}
    if jamb:
        cells = {p for p in cells if jamb*(p[0]-2)>=0}
    vertices, ids, faces = [], {}, []

    def index(p):
        if p not in ids:
            i,j,k = p
            z = .2*(2*k-1)
            a = radius*T-z
            b = .2*sqrt(2)
            end = radius*T+.8
            x = (-end,-a-b,-a+b,a-b,a+b,end)[i]
            if jamb and i==2+(jamb<0):
                x = jamb*1.3
            ids[p] = len(vertices)
            vertices.append((x,.2*j,radius+z))
        return ids[p]

    for cell in sorted(cells):
        for axis in range(3):
            for side in (-1,1):
                other = list(cell)
                other[axis] += side
                if tuple(other) in cells:
                    continue
                quad = []
                for u,v in ((0,0),(1,0),(1,1),(0,1)):
                    p = list(cell)
                    p[axis] += int(side>0)
                    p[(axis+1)%3] += u
                    p[(axis+2)%3] += v
                    quad.append(index(tuple(p)))
                a,b,c,d = quad[::side]
                faces.extend(((a,b,c),(a,c,d)))
    return trimesh.Trimesh(vertices,faces,process=False)


def crown(radius, y, door=False):
    for i in range(8):
        for jamb in ((-1,1) if door and i==4 else (0,)):
            m = turn(log(radius,i%2,jamb),i)
            yield ('caplog' if i%2 else 'silllog'),m.apply_translation([0,y,0])


def onion(r):
    # Individual tapered shingles follow a swelling drum and drawn-out point.
    profile = [.43,.43,.43,.45,.62,.79,.92,.99,1,.97,.9,.79,.65,.49,.34,.21,.12,.07]
    for j,(a,b) in enumerate(zip(profile,profile[1:])):
        for i in range(32):
            angle = (i+_U)*pi/16
            rho = r*(a+(b-a)*_V-.055+.055*_W)
            yield ('drum' if j<3 else ('silver','aspen','pearl')[(i*7+j*5+i//4)%3]),solid(
                np.column_stack((rho*np.sin(angle),r*.15*(j+_V),rho*np.cos(angle))))
    yield 'spire',block(-.06,.06,2.54*r,2.55*r+1.6,-.06,.06)
    for h,w in ((.45,.32),(.94,.54),(1.32,.23)):
        arm = block(-w,w,2.55*r+h,2.55*r+h+.09,-.055,.055)
        if h==.45:
            arm.vertices[:,1] += .38*arm.vertices[:,0]
        yield 'spire',arm


def barrel(a):
    """Bochka: swept ogee shingles on projecting ribs, over a corbelled verge."""
    w = a*T
    for s in (-1,1):
        for k in range(3):
            x = s*(w-.48)
            yield 'corbel',block(x-.14,x+.14,.24*k,.24*(k+1),a-3.75,a+.6+.43*k)
    for j in range(24):
        u = (j+_U)/12-1
        y = .72+2.6*(1-abs(u)**.65)**.57
        for k in range(14):
            z = a-3.75+(k+_W)*.38
            yield ('shake' if (j+k)%3 else 'bark'),solid(np.column_stack((w*u,y+.12*_V,z)))
        yield 'verge',solid(np.column_stack((w*u,.72+(y-.72+.12)*_V,a+1.46+.11*_W)))


def members():
    yield 'lake',block(-50,50,-1.5,-1,-50,50)
    yield 'islet',trimesh.creation.cylinder(20,1.04,sections=16).apply_transform(
        trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,-.68,0])
    for a,base,n in STAGES:
        top = base+.4*n
        for j in range(n):
            for role,m in crown(a,base+.4*j,base==0 and j<9):
                yield role if j%2==0 else role+'Dark',m
        if a==1.8:
            for role,m in onion(3):
                yield role,m.apply_translation([0,top,0])
            continue
        inner = a-4 if a>4 else 1.8
        for i in range(8):
            for j in range(20):
                z = inner-.2+(a-inner)*(j+_W)/20
                yield 'deck',turn(solid(np.column_stack(((2*_U-1)*T*z,top-.24+.24*_V,z))),i)
            if a>4 or not i%2:
                for role,m in barrel(a) if a>4 else ():
                    yield role,turn(m.apply_translation([0,top,0]),i)
                for role,m in onion({12:2.55,8:1.94,4:1.52}[a]):
                    yield role,turn(m.apply_translation([0,top+(3.44 if a>4 else 0),a]),i)
            if base:
                # Through girders reach the opposing wall heads below the new masts.
                # Parallel joist bed carries the entire inset octagon.
                if i==0:
                    for k in range(-11,12):
                        x = k*inner/10
                        yield 'girder',block(x-inner/20,x+inner/20,base-.64,base-.24,-a+.18,a-.18)
                        for side in (-1,1):
                            lo,hi = sorted((side*(inner-.35),side*(a-.2)))
                            yield 'plank',block(x-inner/20,x+inner/20,base-.24,base,lo,hi)
                    for side in (-1,1):
                        lo,hi = sorted((side*(inner-.35),side*(inner+.25)))
                        yield 'plank',block(lo,hi,base-.24,base,-inner+.35,inner-.35)
            # Eight radial banks of supports carry each inset wall to the raft.
            for j in range(1,5):
                x = inner*T*(j-2.5)/2
                yield 'mast',turn(block(x-.18,x+.18,base,top-.24,inner-.18,inner+.18),i)
    for i in range(8):
        yield 'sill',turn(block(-5,5,-.16,0,11.8,12.2),i)
    for j in range(80):
        yield 'board',block(-12,12,-.16,0,-12+.3*j,-11.7+.3*j)
    for k in range(32):
        yield 'tread',block(-1.7,1.7,-.19,0,-24+.375*k,-23.625+.375*k)
        if k%4==0:
            for x in (-1.4,1.4):
                yield 'pile',block(x-.14,x+.14,-1.3,-.19,-24+.375*k,-23.72+.375*k)
    # Iconostasis: five registers with open royal doors and gilt reveals.
    for j in range(5):
        for i in range(-7,8):
            if j<2 and abs(i)<2:
                continue
            x,y = i*.92,j*1.42
            yield 'frame',block(x-.46,x+.46,y,y+1.42,6.6,6.82)
            yield 'gold',block(x-.4,x+.4,y+.08,y+1.34,6.54,6.6)
            yield ('blue','ochre','wine')[(i+j)%3],block(x-.32,x+.32,y+.16,y+1.26,6.5,6.54)
            for d in range(8):
                leaf = block(-.04,.04,-.065,.065,-.04,0)
                leaf.apply_translation([.19,0,0]).apply_transform(
                    trimesh.transformations.rotation_matrix(d*pi/4,[0,0,1]))
                yield 'gold',leaf.apply_translation([x,y+.82,6.5])
