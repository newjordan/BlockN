"""Yamato horse court — speculative seven-stop shitomi stays. Y up, metres."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent

STEP = np.pi/12


def rotate(points, angle):
    c,s = np.cos(angle),np.sin(angle)
    return np.asarray(points) @ [[c,s],[-s,c]]


def pierced(x, width, cells):
    """Extrude joined YZ polygon frames. Cancel internal end walls at shared rays."""
    vertices, walls = {}, {}
    for outer,inner in cells:
        loops = []
        for contour in (outer,inner):
            loops.append([[vertices.setdefault((u,round(y,10),round(z,10)),len(vertices))
                           for y,z in contour] for u in (x-width/2,x+width/2)])
        (a,b),(c,d) = loops
        for i in range(len(a)):
            j = i-1
            for face in [(a[j],a[i],b[i],b[j]),(c[i],c[j],d[j],d[i]),
                         (a[i],a[j],c[j],c[i]),(b[j],b[i],d[i],d[j])]:
                key = tuple(sorted(face))
                if key in walls:
                    del walls[key]
                else:
                    walls[key] = face
    mesh = trimesh.Trimesh(list(vertices),list(walls.values()),process=False)
    if mesh.volume<0:
        mesh.invert()
    return mesh


def rect(lo,hi,w):
    return np.array([(lo,-w),(hi,-w),(hi,w),(lo,w)])


def quadrant(x):
    edge = np.array([[-1.64,0],[-1.24,0]])
    return pierced(x,.12,[(np.vstack((rotate(edge,(i+.5)*STEP),
                                       rotate(edge[::-1],(i-.5)*STEP))),
                            rotate(rect(-1.5,-1.38,.06),i*STEP)) for i in range(7)])


def shutter(stop):
    if stop not in range(7):
        raise ValueError('no such stay stop')
    tilt = trimesh.transformations.rotation_matrix(stop*STEP,[1,0,0])
    ray = np.arange(32)*np.pi/16
    circle = np.column_stack((np.cos(ray),np.sin(ray)))
    square = circle*.18/np.max(abs(circle),axis=1)[:,None]
    axle = trimesh.creation.cylinder(.08,3.58,sections=32)
    yield 'axle',axle.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    for s in (-1,1):
        x = s*1.38
        yield 'eye',pierced(x,.18,[(square,circle*.082)]).apply_transform(tilt)
        yield 'stile',pierced(x,.18,[(rect(-3.5,-.18,.1),rect(-1.5,-1.38,.06))]).apply_transform(tilt)
        yield 'stay',quadrant(s*1.55)
        yield 'peg',block(*sorted([s*1.23,s*1.69]),-1.498,-1.382,-.058,.058).apply_transform(tilt)
        yield 'journal',pierced(s*1.7,.18,[(square,circle*.08)])
        yield 'jamb',block(*sorted([s*1.61,s*1.79]),-3.5,-.18,-.23,.23)
    for j in range(17):
        y = -.25-.2*j
        yield 'rail',block(-1.29,1.29,y-.045,y+.045,0,.075).apply_transform(tilt)
    for j in range(-7,8):
        yield 'lath',block(.17*j-.03,.17*j+.03,-3.5,-.18,-.065,0).apply_transform(tilt)


def tier(n,r,foot,top,gate=False):
    a,b = 4*n+2,r+2
    head = foot+6
    for j in range(-r*3-1,r*3+1):
        yield 'board',block(-a+1,a-1,foot-.18,foot,j/3,(j+1)/3)
    for i in range(-n,n+1):
        x = 4*i
        yield from place(wedged_bent(r,0,foot,head),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,head,s*r,s)
            yield 'arm',block(x-.12,x+.12,head+.45,head+.55,*sorted([s*(r+.84),s*b]))
            if i<n and not (gate and abs(x+2)<5):
                for role,m in place(shutter((i+n)%7),x+2,-r-.43):
                    if s==1:
                        m.apply_transform(np.diag([-1,1,-1,1]))
                    yield role,m.apply_translation([0,foot+4.7,0])
                yield 'sill',block(x+.2,x+3.8,foot+1,foot+1.2,s*(r+.34)-.18,s*(r+.34)+.18)
                for k in range(12):
                    u = x+.35+.3*k
                    yield 'pale',block(u-.04,u+.04,foot,foot+1,s*r-.06,s*r+.06)
    for s in (-1,1):
        yield 'plate',block(-a,a,head+.55,head+.63,*sorted([s*(b-.65),s*b]))
        yield 'beam',block(-a+1,a-1,head+.64,head+.94,s*(r+.32)-.2,s*(r+.32)+.2)
    run,rise = (b-.5,5) if top else (3,1.72)
    for role,m in sori(a,b,run,rise,head+.94,18 if top else 7):
        if role=='fascia' and abs(m.vertices[:,2].mean())>b-.4:
            shoe = m.copy()
            y = shoe.vertices[:,1].reshape(2,2,2)
            y[:,1,:] = y[:,0,:]
            y[:,0,:] = head+.63
            yield 'shoe',shoe
        yield role,m
    if top:
        yield 'ridge',block(run-a,a-run,head+5.94,head+6.6,-.5,.5)
    else:
        for i in range(-n+1,n):
            yield 'joist',block(4*i-.18,4*i+.18,head-.39,foot+8.66,1-r,r-1)


def members():
    yield 'sand',block(-53,53,-.8,-.18,-24,66)
    for level in range(3):
        yield from tier(5-level,9-2*level,8.84*level,level==2,level==0)
    for s in (-1,1):
        for j in range(3):
            yield from place(tier(3,5,0,True),s*37,28*j,1)
        for x in [6,24]:
            for z in range(12,65,2):
                yield 'stake',block(s*x-.09,s*x+.09,-.18,1.65,z-.09,z+.09)
            for h in [.5,1.25]:
                yield 'beam',block(s*x+.09,s*x+.21,h,h+.16,12,64)
