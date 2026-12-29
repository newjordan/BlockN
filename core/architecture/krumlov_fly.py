"""Český Krumlov fly palace — imagined five-stage scenery exchange, metres Y up."""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock


def facets(mesh):
    # Fold the corner strips of both the bore and blank onto matching flats.
    yz = mesh.vertices[:,1:]
    for r,d in ((.3,.23),(.8,.4)):
        total = abs(yz).sum(1)
        corner = np.isclose(abs(yz).max(1),r) & (total>r+d)
        yz[corner] *= ((r+d)/total[corner])[:,None]
    # A folded end-cap quad can have three collinear vertices. Swap its diagonal.
    faces = mesh.faces.copy()
    for index in np.flatnonzero(mesh.area_faces<1e-10):
        a,b,c = np.roll(faces[index],-np.argmax(np.linalg.norm(
            mesh.triangles[index]-np.roll(mesh.triangles[index],-1,axis=0),axis=1)))
        other, = np.flatnonzero((faces==a).any(1)&(faces==b).any(1)&(np.arange(len(faces))!=index))
        d, = set(faces[other])-{a,b}
        faces[index],faces[other] = (a,d,c),(d,b,c)
    mesh.faces = faces
    return mesh


def spindle(draw=0):
    """Full-length pair of opposed feather keys, threaded before journalling."""
    z = [-.3,-.23,-.07,.07,.23,.3]
    shaft = cut_stock([-10,10],[-.3,-.23,-.12,0,.12,.23,.3],z,
                      lambda i,j,k: k!=2 or j not in (0,5))
    yield 'arbor',facets(shaft)
    for sign in (-1,1):
        pose = rotation_matrix(np.pi if sign<0 else 0,[1,0,0])
        key = block(-10,10,.23,.4,-.07,.07)
        yield 'feather',key.apply_transform(pose).apply_translation([sign*draw,0,0])
        for x in (-6,6):
            half = cut_stock([x-1,x+1],[0,.23,.3,.4,.8],[-.8,-.4,*z,.4,.8],
                             lambda i,j,k: k in (0,1,7,8) or j>=2 and (j>=3 or k!=4))
            yield 'shell' if sign>0 else 'lower',facets(half).apply_transform(pose)


def bearing(radius,length,x):
    m = trimesh.creation.cylinder(radius,length,sections=24)
    return m.apply_transform(rotation_matrix(np.pi/2,[0,1,0])).apply_translation([x,0,0])


def flight(drop):
    yield from spindle()
    for s in (-1,1):
        yield 'journal',bearing(.22,1.6,10.8*s)
        ring = trimesh.creation.annulus(.224,.55,.7,sections=24)
        yield 'bush',ring.apply_transform(rotation_matrix(np.pi/2,[0,1,0])).apply_translation([11*s,0,0])
        x = s*6
        yield 'line',block(x-.035,x+.035,-drop,0,.8,.87)
    yield 'batten',block(-8,8,-drop-.24,-drop,.71,.96)
    for s in (-1,1):
        for i in range(12):
            x = s*(7.75-i*.5)
            depth = 9 if i<5 else 3-.32*(i-5)
            yield ('lake','wine','gold','wine')[(i+int(drop))%4],block(
                x-.25,x+.25,-drop-.24-depth,-drop-.24,.77,.9)


def crown(h):
    # Two pitches round a square lantern; the mitres track the hip at each course.
    profile = [(14,h),(10,h+9),(2,h+12)]
    for q in range(4):
        pose = rotation_matrix(q*np.pi/2,[0,1,0])
        for (a,b),(c,d) in zip(profile,profile[1:]):
            for i in range(12):
                for j in range(36):
                    tile = block(j/18-1,(j+1)/18-1,i/12,(i+1)/12,0,.16)
                    v = tile.vertices
                    radius = a+(c-a)*v[:,1]
                    v[:,0] *= radius
                    v[:,1] = b+(d-b)*v[:,1]+v[:,2]
                    v[:,2] = radius
                    yield 'copper' if j%9 else 'seam',tile.apply_transform(pose)
            for j in range(-12,13):
                r = block(j/13-.006,j/13+.006,b-.38,b,c,a)
                v = r.vertices
                v[:,0] *= v[:,2]
                v[:,1] += (a-v[:,2])*(d-b)/(a-c)
                yield 'rafter',r.apply_transform(pose)
    yield 'lantern',block(-2,2,h+11.6,h+16,-2,2)
    for i,r in enumerate([2.7,2.3,1.9,1.6,1.65,1.85,2,1.9,1.6,1.15,.7,.42,.22]):
        y = h+16+i*.55
        bulb = trimesh.creation.cylinder(r,.55,sections=16)
        yield 'gold' if i in (0,10,12) else 'copper',bulb.apply_transform(
            rotation_matrix(np.pi/2,[1,0,0])).apply_translation([0,y+.275,0])


def theatre(h):
    yield from crown(h)
    for i in range(192):
        z = -13+i*.25
        yield 'board',block(-13,13,-.3,0,z,z+.248)
    for s in (-1,1):
        x = s*11
        for z in range(-12,13,3):
            yield 'ishi',block(x-.8,x+.8,0,.6,z-.8,z+.8)
            yield 'mast',block(x-.45,x+.45,.6,h-3.55,z-.45,z+.45)
            yield 'head',block(x-.45,x+.45,h-2.45,h-.76,z-.45,z+.45)
            if abs(z)==12:
                yield 'neck',block(x-.45,x+.45,h-3.55,h-2.45,z-.45,z+.45)
            if s==1:
                yield 'tie',block(-11.45,11.45,h-.76,h-.38,z-.2,z+.2)
        for y in range(3,h-4,4):
            yield 'gold',block(x-.6,x+.6,y,y+.3,-12.5,12.5)
            for j in range(8):
                z = j*3-12
                yield 'cream',block(x-.12,x+.12,y+.3,y+3.95,z+.45,z+2.55)
                for k in range(5):
                    a = z+.64+k*.38
                    yield 'window',block(x-.15,x+.15,y+.8,y+3.3,a,a+.24)
    for i in range(-3,4):
        for role,m in flight(h-14-abs(i)*2):
            yield role,m.apply_translation([0,h-3,i*3])
    # Three tiers of polygonal theatre boxes wrapped around the parterre.
    for tier in range(3):
        y = tier*4
        for j in range(32):
            pose = rotation_matrix((j-15.5)*np.pi/32,[0,1,0])
            pose[2,3] = 14
            for role,a,b,c,d in [('box',9,13,0,.4),('wine',9,9.24,.4,1.5),
                                  ('gold',8.9,9.3,1.5,1.65),('cream',12.65,13,.4,4),
                                  ('seat',10,11,.4,.95),('seat',11,12,.4,1.42)]:
                m = block(-1,1,y+c,y+d,a,b)
                m.vertices[:,0] *= m.vertices[:,2]*np.tan(np.pi/64)
                yield role,m.apply_transform(pose)
            yield 'column',block(-.13,.13,y+.4,y+4,9.32,9.58).apply_transform(pose)
    for i in range(11):
        for j in range(-6,7):
            yield 'seat',block(j-.45,j+.45,0,.65,11+i,11.62+i)


def members():
    for i in range(-2,3):
        for role,m in theatre(40-8*abs(i)):
            yield role,m.apply_translation([31*i,0,-8*abs(i)])
