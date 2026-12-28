"""Lucerne-inspired Star of the Lake. Three 72 m tied bows, Y up, metres."""
from math import pi, cos, sin
import trimesh
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock


def bow(z):
    return 4+18*(1-((z-48)/36)**2)


def shoe(top):
    """Floor beam end slips over a pendant; two opposing oak cotters underneath."""
    yield 'shoe',cut_stock([-.85,-.36,.36,.85],[3,4],[-.6,-.28,.28,.6],
                           lambda i,j,k: i!=1 or k!=1)
    yield 'pendant',cut_stock([-.36,.36],[2.45,2.7,3,top],[-.28,-.2,-.08,0,.08,.2,.28],
                              lambda i,j,k: j!=1 or k not in (1,4))
    for s in (-1,1):
        yield 'cotter',block(-.75+.09*s,.75+.09*s,2.7,3,.14*s-.06,.14*s+.06)


def crossing():
    for s in (-1,1):
        x = 7*s
        for i in range(18):
            z = 12+4*i
            for j in range(4):
                m = block(x-.55,x+.55,.3*j,.3*j+.3,z,z+4)
                m.vertices[:,1] += bow(m.vertices[:,2])
                yield 'lamella' if j%2 else 'arch',m
        for z in (12,84):
            yield 'heel',block(x-.85,x+.85,3,4,z-.6,z+.6)
            for dx in (-.5,.5):
                yield 'pile',block(x+dx-.3,x+dx+.3,0,3,z-.45,z+.45)
        for i in range(17):
            z = 16+4*i
            for role,m in shoe(bow(z)):
                if role=='pendant':
                    # Scribe both halves of the head to the adjoining bow facets.
                    v = m.vertices
                    top = v[:,1]==bow(z)
                    d = v[top,2]
                    v[top,1] += abs(d)/4*(bow(z+4*(2*(d>0).astype(int)-1))-bow(z))
                yield role,m.apply_translation([x,0,z])
        for h in (5.2,5.65,6.1):
            yield 'rail',block(s*5-.11,s*5+.11,h,h+.16,12,84)
    for k in range(-5,6):
        yield 'chord',block(k-.24,k+.24,4,5,12,84)
    for i in range(360):
        z = 12+i/5
        yield 'board',block(-5.5,5.5,5,5.2,z,z+.2)
    for i in range(19):
        z = 12+4*i
        yield 'beam',block(-6.15,6.15,3,4,z-.6,z+.6)
        yield 'tie',block(-5.6,5.6,10.6,11,z-.18,z+.18)
        for s in (-1,1):
            x = s*4.6
            yield 'post',block(x-.22,x+.22,5.2,10.6,z-.22,z+.22)
            yield 'knee',rod((x,8.3,z),(s*2.4,10.6,z),.17)
            yield 'queen',rod((x,11,z),(0,15.6,z),.14)
            if i<18:
                for j in range(10):
                    u = z+.2+.4*j
                    yield 'pale',block(s*5-.07,s*5+.07,6.26,6.66,u-.07,u+.07)
                yield 'cap',block(s*5-.14,s*5+.14,6.66,6.82,z,z+4)
                yield 'wind',rod((x,8,z),(x,10.6,z+2),.13)
                yield 'wind',rod((x,10.6,z+2),(x,8,z+4),.13)
            for j in range(12):
                u = s*(.15+.3*j)
                yield ('azure','ivory')[(i+j//3)%2],block(u-.15,u+.15,11,14.9-abs(u),z-.06,z+.06)
        yield 'king',block(-.12,.12,11,15.6,z-.14,z+.14)
    for s in (-1,1):
        yield 'plate',block(s*4.4-.2,s*4.4+.2,11,11.2,12,84)
        for i in range(288):
            z = 12+i/4
            for j in range(20):
                a,b = sorted((s*j*.3,s*(j+1)*.3))
                m = block(a,b,15.84,15.96,z,z+.25)
                m.vertices[:,1] -= abs(m.vertices[:,0])
                yield ('shingle','rust','clay')[(i*13+j*j+i//7)%3],m
            if not i%2:
                m = block(*sorted((0,6*s)),15.6,15.84,z,z+.15)
                m.vertices[:,1] -= abs(m.vertices[:,0])
                yield 'rafter',m
    yield 'ridge',block(-.16,.16,15.96,16.32,12,84)


def hexagon(r,y,h,tip=None):
    m = trimesh.creation.cylinder(radius=r/cos(pi/6),height=h,sections=6)
    if tip is not None:
        m.vertices[m.vertices[:,2]>0,:2] *= tip/r
    return m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,y+h/2,0])


def beacon():
    yield 'island',hexagon(12,4,1.2)
    for i in range(18):
        a = i*pi/9
        x,z = 11*cos(a),11*sin(a)
        yield 'pile',block(x-.45,x+.45,0,4,z-.45,z+.45)
    for k in range(3):
        r,y = 10-2*k,5.2+10*k
        for i in range(6):
            rot = trimesh.transformations.rotation_matrix(i*pi/3,[0,1,0])
            w = r/cos(pi/6)
            yield 'mast',block(w-.4,w+.4,y,y+9,-.4,.4).apply_transform(rot)
            for s in (-1,1):
                yield 'strut',rod((w,y+5,0),(.8*w,y+9,s*.34641*w),.27).apply_transform(rot)
            if k:
                for j in range(15):
                    x = (j-7)*w/16
                    yield 'louvre',block(x-.1,x+.1,y+3,y+9,r-.15,r+.15).apply_transform(rot)
        yield 'gallery',hexagon(r+1.6,y+9,1)
        if k<2:
            skirt = trimesh.creation.annulus((r-.45)/cos(pi/6),(r+2)/cos(pi/6),height=3,sections=6)
            mask = (skirt.vertices[:,2]>0)&((skirt.vertices[:,:2]**2).sum(axis=1)>(r/cos(pi/6))**2)
            skirt.vertices[mask,:2] *= (r-.25)/(r+2)
            yield "slate",skirt.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,y+11.5,0])
    for i in range(36):
        yield 'slate' if i%6 else 'gold',hexagon(8-.21*i,35.2+i*.5,.5,8-.21*(i+1))
    yield 'finial',rod((0,53.2,0),(0,57,0),.22)


def members():
    yield 'lake',block(-85,85,-.5,0,-59,93)
    yield from beacon()
    for i in range(3):
        rot = trimesh.transformations.rotation_matrix(i*2*pi/3,[0,1,0])
        for role,m in crossing():
            yield role,m.apply_transform(rot)
