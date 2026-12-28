"""Toyama glass court. Festival model, not a working hot shop. Metres, Y up."""
from math import pi, sin, cos
import trimesh
from .akita import rod
from .kigumi import block, sori, wedged_bent, tokyo


def socket():
    """Sweep the stepped bore out to a square perimeter over a half turn."""
    profile = [(.21,-.5),(.21,-.17),(.34,-.17),(.34,.17),(.21,.17),(.21,.5),
               (None,.5),(None,-.5)]
    vertices, faces = [], []
    def quad(a,b,c,d):
        faces.extend([(a,b,c),(a,c,d)])
    for i in range(17):
        x,z = cos(i*pi/16),sin(i*pi/16)
        for j,(r,h) in enumerate(profile):
            radius = r or .65/max(abs(x),abs(z))
            vertices.append((x*radius,h,z*radius))
            if i:
                a,b = 8*i+j,8*i+(j+1)%8
                quad(a,b,b-8,a-8)
    # Split each end into the two lands and the central web.
    for a,b,c,d in [(0,1,2,7),(7,2,3,6),(6,3,4,5)]:
        quad(a,b,c,d)
        quad(d+128,c+128,b+128,a+128)
    m = trimesh.Trimesh(vertices,faces,process=False)
    m.fix_normals()
    return m


def shutter(angle):
    if not 0<=angle<=pi/2:
        raise ValueError('stop')
    rot = trimesh.transformations.rotation_matrix(-angle,[0,1,0])
    for h in (1,7):
        for s in (-1,1):
            yield 'socket',socket().apply_scale([1,1,s]).apply_translation([0,h,0])
    # One turned spindle with integral collars inside the split stocks.
    profile = [(0,.5),(.19,.5)]
    for h in (1,7):
        profile.extend([(.19,h-.17),(.32,h-.17),(.32,h+.15),(.19,h+.15)])
    profile.extend([(.19,7.5),(0,7.5)])
    spindle = trimesh.creation.revolve(profile,sections=32)
    spindle.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    yield 'pintle',spindle.apply_transform(rot)
    for j in range(16):
        x = .18+j*.25
        yield 'copper',block(x,x+.25,1.6,6.4,-.06,.06).apply_transform(rot)
    for h in (2,4,6):
        yield 'strap',block(.12,4.18,h-.1,h+.1,.06,.19).apply_transform(rot)


def workshop(height,angle):
    for role,m in shutter(angle):
        yield role,m.apply_translation([-2.2,0,2])
    yield 'foot',block(-2.85,-1.55,0,.5,1.35,2.65)
    yield 'fire',block(-2,2,1.6,6.4,-.5,1)
    for s in (-1,1):
        yield 'clay',block(3*s-1,3*s+1,0,8,-4,1.35)
    for h in (0,6.4):
        yield 'clay',block(-2,2,h,h+1.6,-4,1.35)
    yield 'back',block(-2,2,1.6,6.4,-4,-.5)
    for i in range(96):
        yield 'board',block(-12,12,-.28,0,-12+i*.25,-11.75+i*.25)
    for z in range(-8,9,4):
        yield from wedged_bent(8,z,0,height)
        for s in (-1,1):
            x = s*8
            yield 'ishi',block(x-.6,x+.6,-1,0,z-.6,z+.6)
            yield from tokyo(x,height,z,s)
            yield 'brace',rod((x,height-4,z),(4*s,height-.55,z),.19)
    for q in range(4):
        rot = trimesh.transformations.rotation_matrix(q*pi/2,[0,1,0])
        def beam(role,*dims):
            return role,block(*dims).apply_transform(rot)
        yield beam('red',-8.3,8.3,height+.64,height+1.18,7.7,8.3)
        yield beam("plate",-8,8,height+1.18,height+2.05,7.86,8.14)
        yield beam('red',-3.3,3.3,height+5.2,height+5.8,2.7,3.3)
        yield 'hip',rod((8,height+1,8),(3,height+5.3,3),.28).apply_transform(rot)
        yield beam('mast',2.78,3.22,height+5.8,height+11.1,2.78,3.22)
        for j in range(9):
            h = height+6+j*.53
            louver = block(-2.78,2.78,h,h+.11,2.75,3.35)
            louver.vertices[:,1] -= (louver.vertices[:,2]-3)*.5
            yield 'gold',louver.apply_transform(rot)
        yield beam('red',-3.3,3.3,height+11.1,height+11.5,2.7,3.3)
        for j in range(64):
            x = -8+j*.25
            yield beam(('jade','ice','sea')[(j//4+q)%3],x,x+.24,height-4,height-.8,7.75,7.8)
            yield beam('renji',x,x+.045,height-4,height-.8,7.8,7.92)
        for h in (height-4.25,height-.8):
            yield beam('red',-8,8,h,h+.25,7.7,8.1)
    yield from sori(11,11,8,5,height+.98,12)
    yield from sori(4.5,4.5,4.44,3,height+11,8)
    yield 'gold',rod((0,height+14,0),(0,height+16,0),.22)


def members():
    for i in range(-1,2):
        for j in range(-1,2):
            for role,m in workshop(19-4*(abs(i)+abs(j)),(3+i+j)*pi/10):
                yield role,m.apply_translation([24*i,0,24*j])
