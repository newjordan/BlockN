"""Twin precipice monastery: opposite galleries counterbalance through a rock fin."""
import numpy as np
import trimesh
from .kigumi import block, _W
from .uto import bored
from .xuankong import gallery


def needle():
    """One continuous 32 m timber with two drawbores, both serviceable outside."""
    halves = []
    for s in (-1, 1):
        m = bored(-.1,.1,*sorted((-s*.54,s*3.46)),-.32,.32,0)
        m.vertices[:] = m.vertices[:,[2,0,1]]*[1,4,4]+[0,0,s*2.16]
        # Strip the temporary end caps before welding the common section.
        m.update_faces(~np.isclose(m.triangles[:,:,2],0).all(axis=1))
        halves.append(m)
    timber = trimesh.util.concatenate(halves)
    timber.merge_vertices()
    yield 'needle', timber
    for s in (-1,1):
        yield 'dog', block(-.84,.84,-.16,.16,s*2.16-.16,s*2.16+.16)
    for a,b in [(-1,-.32),(.32,1)]:
        yield 'jaw', block(a,b,-.4,.4,-2,2)


def ridge():
    for x in range(-11,12,2):
        bottom = 0
        for h in (10,22,34):
            yield 'ishi', block(x-1,x+1,bottom,h-1.2,-2,2)
            for role,m in needle():
                yield role,m.apply_translation([x,h-.8,0])
            bottom = h-.4
            # Only the lowest pair needs long props; keep upper roofs clear.
            if h != 10:
                continue
            for s in (-1,1):
                yield 'foot', block(x-.5,x+.5,h-8,h-7,s*2.5-.5,s*2.5+.5)
                prop = block(x-.2,x+.2,h-7,h-1.2,s*2.5-.35,s*2.5+.35)
                prop.vertices[:,2] += s*10*(prop.vertices[:,1]-h+7)/5.8
                yield 'raker',prop
        yield 'ishi',block(x-1,x+1,bottom,45+(x*7)%6,-2,2)


def ascent():
    """Two reversing flights around the narrow end; treads on sawtooth stringers."""
    for s,h in [(-1,10),(1,22),(-1,34)]:
        for x in (13.2,15.6):
            yield 'landingpost',block(x-.2,x+.2,0 if h<34 else 10,h-.4,s*14.5-.2,s*14.5+.2)
        yield 'landing',block(12,16,h-.4,h,s*14.5-1.5,s*14.5+1.5)
        if h==34:
            break
        for i in range(60):
            z = s*(13-(i+.5)*26/60)
            y = h+.2*i
            yield 'tread',block(13,15.8,y,y+.2,z-13/60,z+13/60)
            for x in (13.2,15.6):
                shoe = block(x-.13,x+.13,y-.6,y,z-13/60,z+13/60)
                low = shoe.vertices[:,1]<y
                shoe.vertices[low,1] += .2*(_W[low] if s<0 else 1-_W[low])
                yield 'shoe',shoe
                pin = block(x-.05,x+.05,y+.2,y+1.2,z-.05,z+.05)
                top = pin.vertices[:,1]>y+1
                pin.vertices[top,1] -= s*(pin.vertices[top,2]-z)*12/26
                yield 'baluster',pin
        for x in (13.2,15.6):
            for role,a,b in [('stringer',-.96,-.6),('rail',1.1,1.23)]:
                m = block(x-.13,x+.13,h+a,h+b,-13,13)
                m.vertices[:,1] += 12*(_W if s<0 else 1-_W)
                yield role,m
            for end in (-1,1):
                y = h if end==s else h+12
                yield 'corbel',block(x-.15,x+.15,y-.96,y-.4,end*13.65-.65,end*13.65+.65)


def members():
    yield from ridge()
    yield from ascent()
    for h in (10,22,34):
        for s in (-1,1):
            for role,m in gallery():
                m.vertices[:] = m.vertices*[s,1,s]+[0,h,-2*s]
                yield role,m
