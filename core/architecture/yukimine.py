"""Yukimine: paired snow-country prayer halls and a downhill shedding gallery."""
import trimesh
from core.architectural_geometry import extrude_profile
from .gokayama import BENTS, SIDES, rake, turns
from .kigumi import block, wedged_bent


def bored(a,b,h,z):
    """Stock running across X with a square through bore on the X axis."""
    v,f = [],[]
    for x in (a,b):
        for dy,dz in ((.35,h),(.075,.075)):
            v.extend((x,24.35+s*dy,z+t*dz) for s,t in ((-1,-1),(1,-1),(1,1),(-1,1)))
    for i in range(4):
        j = (i+1)%4
        for p,q,r,s in ((i,j,j+8,i+8),(i+4,i+12,j+12,j+4),
                        (i,i+4,j+4,j),(i+8,j+8,j+12,i+12)):
            f.extend(((p,q,r),(p,r,s)))
    return trimesh.Trimesh(v,f,process=False)


def saddle(z):
    yield 'munagi',bored(-.32,.32,1.5,z)
    yield 'west',bored(-.65,-.32,.24,z)
    yield 'east',bored(.32,.65,.24,z)
    yield 'peg',block(-.84,.84,24.275,24.425,z-.075,z+.075)
    yield 'bed',block(-.72,.72,23.55,24,z-.24,z+.24)


def bent(z):
    yield from wedged_bent(10,z,.45,3.55)
    yield 'summer',block(-10.4,10.4,3.55,4,z-.26,z+.26)
    yield from saddle(z)
    for s in SIDES:
        x = 10*s
        yield 'ishi',block(x-.55,x+.55,0,.45,z-.55,z+.55)
        # Plumb heel and flattened crown under the common bed.
        m = rake(s,0,10,0,.9,z-.24,z+.24)
        inner = abs(m.vertices[:,0])<.1
        m.vertices[inner,0] = s*(m.vertices[inner,1]-23.55)/2
        m.vertices[inner,1] = 23.55
        yield 'blade',m
        shoe = extrude_profile([(x,4),(s*9.6,4),(s*9.6,4.8)],.48)
        yield 'shoe',shoe.apply_translation([0,0,z])
    for r in (8,5,2):
        y = 24.45-2*r
        yield 'collar',block(-r-.4,r+.4,y-.2,y+.2,z+.24,z+.4)
        for s in SIDES:
            for n,m in turns(s*r,y,z):
                v = m.vertices
                v[:,2] -= .06*(v[:,2]<z)
                v[:,1] += .05*(2*((v[:,1]+2*abs(v[:,0]))>24.45)-1)
                yield n,m
    yield 'chain',block(-.035,.035,5.8,8.25,z+.27,z+.37)
    yield 'lamp',block(-.4,.4,4.6,5.8,z-.08,z+.72)
    for y in (4.52,5.8):
        yield 'gilt',block(-.5,.5,y,y+.08,z-.18,z+.82)


def hall():
    for z in BENTS:
        yield from bent(z)
    for i in range(-49,49):
        yield 'board',block(.2*i,.2*(i+1),0,.15,-21.5,21.5)
    for s in SIDES:
        for i in range(14):
            for j in range(13):
                z = -20.8+3*i+.2*j
                yield 'panel',block(10*s-.08,10*s+.08,.45,3.55,z,z+.2)
        for j in range(20):
            yield 'batten',rake(s,.9+j*.48,1.04+j*.48,.9,.25,-22.5,22.5)
        for j in range(51):
            for i in range(90):
                z = -22.5+i*.5
                a = .8+j*.2
                yield ('reed','rush')[(i+j)%2],rake(s,a,a+.2,1.15,1.25,z,z+.5)
                if (i*17+j*11)%31>j//3:
                    yield 'snow',rake(s,a,a+.2,2.4,.16+.04*(i%4),z,z+.5)
        cap = rake(s,0,.8,0,.5,-22.5,22.5)
        top = cap.vertices[:,1]+2*abs(cap.vertices[:,0])>24.2
        cap.vertices[~top,1] = 24.7
        cap.vertices[top,1] += 2.0
        yield 'crest',cap
        z = s*21.65
        for j in range(-50,50):
            x = j*.2
            top = min(24,24.9-2*max(abs(x),abs(x+.2)))
            for y in range(0,24,4):
                if y>=top or (not y and -10<=j<10):
                    continue
                b = min(y+4,top)
                if b-y>3 and j%15<11:
                    yield 'panel',block(x,x+.2,y,y+.8,z-.1,z+.1)
                    yield 'renji',block(x,x+.06,y+.8,y+2.9,z-.08,z+.08)
                    yield 'paper',block(x,x+.2,y+.8,y+2.9,z+.08,z+.1)
                    y += 2.9
                yield 'panel',block(x,x+.2,y,b,z-.1,z+.1)
    for s in SIDES:
        for i in range(14):
            z = -20+3*i
            for j in range(8):
                x = s*(2+j*.9)
                yield 'tatami',block(x-.44,x+.44,.15,.24,z,z+1.8)


def gallery():
    def slope(a,b,y,h,c,d):
        m = block(a,b,y,y+h,c,d)
        m.vertices[:,1] += 6-.5*m.vertices[:,0]
        return m
    for z in range(-12,13,2):
        for s in SIDES:
            x = s*3
            yield 'ishi',block(x-.5,x+.5,0,.4,z-.5,z+.5)
            post = block(x-.22,x+.22,.4,6,z-.22,z+.22)
            mask = post.vertices[:,1]>1
            post.vertices[mask,1] -= .5*post.vertices[mask,0]
            yield 'pier',post
        yield 'shed',slope(-4,4,0,.45,z-.22,z+.22)
    for i in range(40):
        x = -4+i*.2
        yield 'shield',slope(x,x+.2,.45,.25,-13.25,13.25)
        for j in range(26):
            yield 'snow',slope(x,x+.2,.7,.15+.01*i,j-13,j-12)
    for i in range(135):
        yield 'board',block(-2.75,2.75,0,.15,-13.5+i*.2,-13.3+i*.2)


def members():
    yield 'earth',block(-13,13,-.7,0,-59,59)
    for s in SIDES:
        for n,m in hall():
            yield n,m.apply_translation([0,0,s*35])
    yield from gallery()
