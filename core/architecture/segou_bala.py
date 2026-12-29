"""Ségou Bala — imagined Malian riverside balafon amphitheatre, metres Y up."""
from math import pi, tan
import trimesh
from .woolhall import block, brace, cut_stock


def rack(t=.14):
    """Two forked uprights and one transverse rail. Raking pins oppose in each fork."""
    xs = [-5.6]
    for x in (-4.6,4.6):
        xs.extend([x-.48,x-.22-t/2,x-.22+t/2,x+.22-t/2,x+.22+t/2,x+.48])
    xs.append(5.6)
    ys = [3.2,3.6-t/2,3.6+t/2,4]
    zs = [-.5,-.24,.24,.5]

    def rake(m):
        for v in m.vertices:
            x,y,z = v
            if abs(y-3.6)<.2:
                v[1] += z*(.24 if abs(x)>4.6 else -.24)
        return m

    yield 'rail',rake(cut_stock(xs,ys,zs[1:3],lambda i,j,k: j!=1 or i not in (2,4,8,10)))
    for start in (1,7):
        yield 'fork',rake(cut_stock(xs[start:start+6],[0,*ys],zs,
                                  lambda i,j,k: j==0 or k!=1 and not (j==2 and i in (1,3))))
        for i in (start+1,start+3):
            yield 'drift',rake(block(xs[i],xs[i+1],*ys[1:3],-.72,.72))


def gourd():
    # Return along the inner wall to leave an open sound hole at the neck.
    profile = [(0,0),(.39,.09),(.55,.35),(.56,.62),(.25,1.04),(.19,1.31),
               (.13,1.31),(.19,1.02),(.5,.6),(.49,.37),(.35,.15),(0,.07)]
    return trimesh.creation.revolve(profile,sections=12).apply_transform(
        trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))


def tower(n):
    frame = list(rack())
    shell = gourd()
    for j in range(n):
        h = j*4
        for z in (35,41):
            for role,m in frame:
                yield role,m.copy().apply_translation([0,h,z])
        for s in (-1,1):
            x = s*4.6
            yield 'tie',block(x-.31,x+.31,h+2.7,h+3.2,35.5,40.5)
            for d in (-1,1):
                m = brace(0,0,0,-d*2.5,2.5).apply_transform(
                    trimesh.transformations.rotation_matrix(-pi/2,[0,1,0]))
                yield 'web',m.apply_translation([x,h+.2,38+d*2.5])
                yield 'knee',brace(x,h+1.2,38+d*3,-s*2,2)
        for i in range(-3,4):
            x = i*1.15
            scale = 1.65-.17*(i+3)
            y = h+3.12-scale*1.31
            yield 'ochre' if (i+j)%2 else 'gourd',shell.copy().apply_scale([.92,scale,.92]).apply_translation([x,y,35.87])
            for d in (-1,1):
                yield 'cord',block(x+d*.16-.034,x+d*.16+.034,h+2.94,h+3.39,35.83,35.91)
            yield 'key',block(x-.4,x+.4,h+3.26,h+3.45,35.24,36.6+.46*scale)
        for i in range(29):
            x = (i-14)*.28
            yield 'reed',block(x-.061,x+.061,h,h+3.2,40.91,41.09)
            for k in range(10):
                y = h+.32*k
                stripe = (abs(i)+min(k,10-k))%7
                yield ('chalk' if stripe==0 else 'rust' if stripe<4 else 'ink'),block(x-.138,x+.138,y,y+.235,40.82,40.91)
    h = n*4
    for s in (-1,1):
        yield 'tie',block(s*4.6-.45,s*4.6+.45,h-.55,h,35.5,40.5)
        yield "eave",block(*sorted((s*4.3,s*5.62)),h,h+.31,32.85,43.15)
        for i in range(21):
            z = 33+i*.5
            yield 'rib',brace(s*5.5,h,z,-s*5.5,7)
        for i in range(24):
            for k in range(20):
                m = block(*sorted((s*i*.25,s*(i+1)*.25)),h+7.2,h+7.44,33+k*.5,33.498+k*.5)
                m.vertices[:,1] -= s*7/5.5*m.vertices[:,0]
                yield ('ink' if i%8==7 else 'rust' if i%8==6 else 'straw'),m
    yield 'ridge',block(-.18,.18,h+6.93,h+7.6,32.6,43.4)
    for z in (35,41):
        yield 'king',block(-.21,.21,h,h+9, z-.21,z+.21)
        yield 'gold',trimesh.creation.icosphere(subdivisions=1,radius=.52).apply_translation([0,h+9,z])


def sweep(i):
    return trimesh.transformations.rotation_matrix(i*pi/36,[0,1,0])


def members():
    yield 'bank',block(-48,48,-1,0,-10,48)
    yield 'river',block(-48,48,-1,-.45,-29,-10)
    for i in range(-4,5):
        mat = sweep(i*4)
        for role,m in tower(8-abs(i)):
            yield role,m.apply_transform(mat)
    # Four stepped aisles split the splayed benches. Radial joists meet each riser.
    for i in range(-19,20):
        mat = sweep(i)
        for j in range(16):
            r,h = 12+j*1.25,j*.44
            for d in (-1,1):
                x = d*r*.031
                yield 'leg',block(x-.09,x+.09,0,h+.24,r,r+.22).apply_transform(mat)
                yield 'joist',block(x-.09,x+.09,h+.24,h+.44,r,r+1.25).apply_transform(mat)
            aisle = abs(i) in (5,15)
            for k in range(4):
                z = r+k*.3125
                y = h+.44+(.22 if aisle and k>=2 else 0)
                m = block(-1,1,h+.44,y+.12,z,z+.31)
                m.vertices[:,0] *= m.vertices[:,2]*tan(pi/72)*.995
                yield ('tread' if aisle else 'board'),m.apply_transform(mat)
            if not aisle:
                w = r*.041
                for x in (-w*.72,w*.72):
                    yield 'foot',block(x-.08,x+.08,h+.56,h+.91,r+.69,r+.94).apply_transform(mat)
                yield 'seat',block(-w,w,h+.91,h+1.01,r+.56,r+1.05).apply_transform(mat)
    for i in range(72):
        for k in range(10):
            m = block(-1,1,0,.56,.25+k,1.245+k)
            m.vertices[:,0] *= m.vertices[:,2]*tan(pi/72)
            yield ('chalk' if (i+k)%6==0 else 'rust' if (i-k)%6 else 'ink'),m.apply_transform(sweep(i))
