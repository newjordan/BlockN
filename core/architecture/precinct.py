"""A three-bent irimoya worship hall on the gate axis beside the tower."""
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .historic import hull
from .schema import BuildRequest
from .timberwright import through_bent
from . import torii


KINDS_GATE = torii.KINDS
KINDS = dict(hip='beam', plate='beam', veranda='column', eavesill='beam', pad='foundation', sleeper='beam', engawa='floor', hashira='column',
             nuki='beam', keta='beam', king='column', ridge='beam', common='beam',
             shoji='infill', kumiko='beam', pantile='roof', crest='roof', path='floor')


SCREEN_KINDS = dict(shikii='beam', kamoi='beam', guide='beam', stile='beam',
                    sash='beam', washi='infill', latticebar='beam')
KINDS.update(SCREEN_KINDS)


def screens(setting):
    """Front shoji cutting list. Separate planted beads form two sliding ways.

    Outer leaves stay against the jambs; inner leaves bypass them by 100 mm.
    A deep head groove allows lifting the sash clear of the shallow sill.
    """
    yield 'shikii', -2.88,2.88,.64,.66,-3.12,-2.88
    yield 'kamoi', -2.88,2.88,3.52,3.60,-3.12,-2.88
    for near,far in [(-3.12,-3.084),(-3.016,-2.984),(-2.916,-2.88)]:
        yield 'guide', -2.88,2.88,.66,.675,near,far
        yield 'guide', -2.88,2.88,3.46,3.52,near,far
    for side,name in [(-1,'left'),(1,'right')]:
        for inner,z in [(False,-3.05),(True,-2.95)]:
            start = 0 if inner and setting not in ('open',name) else 1.42
            a,b = sorted((side*start,side*(start+1.46)))
            for x in (a,b-.07):
                yield 'stile', x,x+.07,.66,3.49,z-.03,z+.03
            l,r = a+.07,b-.07
            for bottom,top in [(.66,.90),(3.39,3.49)]:
                yield 'sash', l,r,bottom,top,z-.03,z+.03
            yield 'washi', l,r,.90,3.39,z+.012,z+.024
            for i in range(1,6):
                x = l+i*(r-l)/6
                yield 'latticebar', x-.012,x+.012,.90,3.39,z-.008,z+.012
            for i in range(1,10):
                y = .90+i*.249
                yield 'latticebar', l,r,y-.012,y+.012,z-.028,z-.008


def attach(tower):
    setting = tower.request.parameters.get('screens','open')
    if setting not in ('left','right','open','closed'):
        raise ValueError('screens must be left, right, open or closed')
    hall = type(tower)(tower.request)
    axis = -min(tower.w, tower.d)/2 - 8
    gate = torii.build_document(BuildRequest(product=torii.PRODUCT, seed=tower.request.seed))
    for p in gate.placements:
        x, y, z = p.position
        tower.placements.append(replace(p, id='gate.'+p.id, position=(x+axis,y,z-12)))
    for i in range(12):
        hall.member('path', -1,1,0,.045,-14.4+i*.7,-13.7+i*.7)
    for i in range(3):
        hall.member('step', -1.4,1.4,0,.16*(i+1),-6+i*.4,-5.6+i*.4)
    # Nine transverse bearers, including one directly below each bent.
    for z in (-4.6,-3,-2,-1,0,1,2,3,4.6):
        for x in (-4.5,-3,0,3,4.5):
            hall.member('pad', x-.2,x+.2,0,.3,z-.2,z+.2)
        hall.member('sleeper', -4.8,4.8,.3,.52,z-.14,z+.14)
    for i in range(32):
        hall.member('engawa', -4.8+i*.3,-4.5+i*.3,.52,.64,-4.8,4.8)
    for z in (-3,0,3):
        left, right, tie = through_bent(3.12,z,.64,4.76,3.6,post_width=.24,depth=.24,rise=.3)
        hall.mesh('hashira', left)
        hall.mesh('hashira', right)
        hall.mesh('nuki', tie)
        hall.member('king', -.09,.09,3.9,6.88,z-.09,z+.09)
    hall.mesh('ridge', hull([(x,y,z) for z in (-3.12,3.12) for x,y in
                                ((-.12,6.88),(.12,6.88),(.12,7.056),(0,7.14),(-.12,7.056))]))
    for s in (-1,1):
        # Reserve the front bent for sliding leaves; lattice stands proud of infill.
        for side in (False, True):
            def panel(role, a,b,y,h,d,t):
                cross = (s*d-t/2,s*d+t/2)
                if side:
                    hall.member(role,*cross,y,y+h,a,b)
                else:
                    hall.member(role,a,b,y,y+h,*cross)
            for i in range(6):
                if not side and s < 0:
                    continue
                a = -3+i+(.12 if i == 0 or (side and i == 3) else 0)
                b = -2+i-(.12 if i == 5 or (side and i == 2) else 0)
                panel('shoji',a,b,.64,2.96,3,.04)
                for j in range(5):
                    u = a+(j+.5)*(b-a)/5
                    panel('kumiko',u-.018,u+.018,.64,2.96,3.045,.05)
                for j in range(7):
                    panel('kumiko',a,b,.76+j*.45,.04,3.09,.04)
    for piece in screens(setting):
        hall.member(*piece)
    roof(hall)
    outer = type(tower)(tower.request)
    for role, mesh in gate_frame():
        outer.mesh(role, mesh)
    for p in outer.placements:
        x,y,z = p.position
        tower.placements.append(replace(p, id='mon.'+p.id, position=(x+axis,y,z-17)))
    bell = type(tower)(tower.request)
    belfry(bell)
    for p in bell.placements:
        x,y,z = p.position
        tower.placements.append(replace(p, id="bell."+p.id, position=(x+axis-8,y,z-9)))
    for p in hall.placements:
        x,y,z = p.position
        tower.placements.append(replace(p, id='hall.'+p.id, position=(x+axis,y,z)))


def skirt_frame():
    """Two mitred rings with bevelled seats, and paired hip leaves.

    Work on one roof face at a time. The common and hip soffits share
    y = 6.54 - r/2; the inner ring stays level inside the pitch break.
    """
    for s in (-1, 1):
        for swap in (False, True):
            def point(r, u, y):
                return (u, y, s*r) if swap else (s*r, y, u)

            for role, radii, base in [('plate', (2.88, 3, 3.12), 4.76),
                                      ('eavesill', (4.38, 4.62), 4)]:
                yield role, [point(r, u, y) for r in radii for u in (-r, r)
                             for y in (base, min(5.04, 6.54-r/2)) if r != 3 or y != base]
            for end in (-1, 1):
                yield 'hip', [point(r, end*(r-offset), 6.54-r/2+h)
                              for r in (3, 5.4) for offset in (0, .2) for h in (0, .16)]


def roof(hall):
    for role, points in skirt_frame():
        hall.mesh(role, hull(points))
    for s in (-1, 1):
        for z in (-4.5, 0, 4.5):
            hall.member('veranda', s*4.5-.1,s*4.5+.1,.64,4,z-.1,z+.1)
        for x in (-3, 3):
            hall.member('veranda', x-.1,x+.1,.64,4,s*4.5-.1,s*4.5+.1)
    # Split the skirt along the four true hip lines. Each tile course
    # has parallel upper and lower faces; the gable rises inside that ring.
    def prism(role, outline, low, high):
        hall.mesh(role, hull([(x,y+dy,z) for x,y,z in outline for dy in (low,high)]))

    for s in (-1,1):
        for swap in (False, True):
            def edge(r,u):
                x,z = s*r,u*r
                return (z,6.7-.5*r,x) if swap else (x,6.7-.5*r,z)
            for j in range(8):
                r = 3+j*.3
                for k in range(-6,6):
                    prism('pantile',[edge(d,u) for d in (r,r+.3) for u in (k/6,(k+1)/6)],0,.13)
            for j in range(-9,10):
                prism('common',[edge(d,(j+t)/10) for d in (3,5.4) for t in (-.15,.15)],-.16,0)
        def slope(x,z):
            return s*x,7.3-.7*x,z
        for j in range(10):
            for k in range(-3,3):
                prism('pantile',[slope(x,z) for x in (j*.3,j*.3+.3) for z in (k,k+1)],0,.13)
        for j in range(-9,10):
            prism('common',[slope(x,j*.32+t) for x in (0,3) for t in (-.05,.05)],-.16,0)
        hall.member('keta',-2.88,2.88,5.04,5.2,s*2.76-.08,s*2.76+.08)
        for j in range(-8,9):
            x = j*.32
            hall.member('kumiko',x-.04,x+.04,5.2,7.14-.7*(abs(x)+.04),s*2.75-.04,s*2.75+.04)
    for i in range(12):
        hall.member('crest',-.16,.16,7.43,7.69,-3.24+i*.54,-2.7+i*.54)


def defects(parts, axis, tol=1e-5, *, setting="open"):
    """Check world envelopes; also usable on flattened GLB nodes."""
    hall = [p for p in parts if p.id.startswith('hall.')]
    def group(role):
        return [p for p in hall if p.role == role]

    def edge(p, i, sign):
        return p.position[i]+sign*p.dimensions[i]/2

    def rests(p, q):
        return abs(edge(p,1,-1)-edge(q,1,1)) < tol and all(
            min(edge(p,i,1),edge(q,i,1))-max(edge(p,i,-1),edge(q,i,-1)) > .01 for i in (0,2))

    for role,count,base,n in [('king',3,'nuki',1),('ridge',1,'king',3),
                              ('hashira',6,'engawa',2),('sleeper',9,'pad',5),
                              ('engawa',32,'sleeper',9)]:
        if len(group(role)) != count or any(sum(rests(p,q) for q in group(base)) != n
                                            for p in group(role)):
            yield role+' bearing'
    # Match actual vertices, not just envelopes: reflected hip leaves
    # can have the right extents but miss both bevels.
    remaining = [p for p in hall if p.role in ('plate','hip','eavesill')]
    for role, points in skirt_frame():
        target = np.asarray(points) + (axis,0,0)
        for i,p in enumerate(remaining):
            if p.role != role:
                continue
            if hasattr(p, 'vertices'):
                vertices = p.vertices
            else:
                vertices = np.asarray(p.parameters.get('vertices', []))
                if not vertices.size:
                    continue
                vertices = vertices*p.dimensions + p.position
            distances = np.max(abs(vertices[:,None,:]-target), axis=2)
            if distances.min(0).max() < tol and distances.min(1).max() < tol:
                remaining.pop(i)
                break
        else:
            yield role+' seat'
    if remaining:
        yield 'extra skirt timber'
    posts = group('veranda')
    if len(posts) != 10 or any(not any(rests(p,q) for q in group('engawa')) for p in posts):
        yield 'veranda foot'
    for s in (-1, 1):
        seats = [(s*4.5,z) for z in (-4.5,0,4.5)] + [(x,s*4.5) for x in (-3,3)]
        for x,z in seats:
            if not any(abs(p.position[0]-axis-x)<tol and abs(p.position[2]-z)<tol for p in posts):
                yield 'veranda alignment'
    for sill in group('eavesill'):
        if sum(rests(sill,p) for p in posts) != (3 if sill.dimensions[0]<1 else 4):
            yield 'eavesill bearing'
    for tie in group('nuki'):
        seats = [p for p in group('hashira') if abs(p.position[2]-tie.position[2]) < tol
                 and abs(abs(p.position[0]-tie.position[0])-3) < tol]
        if len(seats) != 2 or abs(tie.position[1]-3.75) > tol:
            yield 'nuki alignment'
    if len(group('nuki')) != 3 or len(group('common')) != 114 or len(group('pantile')) != 504:
        yield 'incomplete frame'
    if len([p for p in parts if p.id.startswith('gate.') and p.role == 'post']) != 2:
        yield 'gate'
    # Check the complete cutting list in world coordinates, including each bead.
    actual = [p for p in hall if p.role in SCREEN_KINDS]
    for role,x,X,y,Y,z,Z in screens(setting):
        target = (axis+x,axis+X,y,Y,z,Z)
        for i,p in enumerate(actual):
            if p.role == role and all(abs(edge(p,j//2,2*(j%2)-1)-v)<tol
                                      for j,v in enumerate(target)):
                actual.pop(i)
                break
        else:
            yield role+' screen fit'
    if actual:
        yield 'extra screen member'
    # Continuous route from the gate; test the selected half at the threshold.
    z = -14.4
    for role,count in [('path',12),('step',3)]:
        pieces = sorted(group(role), key=lambda p:p.position[2])
        if len(pieces) != count:
            yield role+' gap'
        for i,p in enumerate(pieces):
            height = .045 if role == 'path' else .16*(i+1)
            if abs(edge(p,1,1)-height)>tol or abs(edge(p,1,-1))>tol:
                yield role+' level'
            if abs(edge(p,2,-1)-z)>tol or abs(p.position[0]-axis)+.75 > p.dimensions[0]/2:
                yield role+' gap'
            z = edge(p,2,1)
    if abs(z+4.8)>tol:
        yield 'threshold gap'
    for p in parts:
        if p.role in ('shikii','guide') and p.id.startswith('hall.'):
            continue
        lo,hi = -.75,.75
        if edge(p,2,1)>-3.2 and edge(p,2,-1)<-2.8:
            if setting == 'closed' and p.role in SCREEN_KINDS:
                continue
            if setting in ('left','right'):
                lo,hi = (-1.35,-.05) if setting == 'left' else (.05,1.35)
        if (edge(p,0,-1)<axis+hi and edge(p,0,1)>axis+lo and edge(p,2,-1)<2.8
                and edge(p,2,1)>-14.4 and edge(p,1,1)>.64+tol and edge(p,1,-1)<2.74):
            yield 'blocked by '+p.id


KINDS.update(bellpost='column', transom='beam', yoke='beam', sling='ornament',
             bonsho='ornament', barge='beam', bellroof='roof')


def belfry(frame):
    """Open shōrō. The iron saddle wraps the yoke without cutting it."""
    import trimesh

    for z in (-1.5, 1.5):
        for x in (-1.65, 1.65):
            frame.member('pad', x-.32,x+.32,0,.32,z-.32,z+.32)
        left,right,tie = through_bent(1.8,z,.32,3.8,2.96,post_width=.3,
                                      depth=.3,rise=.38,tongue=.14)
        frame.mesh('bellpost',left)
        frame.mesh('bellpost',right)
        frame.mesh('transom',tie)
    frame.member('yoke',-.16,.16,3.34,3.72,-1.86,1.86)
    # Closed stirrup: top cap, cheek straps and a shoe under the beam.
    frame.member('sling',-.24,.24,3.72,3.8,-.1,.1)
    for s in (-1,1):
        frame.member('sling',s*.2-.04,s*.2+.04,3,3.72,-.1,.1)
    frame.member('sling',-.24,.24,2.9,3,-.1,.1)
    # Return up the inner wall to leave an open mouth and a solid crown.
    profile = [(0,2.9),(.28,2.9),(.56,2.76),(.64,2.5),(.68,1.55),
               (.76,1.47),(.76,1.37),(.61,1.37),(.56,2.48),(.48,2.68),(0,2.79)]
    bell = trimesh.creation.revolve(profile[::-1],sections=48)
    bell.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    frame.mesh('bonsho',bell)

    def beam(role, section, end):
        frame.mesh(role,hull([(x,y,z) for x,y in section for z in (-end,end)]))

    # Scribe both wall plates and ridge to the common soffit plane.
    for s in (-1,1):
        beam('barge',[(s*x,y) for x in (1.5,1.8) for y in (3.8,5.1-.6*x)],2.26)
        for i in range(11):
            z = (i-5)*.42
            frame.mesh('common',hull([(s*x,5.1-.6*x+h,z+d) for x in (0,2.54)
                                      for h in (0,.14) for d in (-.065,.065)]))
        for i in range(8):
            for j in range(12):
                frame.mesh("bellroof",hull([(s*x,5.24-.6*x+h,k*.41)
                         for x in (i*.32,(i+1)*.32) for h in (0,.12) for k in (j-6,j-5)]))
    for z in (-1.5,1.5):
        frame.member('king',-.13,.13,3.72,4.72,z-.13,z+.13)
    beam('ridge',[(-.16,4.72),(.16,4.72),(.16,5.004),(0,5.1),(-.16,5.004)],2.26)


def bell_supported(parts):
    """Count seats from the bell crown up to the saddle and down to granite."""
    groups = {}
    for p in parts:
        if p.id.startswith('bell.'):
            groups.setdefault(p.role, []).append(p)

    def seated(upper, lower):
        delta = np.asarray(upper.position)-lower.position
        span = (np.asarray(upper.dimensions)+lower.dimensions)/2
        return abs(delta[1]-span[1]) < .0001 and all(abs(delta[i]) < span[i]-.02 for i in (0,2))

    for role,n in [('bonsho',1),('sling',4),('yoke',1),('transom',2),('bellpost',4),
                   ('pad',4),('king',2),('ridge',1),('barge',2),('common',22),("bellroof",192)]:
        if len(groups.get(role,())) != n:
            return False
    shoe,a,b,cap = sorted(groups['sling'],key=lambda p:p.position[1])
    yoke, = groups['yoke']
    posts = groups['bellpost']
    return (seated(shoe,groups['bonsho'][0]) and seated(cap,yoke)
            and all(seated(cap,p) and seated(p,shoe) for p in (a,b))
            and all(seated(yoke,t) and sum(abs(p.position[2]-t.position[2]) < .001
                    and abs(abs(p.position[0]-t.position[0])-1.65) < .001
                    and abs(p.position[1]-2.06) < .001 for p in posts)==2 for t in groups['transom'])
            and all(any(seated(p,q) for q in groups['pad']) for p in posts)
            and all(seated(k,yoke) and seated(groups['ridge'][0],k) for k in groups['king'])
            and all(sum(seated(w,p) for p in posts)==2 for w in groups['barge']))


KINDS.update(monpost='column', capbeam='beam', munagi='beam', girt='beam')


def gate_frame():
    """Four-post outer mon. Two transverse bents carry the gable frames.

    Ridge and eave plates run across the approach. Their bevels share the
    same plane as the rafter soffits, falling 1:2 out to the drip edges.
    """
    def block(x0,x1,y0,y1,z0,z1):
        return hull([(x,y,z) for x in (x0,x1) for y in (y0,y1) for z in (z0,z1)])

    for i in range(8):
        yield 'path', block(-1,1,0,.045,2.6-(i+1)*.7,2.6-i*.7)
    for z in (-1.2,1.2):
        left,right,tie = through_bent(1.96,z,.25,3.4,2.78,post_width=.32,
                                      depth=.32,rise=.32,tongue=.16)
        yield 'monpost', left
        yield 'monpost', right
        yield 'girt', tie
        for x in (-1.8,1.8):
            yield 'pad', block(x-.32,x+.32,0,.25,z-.32,z+.32)
    for x in (-1.8,1.8):
        yield 'capbeam', block(x-.16,x+.16,3.4,3.68,-1.65,1.65)
        yield 'king', block(x-.13,x+.13,3.68,4.2,-.13,.13)
    yield 'munagi', hull([(x,y,z) for x in (-2.64,2.64)
                          for z,y in [(-.16,4.2),(.16,4.2),(.16,4.52),(0,4.6),(-.16,4.52)]])
    for side in (-1,1):
        yield 'keta', hull([(x,y,side*z) for z in (1.08,1.32)
                            for y in (3.68,4.6-.5*z) for x in (-2.64,2.64)])
        for i in range(-7,8):
            yield 'common', hull([(.36*i+d,4.6-.5*z+h,side*z) for d in (-.06,.06)
                                  for z in (0,2.16) for h in (0,.14)])
        for i in range(-8,8):
            for j in range(6):
                yield 'pantile', hull([(.36*k,4.74-.5*z+h,side*z) for k in (i,i+1)
                                       for z in (.36*j,.36*(j+1)) for h in (0,.1)])


def _stock_key(role, vertices):
    return role, tuple(sorted(set(map(tuple,np.round(vertices,4)))))


@lru_cache(maxsize=1)
def _gate_stock():
    return tuple(_stock_key(role,m.vertices) for role,m in gate_frame())


def gate_defects(parts, axis):
    """Check fitted stock including mortise cheeks, bevels and paving."""
    from collections import Counter

    stock = Counter(_gate_stock())
    for p in parts:
        pos = np.asarray(p.position)-(axis,0,-17)
        if p.id.startswith('mon.'):
            v = np.asarray(p.parameters.get('vertices', []))
            if v.size:
                stock[_stock_key(p.role, v*p.dimensions+pos)] -= 1
            else:
                yield 'missing gate mesh'
        low,high = pos-np.asarray(p.dimensions)/2,pos+np.asarray(p.dimensions)/2
        if (low[0]<.75 and high[0]>-.75 and low[2]<2.6 and high[2]>-3
                and low[1]<2.445 and high[1]>.04501):
            yield 'outer gate blocked by '+p.id
    for (role,_),count in stock.items():
        if count:
            yield 'outer gate '+role
