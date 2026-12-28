"""Tanzan-inspired thirteen-eave memorial tower. One chamber, twelve blind stages."""
from math import pi
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .gojunoto import front, sorin
from .kigumi import block, solid, sori, wedged_bent, _U, _V, _W
from .yumedono import drum


CORNERS = (-1.6, 1.6)


def crown(span, y):
    """Four continuous cantilevers. A two-depth shoulder indexes each crossing."""
    for c in CORNERS:
        top = [(-span,.6)]
        for x in CORNERS:
            top.extend([(x-.3,.6),(x-.3,.22),(x,.22),(x,.38),(x+.3,.38),(x+.3,.6)])
        beam = extrude_profile([(-span,0),(span,0),(span,.6),*reversed(top)],.6)
        yield 'lower', beam.apply_translation([0,y,c])
        # Across the grain the step is constant for the full width of each notch.
        bottom = [(-span,0)]
        for z in CORNERS:
            bottom.extend([(z-.3,0),(z-.3,.22),(z+.3,.22),(z+.3,0)])
        # Form the complementary step with two parallel leaves of the upper beam.
        for i in range(2):
            edge = [(s,.38 if i and h else h) for s,h in bottom]
            leaf = extrude_profile([*edge,(span,0),(span,.6),(-span,.6)],.3)
            leaf.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[0,1,0]))
            yield 'highleaf' if i else 'lowleaf', leaf.apply_translation([c-.15+.3*i,y,0])


def face(r, y):
    # Diagonal mitres close the four-sided eave plate.
    d = r+.26-.52*_W
    yield 'keta', solid(np.column_stack(((2*_U-1)*d,y-.5+.32*_V,-d)))
    for x in np.linspace(-r+.42,r-.42,15):
        yield 'dentil', block(x-.09,x+.09,y-.47,y-.28,-r-.78,-r-.26)
    # Suspension wire, bronze bell and flat wind catcher at one hip.
    for role, radius, a, b in [('wire',.026,-.23,.24),('bell',.15,-.49,-.23),
                                ('lip',.19,-.55,-.49),('tongue',.028,-.72,-.55)]:
        yield role, drum(radius,y+a,y+b).apply_translation([r+.74,0,-r-.74])
    yield 'sail', block(r+.65,r+.83,y-1.04,y-.72,-r-.76,-r-.72)


def members():
    for j in range(5):
        a = 10-.52*j
        yield 'ishi', block(-a,a,.2*j,.2*(j+1),-a,a)
    for z in (-5,5):
        yield from wedged_bent(5,z,1,5)
    turns = [trimesh.transformations.rotation_matrix(j*pi/2,[0,1,0]) for j in range(4)]
    for turn in turns:
        for role,m in front(5,1):
            yield role,m.apply_transform(turn)
    yield 'shinbashira', block(-.53,.53,1,44,-.53,.53)
    foot = 1
    for i in range(13):
        y, r = 8.26+2.8*i, 6.8-.3*i
        for x in CORNERS:
            for z in CORNERS:
                yield 'shaft', block(x-.26,x+.26,foot,y-1.1,z-.26,z+.26)
        yield from crown(r+.28,y-1.1)
        foot = y-.5
        for turn in turns:
            for role,m in face(r,y):
                yield role,m.apply_transform(turn)
            if i<12:
                yield 'plaster', block(-1.34,1.34,foot,y+1.7,-1.72,-1.59).apply_transform(turn)
                for x in np.linspace(-1.22,1.22,13):
                    yield 'renji', block(x-.04,x+.04,foot,y+1.7,-1.81,-1.72).apply_transform(turn)
        opening = 2 if i<12 else .53
        yield from sori(r+1.3,r+1.3,r+1.3-opening,1.21 if i<12 else 2.14,y,12)
    yield from sorin()
