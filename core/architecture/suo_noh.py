"""Suo Sound festival shrine. Imagined Noh court with tide-following cloisters, Y up."""
from math import cos, sin, pi
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from . import akinoh
from .garan import gallery, place
from .itsukushima import platform
from .miyajima import tower, retainer
from .kigumi import block


def cradle(depth=1.2):
    """Split hinoki throat around a suspended pot; drop two double flares from above."""
    def plank(points):
        return extrude_profile(points,.24).apply_transform(
            rotation_matrix(pi/2,[1,0,0])).apply_translation([0,-1.52,0])
    rim = [(.415*cos(i*pi/20),.415*sin(i*pi/20)) for i in range(20,-1,-1)]
    half = [(-1,0),(-.69,0),(-.77,.32),(-.47,.32),(-.55,0),*rim,
            (.55,0),(.47,.32),(.77,.32),(.69,0),(1,0),(1,.55),(-1,.55)]
    for s in (-1,1):
        yield 'throat',plank([(x,s*z) for x,z in half])
        yield 'chigiri',plank([(s*.62+x,z) for x,z in
            [(-.15,-.32),(.15,-.32),(.07,0),(.15,.32),(-.15,.32),(-.07,0)]])
        yield 'foot',block(s*.84-.13,s*.84+.13,-5,-1.64,-.5,.5)
    yield next(pair for pair in akinoh.cradle(depth) if pair[0]=='jar')


def wing(lift):
    # Two continuous floats. Approach aprons slide on the fixed heads.
    for s in (-1,1):
        yield 'float',block(s*1.25-.65,s*1.25+.65,lift-3.96,lift-.3,8,24)
        for z in range(10,24,4):
            yield from place(retainer(lift),s*2.9,z,0 if s==1 else 2)
    for i in range(64):
        yield 'deck',block(-2,2,lift-.3,lift,8+i*.25,8.25+i*.25)
    for role,m in place(gallery(8,24),0,0,1):
        if role not in ('paving','plaster','sill'):
            yield role,m.apply_translation([0,lift,0])
    for end,d in ((8,-1),(24,1)):
        for j in range(16):
            x = -2+j*.25
            m = block(x,x+.25,-.12,0,*sorted((end,end+4*d)))
            m.vertices[:,1] += lift*(1-d*(m.vertices[:,2]-end)/4)
            yield 'apron',m


def members(lift=.4):
    yield 'sea',block(-55,55,lift-3.74,lift-3.7,-27,53)
    for i in range(-2,3):
        for j in range(-2,3):
            yield from place(cradle(1+.1*((i+j)%5)),2.4*i,2.4*j)
    for role,m in akinoh.stage():
        if role not in ('jar','stub','key','sill'):
            yield role,m
    for s in (-1,1):
        x = 32*s
        yield from place(wing(lift),x,0)
        for z in range(-14,4,4):
            yield from platform(x-10,x+10,z)
        yield from place(tower(),x,-6)
        for role,m in place(akinoh.bridge(),0,-2,0 if s<0 else 2):
            m.vertices[:,0] = s*(6.3+(abs(m.vertices[:,0])-6.3)*15.7/30)
            yield role,m
        for z in (30,34,38,42):
            yield from platform(-45,-25,z) if s<0 else platform(25,45,z)
        yield from place(akinoh.roof(6,6,7,20),36*s,36)
    yield from place(akinoh.hall(24,11),0,36)
