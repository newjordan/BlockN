"""python -m scripts.toyama_sori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyama_sori import members, PITCH, ANGLE
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = {}
    def stream():
        current = None
        for i,(r,m) in enumerate(members()):
            if r in ('rim','spoke'):
                groups.setdefault('wheel',[]).append(i)
            if r in ('line','sled'):
                current = r+('R' if m.centroid[0]>0 else 'L')
                groups[current] = []
            if current:
                groups[current].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Counterhaul'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        travel = 68*np.cos(t*np.pi/12+np.pi/3)-34
        zero = t*0
        q = [np.sin(ANGLE/2),0,0,np.cos(ANGLE/2)]
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(name,g) in enumerate(groups.items()):
            children = [ids[n] for n in g]
            moved.update(children)
            pivot = PITCH[:3]@[0,2,81,1]
            nodes.append(dict(children=children,translation=(-PITCH[:3,:3].T@pivot).tolist(),rotation=[-q[0],0,0,q[3]]))
            target = len(nodes)
            nodes.append(dict(name=name,children=[target-1]))
            roots.append(len(nodes))
            nodes.append(dict(children=[target],translation=pivot.tolist(),rotation=q))
            d = travel if name.endswith('R') else -travel
            if name=='wheel':
                kind = 'rotation'
                out = accessor(np.column_stack([zero,-np.sin(travel/8),zero,np.cos(travel/8)]),'VEC4')
            elif name.startswith('line'):
                kind = 'scale'
                out = accessor(np.column_stack([zero+1,zero+1,1-d/(42 if name=='lineR' else 110)]),'VEC3')
            else:
                kind = 'translation'
                out = accessor(np.column_stack([zero,zero,d]),'VEC3')
            anim['channels'].append(dict(sampler=i,target=dict(node=target,path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crag='566575',pier='a44b28',wind='b87a4a',brace='db9258',wedge='ffba22',capbeam='32797a',
                  skidrail='353952',log='d28a45',endgrain='ffde92',sled='cf3421',stake='aa240d',rim='efab23',
                  spoke='ad2920',line='ffdc68',wrap='ffdc68',gilt='f6ba39',lacquer='b22e19',deck='c1814b')
    path = OUT/'toyama_sori.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.95,.52,-1],[0,43,12],226,None),
             ('interior',[.48,.54,-1],[0,79,94],34,None),
             ('section',[0,.04,-1],[0,26,0],34,None),
             ('joinery',[.62,.78,-1],[.75,38,0],5.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<16)&(abs(z-94)<9)&(y>66)&(y<85)&~((z<93)&(y>77))
        if i==2:
            return (abs(z)<1.4)&(y>9)
        if i==3:
            keep = np.isin(r,['pier','wedge','capbeam'])&(abs(z)<1.2)&((abs(x-1)<.65)|(r=='capbeam'))&(y<40)
            tri[r=='capbeam',:,0] = np.clip(tri[r=='capbeam',:,0],-.1,2.25)
            tri[r=='capbeam'] -= [0,1.1,0]
            tri[r=='pier',:,1] = np.maximum(tri[r=='pier',:,1],36.35)
            tri[r=='pier'] += [-.75,.92,0]
            tri[r=='wedge'] += [-.75,.92,-1.6]
            return keep
        return np.ones(len(x),bool)
    compare('toyama_sori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
