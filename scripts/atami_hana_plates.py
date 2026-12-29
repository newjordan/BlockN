"""python -m scripts.atami_hana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.atami_hana import members, PIVOTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='eye':
                groups.append([])
            if groups and len(groups[-1])<18:
                groups[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Bay breeze'
        t = np.linspace(0,12,289)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for k,g in enumerate(groups):
            i,j = divmod(k,13)
            p,axis = list(PIVOTS[i]),[0,0,1]
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-v for v in p]))
            roots.append(len(nodes))
            nodes.append(dict(name=f'star-{i}-{j}',translation=p,children=[len(nodes)-1]))
            half = -np.deg2rad(5.5*(j-6))*np.sin(np.pi*np.clip((t-i*.5)/5,0,1))**2
            out = accessor(np.column_stack([np.sin(half)[:,None]*axis,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=k,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='236581',hill='616750',fork='cf6631',tusk='ffbe39',axle='234069',mat='efd495',
                  gold='ffc438',red='bf331f',rose='f34365',jade='13ab85',iris='9854ce',sky='299ddd',
                  amber='fa7816',paper='fff1c9',kawara='354862',bamboo='fbc351',eye='ffaf32')
    path = OUT/'atami_hana.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.55,-1],[0,17,3],128,None),
             ('interior',[.56,.44,-1],[0,18,19],29,None),
             ('section',[1,.06,-.08],[0,20,17],81,None),
             ('joinery',[.81,.48,-1],[0,6,-6],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            cx,cy,cz = (tri.min(1)+tri.max(1)).T/2
            return (abs(cx)<13)&(cz>13)&(cz<25)&(cy>=14.75)&(cy<24)&(roles!='joist')
        if i==2:
            hill = roles=='hill'
            tri[hill,:,0] = np.clip(tri[hill,:,0],-5,0)
            return ((x<.1)&(x>-5)&(z>-10))|(roles=='hill')
        if i==3:
            keep = (abs(x)<1)&(z<0)&np.isin(roles,['fork','sill','axle','eye','tusk'])
            tri[roles=='tusk'] += [0,1,0]
            tri[(roles=='fork')&(z<-6)] += [0,0,-.85]
            tri[roles=='sill'] -= [0,.4,0]
            return keep
        return np.ones(len(x),bool)
    compare('atami_hana',tri,rgb,views,filters)


if __name__=='__main__':
    main()
