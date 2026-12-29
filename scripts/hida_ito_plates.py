"""python -m scripts.hida_ito_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_ito import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = {}
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='axle':
                key = ('rotation',int(np.sign(m.centroid[2])))
            elif role=='line':
                key = ('scale',0)
            elif role=='beam':
                key = ('translation',0)
            elif role in ('mast','pillar') or role=='stage':
                key = None
            if key:
                groups.setdefault(key,[]).append(i)
            yield role,m
    export(path,stream,emission={'lamp':[1,.28,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Descent and recall'
        t = np.linspace(0,8,129)
        clock = accessor(t[:,None],'SCALAR')
        drop = 2.1*(1-np.cos(t*np.pi/4))
        roots = doc['scenes'][0]['nodes']
        moving = set()
        zero = 0*t
        for i,((kind,s),group) in enumerate(groups.items()):
            children = [ids[j] for j in group]
            moving.update(children)
            pivot = np.array([0,14,3*s]) if kind!='translation' else np.zeros(3)
            for j in children:
                mat = nodes[j]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            if s:
                half = -s*drop/1.4
                values = [np.sin(half),zero,zero,np.cos(half)]
            elif kind=='scale':
                values = [1+zero,1+drop/3,1+zero]
            else:
                values = [zero,-drop,zero]
            out = accessor(np.column_stack(values),'VEC4' if s else 'VEC3')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [j for j in roots if j not in moving]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbf26',red='dc251d',indigo='24478e',lamp='ff7834',stage='db9956',
                  pillar='b12914',seat='a22222',hair='251615',face='ffebc6',sleeve='eb8028',
                  lid='bd5525',saddle='996338',wedge='ffc125',axle='244d52',wheel='df3820',
                  line='ffd46b',flange='ed9b26',beam='914320',string='f2c07c')
    path = OUT/'hida_ito.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,.61,-1],[0,10,1],83,None),
             ('interior',[.28,.14,-1],[0,10,0],35,None),
             ('section',[1,0,0],[0,12,2],60,None),
             ('joinery',[1,.51,-.48],[10,14.6,-3],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(z)<6)&(abs(x)<16)&(y<17)
        if i==2:
            return (x<.2)&(x>-18)
        if i==3:
            keep = (abs(x-10)<1)&(abs(z+3)<1.4)&np.isin(r,['lid','wedge','saddle'])
            tri[r=='lid',:,1] += 1.6
            mask = r=='wedge'
            tri[mask,:,0] += np.sign(z[mask,None]+3)*1.4
            return keep
        return np.ones(len(x),bool)
    compare('hida_ito',tri,rgb,views,filters)


if __name__=='__main__':
    main()
