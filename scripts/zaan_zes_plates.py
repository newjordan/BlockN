"""python -m scripts.zaan_zes_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zaan_zes import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path,source=lambda: members(local=True)):
    export(path,source)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Six gangs in counterpoint'
        t = np.linspace(0,12,721)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        sizes = [(k,x,z,len(list(g))) for k,x,z,g in groups()]
        start = len(ids)-sum(s for *_,s in sizes)
        moved = set()
        zero = np.zeros_like(t)
        for kind,x,z,size in sizes:
            children = [ids[i] for i in range(start,start+size)]
            start += size
            moved.update(children)
            n = len(nodes)
            roots.append(n)
            parent = dict(children=children,name=f'{kind}:{x}:{z}')
            nodes.append(parent)
            wind = np.sign(x)*t*np.pi/6+.5
            angle = 2*wind+z*np.pi/6
            dx = np.cos(angle)
            h = 13+np.sin(angle)-np.sqrt(25-dx**2)
            if kind=='sails':
                for child in children:
                    nodes[child]['matrix'][13] -= 30
                angle = wind
            if kind=='link':
                angle = -np.arcsin(dx/5)
            values = {}
            if kind in ('gate','link'):
                values['translation'] = np.column_stack((x+zero,h,z+zero))
            else:
                parent['translation'] = [x,36 if kind=='sails' else 13,z]
            if kind!='gate':
                values['rotation'] = np.column_stack((zero,zero,np.sin(angle/2),np.cos(angle/2)))
            for key,v in values.items():
                parent[key] = v[0].tolist()
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=n,path=key)))
                anim['samplers'].append(dict(input=clock,output=accessor(v,'VEC'+str(v.shape[1])),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='904825',stock='d99a50',peg='ffbd19',green='176050',reed='aa8051',red='bf3218',
                  linen='ffecbb',lath='fff3cb',blade='566778',tooth='bacacf',log='ce8e45',deck='a36a47',
                  canal='39788a',guide='e59c55',rail='148a75',web='24879c',fork='dc9044',tongue='218479',
                  cotter='bc1e21',eye='fcd167',pin='809399')
    path = OUT/'zaan_zes.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.41,-1],[0,22,0],108,None),
             ('interior',[.52,.34,-1],[23,8,0],18,(2,-1)),
             ('section',[0,0,-1],[23,8,0],18,(2,0)),
             ('joinery',[.5,.35,-1],[23.25,11.8,0],6.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return (abs(x-23)<8)&(abs(z)<7)&(y<16)&(y>0)&(roles!='green')
        if i==3:
            keep = (abs(x-23)<2)&(abs(z)<1)&np.isin(roles,['fork','tongue','cotter'])
            tri[keep&(roles=='tongue')] += [.1,.95,0]
            tri[keep&(roles=='cotter')&(y<11.3)] += [0,0,-1]
            tri[keep&(roles=='cotter')&(y>11.3)] += [0,0,1]
            return keep
        return np.ones(len(x),bool)
    compare('zaan_zes',tri,rgb,views,filters)


if __name__=='__main__':
    main()
