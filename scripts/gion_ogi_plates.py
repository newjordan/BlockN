"""python -m scripts.gion_ogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gion_ogi import members, TOP
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='eye':
                start = i
            if role=='washer':
                groups.append(range(start,i))
            yield role,m
    export(path,stream,emission={'lamp':[1,.28,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Fold and flourish'
        t = np.linspace(0,8,129)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moving = set()
        for i,g in enumerate(groups):
            children = [ids[j] for j in g]
            moving.update(children)
            half = np.radians((8-i)*8)*(1-np.cos(t*np.pi/4))/4
            out = accessor(np.column_stack([0*t,np.sin(half),0*t,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children))
        roots[:] = [j for j in roots if j not in moving]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gilt='ffbb22',silk='ffedbc',carmine='cb1929',stage='da9350',lamp='ff6934',
                  seat='a62226',riser='956443',pillar='b12b17',rail='d1371d',eye='af4020',
                  washer='efa626',journal='236c72',tenon='236c72',cap='b15423',keeper='ffbe23')
    path = OUT/'gion_ogi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.29,.78,-1],[0,9,-4],83,None),
             ('interior',[.34,-.39,-1],[0,10,-5],39,None),
             ('section',[1,0,0],[0,12,-5],58,None),
             ('joinery',[.52,.45,-1],[0,TOP+.6,0],5.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return np.isin(r,'mast bearing journal eye washer rib batten silk carmine gilt cap keeper tenon'.split())
        if i==2:
            return (x<.2)&(x>-19)
        if i==3:
            keep = np.isin(r,['journal','eye','washer','tenon','cap','keeper'])&(y>TOP-.58)
            tri[r=='journal',:,1] = tri[r=='journal',:,1].clip(TOP-.86,None)
            tri[r=='tenon',:,1] += .38
            tri[r=='cap',:,1] += 1.8
            mask = r=='keeper'
            tri[mask,:,0] += np.sign(z[mask,None])*1.48
            tri[mask,:,1] += .38
            return keep
        return np.ones(len(x),bool)
    compare('gion_ogi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
