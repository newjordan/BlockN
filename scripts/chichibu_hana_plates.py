"""python -m scripts.chichibu_hana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_hana import members, flower, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(scarlet='db2c18',rose='fd7496',ivory='fff8dc',gold='ffb721',indigo='202458',
                  court='413b55',glow='ffdf72',ink='391932',tassel='ea3521',band='114e5a',
                  spindle='b13a22',east='ffbd55',west='bd7133',bud='ffcc18',lip='672e23')
    export(path,members,emission={'glow':[1,.54,.09]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,12,721)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        n = len(list(flower()))
        start = len(ids)-len(SITES)*n
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for j,p in enumerate(SITES):
            kids = [ids[i] for i in range(start,start+n)]
            start += n
            for i in kids:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-p).tolist()
            phase = np.pi*t/6
            angle = (-1)**j*(phase+.44*np.sin(phase+j))
            q = np.zeros((len(t),4))
            q[:,1],q[:,3] = np.sin(angle/2),np.cos(angle/2)
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            nodes.append(dict(children=kids,translation=list(p),rotation=q[0].tolist()))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'chichibu_hana.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.49,-1],[0,10,-15],117,None),
             ('interior',[.45,.58,-1],[0,10,0],37,(2,-4)),
             ('section',[-1,.04,0],[0,11,-16],83,(0,0)),
             ('joinery',[.65,.6,-1],[0,9.5,-39],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<17)&~np.isin(roles,['plaster','kawara','renji'])
        if i==3:
            keep = (abs(x)<2)&(abs(z+39)<2)&np.isin(roles,['spindle','west','east','band','lip'])
            for role,d in [('west',-1),('east',1)]:
                tri[keep&(roles==role),:,0] += d
            tri[keep&(roles=='band'),:,1] += np.where(y[keep&(roles=='band')]>9,1.1,-1.1)[:,None]
            return keep
        return np.ones(len(x),bool)
    compare('chichibu_hana',tri,rgb,views,filters)


if __name__=='__main__':
    main()
