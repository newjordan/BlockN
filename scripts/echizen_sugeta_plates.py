"""python -m scripts.echizen_sugeta_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echizen_sugeta import members, stations, DROP
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shaft' or r=='axle' and len(groups)%3==2:
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Sugeta'
        time = np.linspace(0,8,385)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,p in enumerate(stations()):
            a = .24*np.sin(time*np.pi+i*np.pi/5)
            for j,z in enumerate((-.62,.62,None)):
                children = [ids[n] for n in groups[3*i+j]]
                moved.update(children)
                root = dict(children=children)
                if z is None:
                    kind = 'translation'
                    out = accessor(np.column_stack([0*a,DROP*(1-np.cos(a)),-DROP*np.sin(a)]),'VEC3')
                else:
                    pivot = p+[0,0,z]
                    root['translation'] = pivot.tolist()
                    for n in children:
                        mat = nodes[n]['matrix']
                        mat[12:15] = (mat[12:15]-pivot).tolist()
                    kind = 'rotation'
                    out = accessor(np.column_stack([np.sin(a/2),0*a,0*a,np.cos(a/2)]),'VEC4')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                roots.append(len(nodes))
                nodes.append(root)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='347983',fork='a44520',tenon='ed9946',drift='ffcf25',pillow='178484',
                  bamboo='ffc960',paper='fff2ce',pulp='98d3c4',vat='8e4224',arm='b83518',
                  hashira='ae3419',mast='832e18',eye='179481',journal='603926',rail='cf4522')
    path = OUT/'echizen_sugeta.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.9,.58,-1],[0,8,0],108,None),
             ('interior',[.46,.54,-1],[3,2,-27],9,None),
             ('section',[1,0,0],[0,11,0],77,(0,0)),
             ('joinery',[.78,.54,-1],[5.04,3.4,-27.62],3.2,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-3)<9)&(abs(z+27)<2.8)&(y<7)
        if i==3:
            keep = (abs(x-5.04)<.53)&(abs(z+27.62)<.43)&np.isin(roles,['fork','drift','tenon','pillow','journal'])
            mask = roles=='drift'
            tri[mask, :,0] += np.sign(z[mask,None]+27.62)*.78
            tri[roles=='tenon'] += [0,.48,0]
            tri[np.isin(roles,['journal','pillow'])] += [0,.69,0]
            return keep
        return y>-2
    compare('echizen_sugeta',tri,rgb,views,filters)


if __name__=='__main__':
    main()
