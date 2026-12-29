"""python -m scripts.nagoya_taka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_taka import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Falcon salute'
        t = np.linspace(0,4,193)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        stock = [(pivot,len(list(parts))) for pivot,parts in groups()]
        start = len(ids)-sum(n for _,n in stock)
        for j,(pivot,count) in enumerate(stock):
            children = [ids[i] for i in range(start,start+count)]
            start += count
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            bay,wing = divmod(j,16)
            side,i = divmod(wing,8)
            phase = (48*t-8*bay-3*i)*np.pi/48
            h = np.deg2rad(16)*(2*side-1)*(1-np.cos(phase))
            q = np.column_stack((0*t,0*t,np.sin(h),np.cos(h)))
            nodes.append(dict(children=children,translation=pivot,rotation=q[0].tolist()))
            roots.append(len(nodes)-1)
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='a79074',ink='242034',umber='97442a',ivory='fff1ce',gold='ffa71a',
                  drift='ffd02b',socket='177877',quill='da5a23',hub='a93624',spindle='ffba67',talon='fcac21')
    path = OUT/'nagoya_taka.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.34,.49,-1],[0,11,19],119,None),
             ('interior',[.39,.35,-1],[0,6,0],16,(2,-4)),
             ('section',[-.12,.06,-1],[0,10,0],24,(2,0)),
             ('joinery',[.45,.67,-1],[2,6,-1.4],2.1,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return ((abs(x)<6.5)&(abs(z)<6)&(y<13)) | np.isin(roles,["dais","board"])&(abs(z)<6)&(y<=2)
        if i==2:
            return ((abs(x)<6.5)|(y>13)|(y<=2))&(abs(z)<9)
        if i==3:
            keep = np.isin(roles,['hub','socket','quill','drift','spindle'])&(x>1)&(x<3)&((z< -1.21)|(roles=="spindle"))
            tri[keep&(roles=='drift'),:,1] += .48
            tri[keep&(roles=='quill'),:,2] -= .53
            return keep
        return y>-2
    compare('nagoya_taka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
