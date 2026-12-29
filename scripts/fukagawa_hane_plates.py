"""python -m scripts.fukagawa_hane_plates [--reload]"""
import sys
import trimesh
import numpy as np
from core.architecture.fukagawa_hane import PIVOTS, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        moving = False
        for i,(r,m) in enumerate(members()):
            if r in ('axle','keel'):
                moving = True
                groups.append([])
            if r=='bed':
                moving = False
            if moving:
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Lumber convoy'
        t = np.linspace(0,48,1153)
        travel = -51*np.cos(t*np.pi/24)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,pivot) in enumerate(zip(groups,PIVOTS+[(0,0,-51)],strict=True)):
            children = [ids[n] for n in group]
            moved.update(children)
            for j in children:
                mat = nodes[j]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            roots.append(len(nodes))
            x,_,z = pivot
            if x:
                u = np.clip((22-abs(travel-z))/9,0,1)
                a = -np.sign(x)*np.radians(38)*u*u*(3-2*u)
                out = accessor(np.column_stack([0*t,0*t,np.sin(a),np.cos(a)]),'VEC4')
                kind = 'rotation'
            else:
                out = accessor(np.column_stack([0*t,0*t,travel]),'VEC3')
                kind = 'translation'
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(children=children,translation=pivot))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='248895',quay='90806c',timber='eeaa60',cedar='9a381e',bale='dfa452',
                  gold='ffbf42',red='e63218',diamond='ee9625',deck='d19463',bed='eb7836',
                  bonnet='a32a12',drift='ffd959',girder='ae4622',rack='bb4212')
    name = 'fukagawa_hane'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    # Section through the open centre pair as the lighter passes at t=12s.
    import json, struct
    data = path.read_bytes()
    end = 20+struct.unpack_from('<I',data,12)[0]
    doc = json.loads(data[20:end])
    def pose():
        anim = doc['animations'][0]
        for i in (2,3,6):
            acc = doc['accessors'][anim['samplers'][i]['output']]
            start = end+8+doc['bufferViews'][acc['bufferView']]['byteOffset']
            n = 3 if i==6 else 4
            q = np.frombuffer(data,'<f4',n,start+288*n*4)
            if i==6:
                mask = np.isin(r,['keel','strake','bale','cord'])
                tri[mask] += q-[0,0,-51]
            else:
                pivot = PIVOTS[i]
                mask = (abs(z)<5)&(x*pivot[0]>0)&np.isin(r,['axle','girder','deck','red','gold','diamond','collar'])&(abs(x)<14)
                rot = trimesh.transformations.quaternion_matrix(np.roll(q,1))[:3,:3]
                tri[mask] = (tri[mask]-pivot)@rot.T+pivot
    views = [('exterior',[.32,.78,-1],[0,8,0],120,None),
             ('interior',[.46,.44,-1],[29,11,-22],25,(2,-29)),
             ('section',[0,0,-1],[0,9,0],39,(2,0)),
             ('joinery',[.65,.47,-1],[13,6.1,-4],5.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x-13)<2)&(abs(z+4)<1)&np.isin(r,['bed','bonnet','drift'])
            tri[keep&(r=='bonnet'),:,1] += 1.25
            tri[keep&(r=='drift'),:,1] += 2.15
            return keep
        if i==1:
            return (x>20.5)&(z<0)&(y<17.3)&~np.isin(r,['kawara','lath','rafter'])
        if i==2:
            pose()
            return ((abs(z)<6)&(abs(x)<20)&(y<16))|np.isin(r,['keel','strake','bale','cord','water','quay'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
