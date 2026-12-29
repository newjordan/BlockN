"""python -m scripts.inuyama_dolls_plates [--reload]"""
import json
import struct
import sys
import numpy as np
from core.architecture.inuyama_dolls import members, lift
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def rig(path, populate):
    # Insert transform parents; keep the original instanced meshes and materials.
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    buf = bytearray(raw[end+8:])
    nodes = doc['nodes']
    ids = {int(n['name'].split('.')[-1]):i for i,n in enumerate(nodes) if 'mesh' in n}
    anim = dict(name='Procession',channels=[],samplers=[])
    doc['animations'] = [anim]
    def accessor(a,kind):
        data = np.asarray(a,'<f4')
        views = doc['bufferViews']
        views.append(dict(buffer=0,byteOffset=len(buf),byteLength=data.nbytes))
        buf.extend(data.tobytes())
        ac = doc['accessors']
        ac.append(dict(bufferView=len(views)-1,componentType=5126,count=len(data),type=kind,
                       min=data.min(0).tolist(),max=data.max(0).tolist()))
        return len(ac)-1
    populate(doc,nodes,ids,anim,accessor)
    doc['buffers'][0]['byteLength'] = len(buf)
    text = json.dumps(doc,separators=(',',':')).encode()
    text += b' '*(-len(text)%4)
    path.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(text)+len(buf),len(text),b'JSON')+text+
                     struct.pack('<I4s',len(buf),b'BIN\0')+buf)

def animate(path,groups,*,swing=None, slide=None):
    def populate(doc,nodes,ids,anim,accessor):
        time = np.linspace(0,4,97)
        theta = time*np.pi/2
        if swing is not None:
            theta = swing*np.sin(theta)
            anim["name"] = "Reflectors"
        clock = accessor(time[:,None],'SCALAR')
        zero = np.zeros_like(theta)
        rotation = accessor(np.column_stack([np.sin(theta/2),zero,zero,np.cos(theta/2)]),'VEC4')
        if slide is not None:
            anim["name"] = "Fusuma"
            travel = accessor(np.column_stack([slide*(1-np.cos(theta))/2,zero,zero]),"VEC3")
        moved = set()
        for start,count,pivot,rim in groups:
            children = [ids[j] for j in range(start,start+count)]
            moved.update(children)
            parent = dict(children=children)
            if slide is not None:
                target,out = "translation",travel
            elif rim is None:
                for j in children:
                    mat = nodes[j]['matrix']
                    mat[12:15] = (mat[12:15]-pivot).tolist()
                parent['translation'] = pivot.tolist()
                target,out = 'rotation',rotation
            else:
                delta = [lift(rim,t)-lift(rim,0) for t in theta]
                target,out = 'translation',accessor(np.column_stack([zero,delta,zero]),'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation="LINEAR" if slide is not None else "STEP"))
            doc['scenes'][0]['nodes'].append(len(nodes))
            nodes.append(parent)
        doc['scenes'][0]['nodes'] = [i for i in doc['scenes'][0]['nodes'] if i not in moved]
    rig(path,populate)
    print(len(groups),'animated groups')


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shaft':
                pivot = m.bounds.mean(0)
                groups.append((i,2,pivot,None))
            if r=='cam':
                groups.append((i,2,pivot,None))
                top = m.vertices.copy()-pivot
            if r=='heel':
                groups.append((i+1,11,pivot,np.vstack([top,m.vertices-pivot])))
            yield r,m
    export(path,stream)
    animate(path,groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cam='cc5123',heel='168680',shaft='723c21',key='ffbe23',shoe='efb660',stem='d78741',
                  robe='c1271c',sleeve='e3441e',obi='ffbd24',mask='fff4d6',hat='262237',eye='171424',
                  gold='f7ab20',hashira='b62718',guide='206564',makito='dc6021',masu='e7a537')
    path = OUT/'inuyama_dolls.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.27,.42,-1],[0,22,18],211,None),
             ('interior',[.36,.23,-1],[0,15,0],23,None),
             ('section',[1,.04,-.09],[0,28,0],61,None),
             ('joinery',[1,.47,-.72],[0,2.85,0],5.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<11)&(y>10)&(y<19.55)&~np.isin(roles,["taruki","kawara","fascia"])&(z>-4)
        if i==2:
            return (x<1)&(x>-14)&(abs(z)<9)
        if i==3:
            keep = (abs(x)<1.4)&(y<5)&np.isin(roles,['cam','heel','shaft','key','stem','shoe'])
            tri[keep&(roles=='cam')] += [.95,.85,0]
            tri[keep&(roles=='heel')] += [0,-.55,0]
            tri[(y<4)&(roles=='key')] += [0,.37,0]
            tri[keep&np.isin(roles,['stem','shoe'])] += [0,1.1,0]
            return keep | ((y<4)&np.isin(roles,['shaft','key']))
        return np.ones(len(x),bool)
    compare('inuyama_dolls',tri,rgb,views,filters)


if __name__=='__main__':
    main()
