"""python -m scripts.nagasaki_uroko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_uroko import static, groups, height
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    spans = []
    def local():
        yield from static()
        for k,i,cloth,stock in groups():
            parts = list(stock)
            spans.append((k,i,cloth,len(parts)))
            yield from parts
    export(path,local)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Uroko: travelling silk shear'
        t = np.arange(481)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        start = len(ids)-sum(n for *_,n in spans)
        moved = set(ids[j] for j in range(start,len(ids)))
        roots[:] = [j for j in roots if j not in moved]
        def track(index,key,a):
            nodes[index][key] = a[0].tolist()
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=index,path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(a,'VEC'+str(a.shape[1])),interpolation='LINEAR'))
        def spin(a):
            return np.column_stack((0*t,0*t,np.sin(a/2),np.cos(a/2)))
        for k,i,cloth,n in spans:
            kids = [ids[j] for j in range(start,start+n)]
            start += n
            y = height(k,i,t)
            root = len(nodes)
            nodes.append(dict(children=kids))
            roots.append(root)
            track(root,'translation',np.column_stack((0*t+3*i-36,y,0*t+12*k)))
            if cloth:
                # Continuous signed SVD of [[1,0],[slope,1]] avoids glTF matrix animation.
                half = (height(k,i+1,t)-y)/6
                beta = np.arctan(half)
                stretch = np.exp(np.arcsinh(half))
                nodes[root]['children'] = [root+1]
                nodes.append(dict(children=kids))
                track(root,'rotation',spin(np.pi/4+beta/2))
                track(root,'scale',np.column_stack((stretch,1/stretch,1+0*t)))
                track(root+1,'rotation',spin(-np.pi/4+beta/2))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='00a683',gold='ffcb39',fire='fa3720',sea='075361',indigo='3743c8',
                  ivory='fff8d4',ink='151525',fin='ff692b',bamboo='feb755',yard='bda587',
                  pole='b35328',drift='ffb61b',stretcher='147080',kawara='263343')
    path = OUT/'nagasaki_uroko.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.32,-1],[0,22,20],110,None),
             ('interior',[.71,.38,-1],[0,11,0],10,(2,0)),
             ('section',[1,.05,0],[0,26,22],68,(0,0)),
             ('joinery',[.87,.64,-1],[0,11.4,0],4.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<5)&(abs(z)<3)
        if i==2:
            return abs(x)<1.49
        if i==3:
            keep = (abs(x)<1)&(abs(z)<2)&np.isin(roles,['pole','drift','stretcher'])
            tri[keep&(roles=='stretcher'),:,1] += .9
            tri[keep&(roles=='drift'),:,2] -= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('nagasaki_uroko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
