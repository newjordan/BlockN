"""python -m scripts.toyama_yuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyama_yuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='dce6f0',guide='b56633',tail='26877f',cheek='954321',dog='ffb21a',
                  keeper='b62b13',paper='ffdb86',lacquer='b42e17',gold='ffb826',frame='ad361d')
    path = OUT/'toyama_yuki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.41,-1],[0,19,0],91,None),
             ('interior',[.39,.26,-1],[0,19,0],19,(2,0)),
             ('section',[0,0,-1],[0,24,0],53,(2,2)),
             ('joinery',[.62,1,.44],[2,28,4.6],3.65,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            keep = (abs(x)<11)&(abs(z)<11)
            if i==1:
                keep &= (y>11)&(y<30)&~np.isin(roles,['renji','kawara','taruki','fascia'])
            return keep
        if i==3:
            keep = (abs(x-2)<.6)&(abs(z-4.6)<1.7)&np.isin(roles,['guide','tail','dog','cheek','keeper'])
            # Shorten the long posts at existing socket shoulders to see the undercut.
            for role in ('guide','tail'):
                mask = keep&(roles==role)
                keep[mask&(tri[:,:,1].min(1)>28.6)&(tri[:,:,1].max(1)<41.99)] = False
                tri[mask,:,1] = tri[mask,:,1].clip(27.4,28.6)
            tri[keep&(roles=='tail')] += [0,.12,-.61]
            tri[keep&(roles=='keeper')] += [.84,.33,0]
            tri[keep&(roles=='dog')] += [0,.5,.45]
            return keep
        return np.ones(len(tri),bool)
    compare('toyama_yuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
