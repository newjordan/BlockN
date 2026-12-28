"""python -m scripts.kurobe_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kurobe import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='ba3419',paper='fff1cb',plate='ca5020',hijiki='d86428',
                  west='ac451a',east='e69946',lower='ffcb26',upper='32999a',rock='52654d',
                  masu='ffb43d',rail='ed461d',picket='ac3018',renji='71382a',ring='ffba23',
                  arm='b35d28',brace='c78744',saddle='842f1c',mast='69372a')
    path = OUT/'kurobe.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.67,.48,-1],[0,-7,0],118,None),
             ('interior',[1,.36,-.62],[10,3,0],21,None),
             ('section',[-1,0,0],[10,-9,0],68,(0,10.01)),
             ('joinery',[.6,.45,-1],[0,-.3,-.5],5.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x-10)<7)&(y<6.5)&np.isin(roles,["post","board","hashira","nuki","kusabi","masu","hijiki","makito"])
        if i==2:
            return (abs(x-10)<9)
        if i==3:
            keep = (abs(x)<11)&(abs(z)<1)&np.isin(roles,['west','east','lower','upper'])
            tri[keep&(roles=='upper')] += [0,1,-1.35]
            tri[keep&(roles=='lower')] += [0,0,-1.35]
            tri[keep&(roles=='east')] += [0,.84,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kurobe',tri,rgb,views,filters)


if __name__=='__main__':
    main()
