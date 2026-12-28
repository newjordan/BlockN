"""python -m scripts.salzburg_musik_plates [--reload]"""
import sys
import numpy as np
from core.architecture.salzburg_musik import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(arch='c67a39',lock='ffb320',draw='d03518',mast='903816',copper='389688',
                  gilt='ffbe37',rose='c83e17',clad='ae6636',flame='ffda76',screen='d7954a',pipe='c4bbb1')
    path = OUT/'salzburg_musik.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.69,.43,-1],[0,26,4],111,None),
             ('interior',[.125,.11,-1],[0,11,4],32,None),
             ('section',[0,0,-1],[0,11,0],48,None),
             ('joinery',[.31,.6,-1],[0,22,0],7.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-19)&(z<37)&(abs(x)<13)&~np.isin(roles,['kawara','copper','purlin','ring','clad'])
        if i==2:
            return ((abs(z)<1.01)|(roles=='purlin')|((roles=='board')&(y<0)))&(roles!='ring')
        if i==3:
            keep = (abs(z)<.4)&(abs(x)<.3)&np.isin(roles,['lock','draw'])
            tri[keep&(roles=='lock')] += [-.18,0,-1.4]
            tri[keep&(roles=='draw')] += [.18,.55,1.4]
            # Independent GLB nodes: 12 vertices at springers, 20 elsewhere.
            ids = np.flatnonzero((abs(z)<.4)&(roles=='arch'))
            for part in np.split(ids,np.cumsum([44]+[76]*14)):
                if y[part].mean()>21.6:
                    keep[part] = True
                    tri[part] += [np.sign(x[part].mean())*.85,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('salzburg_musik',tri,rgb,views,filters)


if __name__=='__main__':
    main()
