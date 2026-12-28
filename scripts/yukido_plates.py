"""python -m scripts.yukido_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yukido import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rock='6b707a', ground='c8d9eb', snow='e0effa', shell='c33916', hide='ffdb88',
                  stud='452823', spine='ffb129', king='b03719', collar='db8642', brace='ac6137',
                  standard='98331c', step='e4ae65', rail='b83619', plate='bb5024', hashira='b4331b')
    path = OUT/'yukido.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.33,-1],[0,24,0],80,None),
             ('interior',[-1,.36,-.45],[11,6,-18],12,None),
             ('section',[0,0,-1],[13,20,-6],29,(2,-6)),
             ('joinery',[1,.32,-.75],[5.5,5.3,-18],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<-15)&(x>3)&(x<23)&~np.isin(roles,['snow','ground','approach','rafter'])
        if i==2:
            return (x>0)&(z<-3)
        if i==3:
            tri[roles=='spine',:,1] += .85
            return (z<-15)&(x>0)&np.isin(roles,['king','collar','brace','spine','standard','plate'])
        return np.ones(len(tri),bool)
    compare('yukido',tri,rgb,views,filters)


if __name__=='__main__':
    main()
