"""python -m scripts.aizu_kome_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aizu_kome import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stilt='9f5430',guard='e6af60',head='853124',lightkey='ffce31',darkkey='cf4b12',
                  snow='effaff',court='a9bace',heart='aa5530',cedar='bf703e',rail='bd3015',
                  mast='923120',gilt='ffc644',shutter='5e3026',joist='b47144',fascia='283249')
    path = OUT/'aizu_kome.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.53,-1],[0,11,2],132,None),
             ('interior',[.46,.29,-1],[0,6,3],26,(2,-.47)),
             ('section',[0,0,-1],[0,20,0],43,(2,-.54)),
             ('joinery',[.62,.64,-1],[0,4.56,0],7.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<11)&(abs(z)<11)&(y<11.2)&~np.isin(roles,['snow','taruki','fascia'])
        if i==2:
            return (abs(x)<19)&(abs(z)<12)&~np.isin(roles,['court','heart','cedar','shutter','renji','plaster','snow','gilt']) | ((abs(x)<12)&(abs(z)<12)&np.isin(roles,['snow','gilt'])&(y>28))
        if i==3:
            keep = (abs(x)<1.5)&(abs(z)<1.5)&np.isin(roles,['stilt','guard','head','lightkey','darkkey'])
            for role,shift in [('guard',[-1.63,.47,0]),('head',[1.51,1.05,0]),('lightkey',[1.81,1.47,0]),('darkkey',[-.41,1.47,0])]:
                tri[keep&(roles==role)] += shift
            return keep
        return np.ones(len(x),bool)
    compare('aizu_kome',tri,rgb,views,filters)


if __name__=='__main__':
    main()
