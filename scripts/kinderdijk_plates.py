"""python -m scripts.kinderdijk_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kinderdijk import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bed="974529",lap="cc7533",runner="16898b",scarf="165565",cone="ffbe33",reed="907148",rib="d18849",stock="ae3930",stripe="bb382a",linen="fff0cd",boss="ffa731",water="529299",bank="758445",mast="8d381b",rail="fff0ce",rim="226457")
    path = OUT/'kinderdijk.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.26,.85,1],[0,16,0],237,None),
             ('interior',[.41,.42,1],[0,23,0],18,None),
             ('section',[0,0,1],[0,17,0],47,None),
             ('joinery',[1,.46,.32],[5,24,.16],4.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<9)&(tri[:,:,2].max(1)<2)&(abs(z)<9)&((tri[:,:,1].min(1)>16)|(roles=="drive"))&(tri[:,:,1].max(1)<30)&~np.isin(roles,["kawara","rib"])&~np.isin(roles,['reed','fascia'])
        if i==2:
            return (abs(x)<12)&(abs(z)<1.7)|((abs(x)<10)&(abs(z)<10)&(roles=="shaft"))
        if i==3:
            q = np.arctan2(z,x)*24/(2*np.pi)
            keep = ((np.isin(roles,['lap','scarf'])&(q>-.001)&(q<1.251)) |
                    (np.isin(roles,['runner','bed'])&(q>-1.001)&(q<.251)) |
                    ((roles=='cone')&(q>-.28)&(q<.53))) & (abs(x)<7)&(abs(z)<3)
            for role,dy,dz in [('lap',-.42,.42),('bed',-.42,-.42),('runner',.42,-.42),('scarf',.42,.42)]:
                tri[keep&(roles==role)] += [0,dy,dz]
            return keep
        return np.ones(len(tri),bool)
    compare('kinderdijk',tri,rgb,views,filters)


if __name__=='__main__':
    main()
