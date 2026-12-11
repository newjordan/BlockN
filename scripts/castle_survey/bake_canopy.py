"""Derive crown centres and heights from BVV non-ground returns (no castle imagery).
Inputs are the local returns and DEM crop made by sample_bavaria.py. Crown
radii/positions are approximations; points classified as buildings are excluded.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, distance_transform_edt


def bake(root,out):
    data=np.load(root/'returns.npy');x,n,h,cl=data.T[:4];u=np.floor(x+150).astype(int);v=np.floor(n+150).astype(int)
    ok=(u>=0)&(v>=0)&(u<301)&(v<301);u=u[ok];v=v[ok];h=h[ok];cl=cl[ok]
    dem=np.load(root/'ridge-dem.npz')['elevation'];height=h-dem[v,u];k=(cl==20)&(height>2)&(height<48);canopy=np.zeros_like(dem);np.maximum.at(canopy,(v[k],u[k]),height[k]);build=np.zeros_like(dem);build[v[cl==6],u[cl==6]]=1
    sm=gaussian_filter(canopy,.94);hi=maximum_filter(sm,7);rr,cc=np.where((sm==hi)&(sm>3.5)&(distance_transform_edt(build<1)>2.0));rows=[]
    for j in np.argsort(-sm[rr,cc]):
        c,r=cc[j],rr[j];x=c-150-6.36;n=r-150+3.03;h0=canopy[max(0,r-2):r+3,max(0,c-2):c+3].max();
        if -71<x<69 and -21<n<20:continue
        if any((x-a)**2+(n-b)**2<(max(2.8,min(h0,hh)*.16))**2 for a,b,hh in rows):continue
        rows.append((x,n,h0))
    rows=np.array(rows,dtype='f4');np.savez_compressed(out,crowns=rows);print('crown centres, height p10/50/90',len(rows),np.percentile(rows[:,2],[10,50,90]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();bake(a.root,a.out)
