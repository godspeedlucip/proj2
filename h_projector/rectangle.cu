// Adapter for the installed TIGRE interpolated projection and its native geometry.
// build_roi.py supplies the helper definitions from the local TIGRE source.
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include "types_TIGRE.hpp"
#include <vector>
using namespace std;
#define PROJ_PER_BLOCK 9
__constant__ Point3D projParamsArrayDev[4*PROJ_PER_BLOCK];
__constant__ float projFloatsArrayDev[2*PROJ_PER_BLOCK];
__constant__ int zFirst,pixelStart[18];
void rollPitchYaw(Geometry,unsigned int,Point3D*);
void eulerZYZ(Geometry,Point3D*);
#include "tigre_select.inc"
#define CHECK(x) do { cudaError_t e=(x); if (e!=cudaSuccess) return (int)e; } while(0)

struct Plan {int nx,ny,nz,x,y,low,high; double dx,dy,dz,ox,oy,oz;};
__global__ void unpack(const short* hu,float* data,Plan p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.nx*p.ny*p.nz)return;
    int z=i%p.nz,y=i/p.nz%p.ny,x=i/(p.nz*p.ny);
    float mu=__fmul_rn(.02f,1.0f+__fdiv_rn((float)hu[i],1000.f));
    data[(z*p.ny+y)*p.nx+x]=fmaxf(0.f,mu);
}
__device__ float load(const float* data,int z,int y,int x,Plan p){
    if(x<0||x>=p.nx||y<0||y>=p.ny||z<0||z>=p.nz)return 0;
    return data[(z*p.ny+y)*p.nx+x];
}
__global__ void regular(const float* data,float* dest,Plan p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.x*p.y*(p.high-p.low))return;
    double x=(i%p.x)*p.dx+p.ox, y=(i/p.x%p.y)*p.dy+p.oy, z=(i/(p.x*p.y)+p.low)*p.dz+p.oz;
    int ix=floor(x),iy=floor(y),iz=floor(z);
    x-=ix;y-=iy;z-=iz;
    double v=0;
    #pragma unroll
    for(int k=0;k<=1;++k)for(int j=0;j<=1;++j)for(int l=0;l<=1;++l){
        v+=load(data,iz+k,iy+j,ix+l,p)*(k?z:1.-z)*(j?y:1.-y)*(l?x:1.-x);
    }
    dest[i]=(float)v;
}
__global__ void expand(const float* input,cudaSurfaceObject_t output,Plan p,int iso){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*p.x*p.y*(p.high-p.low))return;
    int x=i%(2*p.x),y=i/(2*p.x)%(2*p.y),z=i/(4*p.x*p.y);
    int x0=(x-1)>>1,y0=(y-1)>>1;
    int x1=min(p.x-1,x0+1),y1=min(p.y-1,y0+1);
    x0=max(x0,0); y0=max(y0,0);
    int o=(iso?z:z+p.low)*p.x*p.y;
    float wx=(x&1)?.25f:.75f, wy=(y&1)?.25f:.75f;
    float a=__fmul_rn(input[o+y0*p.x+x0],1-wx)+__fmul_rn(input[o+y0*p.x+x1],wx);
    float b=__fmul_rn(input[o+y1*p.x+x0],1-wx)+__fmul_rn(input[o+y1*p.x+x1],wx);
    float v=__fmul_rn(a,1-wy)+__fmul_rn(b,wy);
    surf3Dwrite(v,output,x*4,y,z);
}
extern "C" __declspec(dllexport) int projectROI(const short* hu, int* s, double* param, int iso, float* camera, int n, float* result, int rows,int cols,int* starts){
    Plan p={s[0],s[1],s[2],s[3],s[4],s[6],s[7],param[0],param[1],param[2],param[3],param[4],param[5]};
    int count=p.nx*p.ny*p.nz,work=p.x*p.y*(p.high-p.low);

    cudaArray_t arr;
    cudaResourceDesc res={};
    if(iso==2){
        cudaChannelFormatDesc channel=cudaCreateChannelDesc<float>();
        CHECK(cudaMalloc3DArray(&arr,&channel,make_cudaExtent(p.nx,p.ny,p.high)));
        res.resType=cudaResourceTypeArray;res.res.array.array=arr;
        cudaMemcpy3DParms pars={};
        pars.srcPtr=make_cudaPitchedPtr((void*)hu,4*p.nx,p.nx,p.ny);
        pars.dstArray=arr;
        pars.extent=make_cudaExtent(p.nx,p.ny,p.high);
        pars.kind=cudaMemcpyHostToDevice;
        CHECK(cudaMemcpy3D(&pars));
    }else{
    short* raw;float* input;float* temp=nullptr;
    if(iso>=3){
        CHECK(cudaMalloc(&input,(size_t)count*4));
        CHECK(cudaMemcpy(input,hu,(size_t)count*4,cudaMemcpyHostToDevice));
    }else{
    CHECK(cudaMalloc(&raw,count*2)); CHECK(cudaMalloc(&input,(size_t)count*4));
    CHECK(cudaMemcpy(raw,hu,count*2,cudaMemcpyHostToDevice));
    unpack<<<(count+255)/256,256>>>(raw,input,p);
    CHECK(cudaFree(raw));
    }
    if(iso==1 || iso==3){
        CHECK(cudaMalloc(&temp,(size_t)work*4));
        regular<<<(work+255)/256,256>>>(input,temp,p);
        CHECK(cudaFree(input));
        input=temp;
    }

    cudaChannelFormatDesc channel=cudaCreateChannelDesc<float>();
    CHECK(cudaMalloc3DArray(&arr,&channel,make_cudaExtent(2*p.x,2*p.y,p.high-p.low),cudaArraySurfaceLoadStore));
    res.resType=cudaResourceTypeArray;res.res.array.array=arr;
    cudaSurfaceObject_t surf;
    CHECK(cudaCreateSurfaceObject(&surf,&res));
    expand<<<(4*work+255)/256,256>>>(input,surf,p,iso);
    CHECK(cudaFree(input));
    CHECK(cudaDestroySurfaceObject(surf));
    }
    cudaTextureDesc desc={};
    desc.filterMode=cudaFilterModeLinear;
    desc.addressMode[0]=desc.addressMode[1]=desc.addressMode[2]=cudaAddressModeBorder;
    desc.readMode=cudaReadModeElementType;
    cudaTextureObject_t tex;
    CHECK(cudaCreateTextureObject(&tex,&res,&desc,NULL));
    CHECK(cudaMemcpyToSymbol(zFirst,&p.low,sizeof(int)));
    Geometry g={};
    g.nVoxelX=s[0]*(iso==2)+(iso!=2)*2*p.x;g.nVoxelY=s[1]*(iso==2)+(iso!=2)*2*p.y;g.nVoxelZ=s[5];
    g.dVoxelX=param[6];g.dVoxelY=param[7];g.dVoxelZ=param[8];
    g.sVoxelX=g.nVoxelX*g.dVoxelX;g.sVoxelY=g.nVoxelY*g.dVoxelY;g.sVoxelZ=g.nVoxelZ*g.dVoxelZ;
    g.nDetecU=648;g.nDetecV=474;g.dDetecU=g.dDetecV=.616f;
    g.accuracy=.5f;g.theta=g.psi=0;
    float o[]={float(param[9]),float(param[10]),float(param[11])},zero=0;
    g.offOrigX=o;g.offOrigY=o+1;g.offOrigZ=o+2;
    g.COR=g.dPitch=g.dRoll=&zero;
    float* d; CHECK(cudaMalloc(&d,(size_t)n*rows*cols*4));
    for(int block=0;block*9<n;++block){
        Point3D pts[36]={};float par[18]={};
        for(int j=0;j<9&&block*9+j<n;++j){
            float* v=camera+6*(block*9+j);
            g.alpha=v[0]; g.DSO=v+1;g.DSD=v+2;g.offDetecU=v+3;g.offDetecV=v+4;g.dYaw=v+5;
            computeDeltas(g,0,pts+j*4,pts+j*4+1,pts+j*4+2,pts+j*4+3);
            par[j*2]=*g.DSO;par[j*2+1]=floor(maxdistanceCuboid(g,0));
        }
        CHECK(cudaMemcpyToSymbol(projParamsArrayDev,pts,sizeof(pts)));
        CHECK(cudaMemcpyToSymbol(projFloatsArrayDev,par,sizeof(par)));
        if(rows==40 && cols==40){
            CHECK(cudaMemcpyToSymbol(pixelStart,starts+block*18,sizeof(int)*2*min(9,n-block*9)));
        }
        kernelPixelDetector<false><<<dim3((cols+8)/9,(rows+8)/9,1),dim3(9,9,9)>>>(g,d+block*9*rows*cols,block,n,tex,rows,cols);
        CHECK(cudaGetLastError());
    }
    CHECK(cudaMemcpy(result,d,(size_t)n*rows*cols*4,cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d));
    CHECK(cudaDestroyTextureObject(tex));
    CHECK(cudaFreeArray(arr));
    return 0;
}
