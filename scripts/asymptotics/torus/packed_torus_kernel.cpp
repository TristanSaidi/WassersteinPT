// Symmetric gradient-kernel products for the sixteen-dimensional torus.
// Each upper-triangular tile is read once and contributes to both output blocks.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#else
static constexpr int omp_get_thread_num() { return 0; }
#endif
#include <vector>

namespace {
constexpr int dim = 16;
constexpr int tile = 128;
constexpr int bins = 8192;

inline void radial(double angle_sum, const double* table, double& a, double& b) {
    double position = std::clamp((dim-angle_sum)*(bins/(2.0*dim)), 0.0, double(bins));
    int index = std::min(int(position), bins-1);
    double u = position-index;
    const double* c = table+8*index;
    a = ((c[3]*u+c[2])*u+c[1])*u+c[0];
    b = ((c[7]*u+c[6])*u+c[5])*u+c[4];
}

struct Tile { int i,j; size_t offset; };
std::vector<Tile> tiles(int n) {
    std::vector<Tile> out;
    size_t offset=0;
    for(int i=0;i<n;i+=tile) for(int j=i;j<n;j+=tile) {
        out.push_back({i,j,offset});
        offset+=size_t(std::min(tile,n-i))*std::min(tile,n-j);
    }
    return out;
}
}
#ifdef __AVX512F__
inline float sum16(__m512 v) { return _mm512_reduce_add_ps(v); }

extern "C" size_t packed_size(int n) {
    auto blocks=tiles(n);
    auto last=blocks.back();
    return last.offset+size_t(n-last.i)*(n-last.j);
}
extern "C" void prepare(int n,int threads,const double* s,const double* c,const double* table,
                        float* a,float* b) {
    auto blocks=tiles(n);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(size_t k=0;k<blocks.size();++k) {
        auto [i0,j0,off]=blocks[k];
        int ni=std::min(tile,n-i0),nj=std::min(tile,n-j0);
        for(int i=i0;i<i0+ni;++i) for(int j=j0;j<j0+nj;++j) {
            double angle_sum=0.;
            #pragma omp simd reduction(+:angle_sum)
            for(int d=0;d<dim;++d)angle_sum+=s[dim*i+d]*s[dim*j+d]+c[dim*i+d]*c[dim*j+d];
            double x,y;radial(angle_sum,table,x,y);
            size_t idx=off+size_t(i-i0)*nj+(j-j0);
            a[idx]=x;b[idx]=y;
        }
    }
}

extern "C" void product(int n,int threads, const float* s,const float* c,
                        const float* a,const float* b,const float* v,double* out) {
    auto blocks=tiles(n);
    size_t size=size_t(n)*dim;
    std::vector<double> partial(size*threads,0.);
    #pragma omp parallel num_threads(threads)
    {
        double* result=partial.data()+size*omp_get_thread_num();
        alignas(64) float target[tile*dim];
        #pragma omp for schedule(static)
        for(size_t k=0;k<blocks.size();++k) {
            auto [i0,j0,off]=blocks[k];
            int ni=std::min(tile,n-i0),nj=std::min(tile,n-j0);
            std::fill(target,target+nj*dim,0.f);
            for(int i=i0;i<i0+ni;++i) {
                __m512 si=_mm512_loadu_ps(s+i*dim),ci=_mm512_loadu_ps(c+i*dim);
                __m512 vi=_mm512_loadu_ps(v+i*dim),acc=_mm512_setzero_ps();
                int start=i0==j0 ? i : j0;
                for(int j=start;j<j0+nj;++j) {
                    size_t idx=off+size_t(i-i0)*nj+(j-j0);
                    __m512 sj=_mm512_loadu_ps(s+j*dim),cj=_mm512_loadu_ps(c+j*dim);
                    __m512 vj=_mm512_loadu_ps(v+j*dim);
                    __m512 sn=_mm512_fmsub_ps(si,cj,_mm512_mul_ps(ci,sj));
                    __m512 cs=_mm512_fmadd_ps(si,sj,_mm512_mul_ps(ci,cj));
                    __m512 diag=_mm512_mul_ps(cs,_mm512_set1_ps(a[idx]));
                    float scale=b[idx];
                    acc=_mm512_fmadd_ps(diag,vj,acc);
                    acc=_mm512_fnmadd_ps(sn,_mm512_set1_ps(scale*sum16(_mm512_mul_ps(sn,vj))),acc);
                    if(i!=j) {
                        float* dest=target+(j-j0)*dim;
                        __m512 t=_mm512_fmadd_ps(diag,vi,_mm512_load_ps(dest));
                        t=_mm512_fnmadd_ps(sn,_mm512_set1_ps(scale*sum16(_mm512_mul_ps(sn,vi))),t);
                        _mm512_store_ps(dest,t);
                    }
                }
                alignas(64) float row[dim];_mm512_store_ps(row,acc);
                for(int d=0;d<dim;++d)result[i*dim+d]+=row[d];
            }
            for(int j=0;j<nj*dim;++j)result[j0*dim+j]+=target[j];
        }
    }
    #pragma omp parallel for num_threads(threads)
    for(size_t i=0;i<size;++i){
        double sum=0.;for(int t=0;t<threads;++t)sum+=partial[t*size+i];out[i]=sum;
    }
}

#endif

// Re-evaluate coefficients and products in double precision independently of the packed arrays.
extern "C" void accurate(int n,int threads,const double* s,const double* c,const double* table,
                          const double* v,double* out) {
    auto blocks=tiles(n);
    size_t size=size_t(n)*dim;
    std::vector<double> partial(size*threads,0.);
    #pragma omp parallel num_threads(threads)
    {
        double* result=partial.data()+size*omp_get_thread_num();
        #pragma omp for schedule(static)
        for(size_t k=0;k<blocks.size();++k) {
            auto [i0,j0,off]=blocks[k];
            int ni=std::min(tile,n-i0),nj=std::min(tile,n-j0);
            for(int i=i0;i<i0+ni;++i) {
                alignas(64) double acc[dim]={};
                for(int j=(i0==j0 ? i : j0);j<j0+nj;++j) {
                    alignas(64) double sn[dim],cs[dim];
                    double angle_sum=0.,left=0.,right=0.;
                    #pragma omp simd reduction(+:angle_sum,left,right)
                    for(int d=0;d<dim;++d) {
                        cs[d]=s[dim*i+d]*s[dim*j+d]+c[dim*i+d]*c[dim*j+d];
                        sn[d]=s[dim*i+d]*c[dim*j+d]-c[dim*i+d]*s[dim*j+d];
                        angle_sum+=cs[d];left+=sn[d]*v[dim*j+d];right+=sn[d]*v[dim*i+d];
                    }
                    double a,b;radial(angle_sum,table,a,b);
                    #pragma omp simd
                    for(int d=0;d<dim;++d)acc[d]+=a*cs[d]*v[dim*j+d]-b*left*sn[d];
                    if(i!=j){
                        #pragma omp simd
                        for(int d=0;d<dim;++d)result[dim*j+d]+=a*cs[d]*v[dim*i+d]-b*right*sn[d];
                    }
                }
                for(int d=0;d<dim;++d)result[dim*i+d]+=acc[d];
            }
        }
    }
    #pragma omp parallel for num_threads(threads)
    for(size_t i=0;i<size;++i){
        double sum=0.;for(int t=0;t<threads;++t)sum+=partial[t*size+i];out[i]=sum;
    }
}
