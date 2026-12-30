// Mixed Hessians of the Euclidean and embedded periodic Matérn kernels.
// Each symmetric tile contributes to both halves of the matrix-vector product.
#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#else
static constexpr int omp_get_thread_num() { return 0; }
#endif
#include <vector>
using std::size_t;
constexpr int tile=128;
constexpr int bins=8192;
struct Tile { int i,j; size_t offset; };

#ifdef __AVX512F__

static std::vector<Tile> tiles(int n) {
    std::vector<Tile> blocks;
    size_t offset=0;
    for (int i=0;i<n;i+=tile) {
        for (int j=i;j<n;j+=tile) {
            blocks.push_back({i,j,offset});
            offset+=size_t(std::min(n-i,tile))*std::min(n-j,tile);
        }
    }
    return blocks;
}

extern "C" size_t packed_size(int n) {
    auto last=tiles(n).back();
    return last.offset+size_t(n-last.i)*(n-last.j);
}

#endif

inline void radial(double distance,const double* table,double& a,double& b) {
    double index=std::clamp(distance,0.,double(bins));
    int i=std::min(int(index),bins-1);
    const double* t=table+8*i;
    double u=index-i;
    a=((t[3]*u+t[2])*u+t[1])*u+t[0];
    b=((t[7]*u+t[6])*u+t[5])*u+t[4];
}

// The periodic input holds the sine and cosine of every coordinate.
// Tables use squared chord distance or ordinary squared distance.
template<int D,bool Periodic>
inline void coefficients(const double* x,const double* y,const double* table,double& a,double& b) {
    double r=0;
    for (int k=0;k<D;++k) {
        double v=x[k]-y[k];
        r+=v*v;
        if constexpr (Periodic) {
            double u=x[k+D]-y[k+D];
            r+=u*u;
        }
    }
    radial(r*(bins/(Periodic ? 4.*D : 4.)),table,a,b);
}

#ifdef __AVX512F__
template<int D,bool Periodic>
static void prepare(int n,int threads,const double* x,const double* table,float* a,void* b) {
    constexpr int M=Periodic ? 2*D : D;
    auto blocks=tiles(n);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t k=0;k<blocks.size();++k) {
        auto [i0,j0,off]=blocks[k];
        int ni=std::min(n-i0,tile),nj=std::min(n-j0,tile);
        for (int i=0;i<ni;++i) {
            for (int j=0;j<nj;++j) {
                double av,bv;
                coefficients<D,Periodic>(x+(i+i0)*M,x+(j+j0)*M,table,av,bv);
                size_t index=off+i*nj+j;
                a[index]=av;
                if (n<=32768)
                    static_cast<float*>(b)[index]=bv;
                else {
                    // Encode B/A over its known positive range only on the largest grid.
                    double ratio=Periodic ? bv/av*460000. : bv/av*13000.;
                    static_cast<uint16_t*>(b)[index]=std::clamp(ratio+.5,0.,65535.);
                }
            }
        }
    }
}

#endif

inline void combine(int n,int threads,const double* partial,double* output) {
    #pragma omp parallel for num_threads(threads)
    for (int i=0;i<n;++i) {
        double sum=0.;
        for (int t=0;t<threads;++t) sum+=partial[size_t(t)*n+i];
        output[i]=sum;
    }
}

#ifdef __AVX512F__
// The inner iteration works on the stored coefficients. Each 16-lane
// vector covers a run of adjacent target points in one coordinate.
template<int D,bool Periodic>
static void product(int n,int threads,const float* x,const float* a,
                    const void* b,const float* v,double* output) {
    const int stride=(n+15)/16*16+144;
    auto blocks=tiles(n);
    std::vector<double> partial(size_t(n)*D*threads,0.);
    #pragma omp parallel num_threads(threads)
    {
        double* out=partial.data()+size_t(n)*D*omp_get_thread_num();
        alignas(64) float dest[D][tile+16];
        #pragma omp for schedule(static)
        for (size_t k=0;k<blocks.size();++k) {
            auto [i0,j0,off]=blocks[k];
            int ni=std::min(tile,n-i0),nj=std::min(tile,n-j0);
            for (int l=0;l<D;++l) std::fill(dest[l],dest[l]+tile,0.f);
            for (int i=i0;i<i0+ni;++i) {
                __m512 acc[D]={};
                for (int j=j0;j<j0+nj;j+=16) {
                    size_t index=off+size_t(i-i0)*nj+j-j0;
                    __mmask16 mask=(1u<<std::min(16,j0+nj-j))-1;
                    __m512 av=_mm512_maskz_loadu_ps(mask,a+index);
                    __m512 bv;
                    if (n<=32768)
                        bv=_mm512_maskz_loadu_ps(mask,static_cast<const float*>(b)+index);
                    else {
                        __m256i ratio=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                            static_cast<const uint16_t*>(b)+index));
                        bv=_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(ratio))*av*
                            _mm512_set1_ps(Periodic ? 1.f/460000 : 1.f/13000);
                    }
                    __m512 prod_i={},prod_j={};
                    __m512 delta[D],diag[D];
                    #pragma GCC unroll 16
                    for (int l=0;l<D;++l) {
                        __m512 xi=_mm512_set1_ps(x[l*stride+i]);
                        __m512 xj=_mm512_loadu_ps(x+l*stride+j);
                        if constexpr (Periodic) {
                            __m512 ci=_mm512_set1_ps(x[(l+D)*stride+i]);
                            __m512 cj=_mm512_loadu_ps(x+(l+D)*stride+j);
                            delta[l]=xi*cj-ci*xj;
                            diag[l]=(xi*xj+ci*cj)*av;
                        } else {
                            delta[l]=xi-xj;
                            diag[l]=av;
                        }
                        prod_i+=delta[l]*_mm512_set1_ps(v[l*stride+i]);
                        prod_j+=delta[l]*_mm512_loadu_ps(v+l*stride+j);
                    }
                    prod_i*=bv;
                    prod_j*=bv;
                    #pragma GCC unroll 16
                    for (int l=0;l<D;++l) {
                        acc[l]+=diag[l]*_mm512_loadu_ps(v+l*stride+j)-prod_j*delta[l];
                        if (i0!=j0) {
                            float* dst=dest[l]+j-j0;
                            __m512 previous=_mm512_load_ps(dst);
                            previous+=diag[l]*_mm512_set1_ps(v[l*stride+i])-prod_i*delta[l];
                            _mm512_store_ps(dst,previous);
                        }
                    }
                }
                for (int l=0;l<D;++l) out[i*D+l]+=_mm512_reduce_add_ps(acc[l]);
            }
            if (i0!=j0)
                for (int l=0;l<D;++l)
                    for (int j=0;j<nj;++j) out[(j+j0)*D+l]+=dest[l][j];
        }
    }
    combine(n*D,threads,partial.data(),output);
}

#endif

// Recompute a full symmetric residual or a rectangular prediction in double precision.
template<int D,bool Periodic>
static void evaluate(int n,int m,int threads,const double* x,const double* y,
                     const double* table,const double* v,double* output) {
    constexpr int M=Periodic ? 2*D : D;
    bool symmetric=x==y;
    std::vector<Tile> blocks;
    for (int i=0;i<n;i+=tile)
        for (int j=symmetric ? i : 0;j<m;j+=tile)
            blocks.push_back({i,j,0});
    std::vector<double> partial(size_t(n)*D*threads,0.);
    #pragma omp parallel num_threads(threads)
    {
        double* out=partial.data()+size_t(n)*D*omp_get_thread_num();
        #pragma omp for schedule(static)
        for (size_t k=0;k<blocks.size();++k) {
            auto [i0,j0,offset]=blocks[k];
            for (int i=i0;i<std::min(n,i0+tile);++i) {
                double acc[D]={};
                const double* left=x+i*M;
                for (int j=(symmetric && i0==j0 ? i : j0);j<std::min(m,j0+tile);++j) {
                    const double* right=y+j*M;
                    double av,bv;
                    coefficients<D,Periodic>(left,right,table,av,bv);
                    double delta[D],diag[D],s1=0.,s2=0.;
                    for (int l=0;l<D;++l) {
                        if constexpr (Periodic) {
                            delta[l]=left[l]*right[l+D]-left[l+D]*right[l];
                            diag[l]=av*(left[l]*right[l]+left[l+D]*right[l+D]);
                        } else {
                            delta[l]=left[l]-right[l];
                            diag[l]=av;
                        }
                        s1+=delta[l]*v[j*D+l];
                        if (symmetric) s2+=delta[l]*v[i*D+l];
                    }
                    #pragma omp simd
                    for (int l=0;l<D;++l) acc[l]+=diag[l]*v[j*D+l]-bv*s1*delta[l];
                    if (symmetric && i!=j) {
                        #pragma omp simd
                        for (int l=0;l<D;++l)
                            out[j*D+l]+=diag[l]*v[i*D+l]-bv*s2*delta[l];
                    }
                }
                for (int l=0;l<D;++l) out[i*D+l]+=acc[l];
            }
        }
    }
    combine(n*D,threads,partial.data(),output);
}

#define DISPATCH(D,F,...) case D: if (periodic) F<D,true>(__VA_ARGS__); \
                                 else F<D,false>(__VA_ARGS__); break;
#define APPLY(F,...) switch(d) { DISPATCH(2,F,__VA_ARGS__) DISPATCH(4,F,__VA_ARGS__) \
        DISPATCH(8,F,__VA_ARGS__) DISPATCH(12,F,__VA_ARGS__) DISPATCH(16,F,__VA_ARGS__) }

#ifdef __AVX512F__
extern "C" void build(int n,int d,int periodic,int threads,const double* x,
                      const double* table,float* a,void* b) {
    APPLY(prepare,n,threads,x,table,a,b)
}
extern "C" void multiply(int n,int d,int periodic,int threads,const float* x,
                         const float* a,const void* b,const float* v,double* output) {
    APPLY(product,n,threads,x,a,b,v,output)
}
#endif

extern "C" void apply(int n,int d,int periodic,int threads,int m,const double* x,
                      const double* y,const double* table,const double* v,double* output) {
    APPLY(evaluate,n,m,threads,x,y,table,v,output)
}
