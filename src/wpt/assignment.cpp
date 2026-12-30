// Capacitated auction for the n to n/2 squared-cost empirical coupling.
// Sparse bids are followed by a full reduced-cost scan to certify the plan.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <limits>
#include <numeric>

using std::vector;
struct Edge {
    int target;
    double cost;
};

struct Slots {
    int low = -1, high = -1;
    double upper = 0;
};

static bool auction(vector<vector<Edge>>& graph, vector<double>& prices,
                    int* matched, double first, double tol) {
    int n=graph.size();
    vector<int> queue(n);
    vector<Slots> slots(n/2);
    for (double eps = first; ; eps = std::max(eps * .18, tol)) {
        queue.resize(n);
        std::iota(queue.begin(),queue.end(),0);
        std::fill(slots.begin(),slots.end(),Slots{});
        long remaining=long(n)*600;
        while (!queue.empty()) {
            if (--remaining==0) return false;
            int i=queue.back();
            queue.pop_back();
            double best=1e30, second=1e30;
            int j=-1;
            for (const auto& e: graph[i]) {
                double v=e.cost+prices[e.target];
                if (v<best) {
                    second=best;
                    best=v;
                    j=e.target;
                } else if (v<second) second=v;
            }
            double bid=prices[j]+(second-best)+eps;
            auto& item=slots[j];
            if (item.low>=0) queue.push_back(item.low);
            if (item.high<0) {
                item.high=i;
                item.upper=bid;
            } else if (bid>item.upper) {
                item.low=item.high;
                prices[j]=item.upper;
                item.upper=bid;
                item.high=i;
            } else {
                item.low=i;
                prices[j]=bid;
            }
        }
        double offset=*std::min_element(prices.begin(),prices.end());
        for (double& p:prices) p-=offset;
        if (eps==tol) break;
    }
    for (int j=0;j<n/2;++j) {
        matched[2*j]=slots[j].low;
        matched[2*j+1]=slots[j].high;
    }
    return true;
}

// Points on the right are stored coordinate-major to vectorize across targets.
static void costs(int m, int d, bool torus, const double* x, const double* y,
                  const double* potential, const double* prices, double* row) {
    for (int j=0;j<m;++j) row[j]=prices[j]-potential[j];
    for (int k=0;k<d;++k) {
        const double* coord=y+k*m;
        if (torus) {
            #pragma omp simd
            for (int j=0;j<m;++j) {
                double t=x[k]-coord[j];
                t-=std::nearbyint(t);
                row[j]+=t*t;
            }
        } else {
            #pragma omp simd
            for (int j=0;j<m;++j) {
                double t=x[k]-coord[j];
                row[j]+=t*t;
            }
        }
    }
}

extern "C" double assign(int n, int d, int torus, const double* x, const double* y,
                         const double* potential, int* matched, int shortlist, int threads) {
    const int m=n/2;
    const double tol=2e-12;
    vector<vector<Edge>> graph(n);
    vector<double> prices(m,0.);
    vector<int> owner(n,-1);
    double first=0;
    for (int pass=0;pass<12;++pass) {
        double max_gap=0, total_gap=0, spread=0;
        #pragma omp parallel num_threads(threads) reduction(max:max_gap) reduction(+:total_gap,spread)
        {
            vector<double> row(m);
            vector<int> indices(m);
            #pragma omp for schedule(dynamic, 32)
            for (int i=0;i<n;++i) {
                costs(m,d,torus,x+i*d,y,potential,prices.data(),row.data());
                double best=*std::min_element(row.begin(),row.end());
                if (pass) {
                    double gap=row[owner[i]]-best;
                    max_gap=std::max(max_gap,gap);
                    total_gap+=gap;
                    if (gap<=tol*1.1) continue;
                }
                int count=std::min(pass ? 12 : shortlist, m);
                int length=std::min(m,512);
                std::iota(indices.begin(),indices.begin()+length,0);
                auto less=[&](int a,int b){return row[a]<row[b];};
                std::nth_element(indices.begin(),indices.begin()+count-1,indices.begin()+length,less);
                double cutoff=row[indices[count-1]];
                int retained=count;
                for (int j=length;j<m;++j) {
                    if (row[j]<cutoff) indices[retained++]=j;
                    if (retained>=count+256) {
                        std::nth_element(indices.begin(),indices.begin()+count-1,indices.begin()+retained,less);
                        cutoff=row[indices[count-1]];
                        retained=count;
                    }
                }
                if (retained>count)
                    std::nth_element(indices.begin(),indices.begin()+count-1,indices.begin()+retained,less);
                auto& edges=graph[i];
                if (!pass) edges.reserve(count+6);
                double worst=best;
                for (int k=0;k<count;++k) {
                    int j=indices[k];
                    if (pass && std::any_of(edges.begin(),edges.end(),
                          [j](const Edge& e){return e.target==j;})) continue;
                    edges.push_back({j,row[j]-prices[j]});
                    worst=std::max(worst,row[j]);
                }
                spread+=worst-best;
            }
        }
        if (pass && max_gap<=tol*1.1) return total_gap/n;
        first=pass ? std::max(1e-10,max_gap*.15) : spread/n*.25;
        if (!auction(graph,prices,matched,std::max(first,tol),tol)) return -1.;
        for (int j=0;j<n;++j) owner[matched[j]]=j/2;
    }
    return -2.;
}
