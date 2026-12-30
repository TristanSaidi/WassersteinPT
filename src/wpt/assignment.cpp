// One-to-one quadratic optimal transport for equally weighted samples of size n.
// At n = 65,536 the dense cost matrix alone would take 32 GiB. Instead, run
// the auction on short lists of targets and compute costs in small blocks of rows.
// Check the dual prices against ALL targets (including omitted edges), adding
// candidates and repeating until the full problem meets the gap tolerance.
// matched[j] is the unique source assigned to target j. Costs use Euclidean
// distance or the shortest displacement on the flat unit torus, squared.
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>

using std::vector;
struct Edge {
    int target;
    double cost;
};

static bool auction(vector<vector<Edge>>& graph, vector<double>& prices,
                    int* matched, double first, double tol) {
    int n=graph.size();
    vector<int> queue(n);
    for (double eps = first; ; eps = std::max(eps * .18, tol)) {
        queue.resize(n);
        std::iota(queue.begin(),queue.end(),0);
        std::fill(matched,matched+n,-1);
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
            if (matched[j]>=0) queue.push_back(matched[j]);
            matched[j]=i;
            prices[j]+=(second-best)+eps;
        }
        double offset=*std::min_element(prices.begin(),prices.end());
        for (double& p:prices) p-=offset;
        if (eps==tol) break;
    }
    return true;
}

// Reuse each tile of target coordinates across several source rows so the
// all-pairs certificate does not have to stream the full target set per row.
constexpr int batch = 8;
static void costs(int n, int d, bool torus, int rows, const double* x, const double* y,
                  const double* potential, const double* prices, double* __restrict result) {
    constexpr int tile = 256;
    for (int start=0;start<n;start+=tile) {
        int end=std::min(n,start+tile);
        for (int i=0;i<rows;++i) {
            double* row=result+i*n;
            for (int j=start;j<end;++j) row[j]=prices[j]-potential[j];
            for (int k=0;k<d;++k) {
                const double* coord=y+k*n;
                double xi=x[i*d+k];
                if (torus) {
                    #pragma omp simd
                    for (int j=start;j<end;++j) {
                        double t=xi-coord[j];
                        t-=std::nearbyint(t);
                        row[j]+=t*t;
                    }
                } else {
                    #pragma omp simd
                    for (int j=start;j<end;++j) {
                        double t=xi-coord[j];
                        row[j]+=t*t;
                    }
                }
            }
        }
    }
}

extern "C" double assign_equal(int n, int d, int torus, const double* x, const double* y,
                               const double* potential, int* matched, int shortlist, int threads) {
    const double tol=2e-12;
    vector<vector<Edge>> graph(n);
    vector<double> prices(n,0.);
    vector<int> owner(n,-1);
    double first=0;
    for (int pass=0;pass<12;++pass) {
        double max_gap=0, total_gap=0, spread=0;
        #pragma omp parallel num_threads(threads) reduction(max:max_gap) reduction(+:total_gap,spread)
        {
            vector<double> buffer(batch*n);
            vector<int> indices(n);
            #pragma omp for schedule(dynamic, 4)
            for (int start=0;start<n;start+=batch) {
                int rows=std::min(batch,n-start);
                costs(n,d,torus,rows,x+start*d,y,potential,prices.data(),buffer.data());
                for (int i=start;i<start+rows;++i) {
                    const double* row=buffer.data()+(i-start)*n;
                    double best=*std::min_element(row,row+n);
                    if (pass) {
                        double gap=row[owner[i]]-best;
                        max_gap=std::max(max_gap,gap);
                        total_gap+=gap;
                        if (gap<=tol*1.1) continue;
                    }
                    int count=std::min(pass ? 12 : shortlist, n);
                    int length=std::min(n,512);
                    std::iota(indices.begin(),indices.begin()+length,0);
                    auto less=[&](int a,int b){return row[a]<row[b];};
                    std::nth_element(indices.begin(),indices.begin()+count-1,indices.begin()+length,less);
                    double cutoff=row[indices[count-1]];
                    int retained=count;
                    for (int j=length;j<n;++j) {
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
        }
        if (pass && max_gap<=tol*1.1) return total_gap/n;
        first=pass ? std::max(1e-10,max_gap*.15) : spread/n*.25;
        if (!auction(graph,prices,matched,std::max(first,tol),tol)) return -1.;
        for (int j=0;j<n;++j) owner[matched[j]]=j;
    }
    return -2.;
}
