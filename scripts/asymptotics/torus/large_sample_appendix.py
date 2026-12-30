"""Two focused report pages for the extended 16-dimensional torus experiment."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter
import numpy as np

import sweep_plot

ROOT=Path(__file__).resolve().parent
DIAG=ROOT/"projection_diagnosis"
SIZES=np.array([64,128,256,512,1024,2048,4096,8192,16384,25000,32768,50000])
REF=-18/52


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def summarize():
    old=read(ROOT/"dimension_sweep"/"projection_trials.csv")
    new=read(DIAG/"large_sample_trials.csv")
    obs={}
    for row in old+new+read(DIAG/"through_50k_trials.csv"):
        n,d,rep=(int(row[k]) for k in ("n","d","replicate"))
        if d!=16 or rep>=8: continue
        key=n,rep
        if key in obs:
            raise ValueError(f"Duplicate sample-size and replicate combination: {key}")
        obs[key]=float(row["rkhs_l2_error"])
    if set(obs)!={(n,rep) for n in SIZES for rep in range(8)}:
        raise ValueError("The focused comparison requires eight replicates at every size.")
    errors=np.array([[obs[n,r] for r in range(8)] for n in SIZES])
    if not np.all(np.isfinite(errors)&(errors>0)):
        raise ValueError("Errors must be positive and finite.")
    median=np.median(errors,axis=1)
    rng=np.random.default_rng(18052)
    boot=np.array([np.median(rng.choice(x,(4000,len(x))),axis=1) for x in errors])
    log_n=np.log(SIZES)
    local=np.diff(np.log(median))/np.diff(log_n)
    local_boot=np.diff(np.log(boot),axis=0)/np.diff(log_n)[:,None]
    tail_slope=float(np.polyfit(log_n[-4:],np.log(median[-4:]),1)[0])
    tail_ci=np.quantile(np.polyfit(log_n[-4:],np.log(boot[-4:]),1)[0],[.025,.975])
    doubling=np.log2(median[-1]/median[-3])
    doubling_ci=np.quantile(np.log2(boot[-1]/boot[-3]),[.025,.975])
    return (median,np.quantile(boot,[.025,.975],axis=1),
            local,np.quantile(local_boot,[.025,.975],axis=1),tail_slope,tail_ci,doubling,doubling_ci)


def plot(median,limits,local,local_ci,path):
    fig, axes=plt.subplots(1,2,figsize=(7.12,3.42))
    fig.subplots_adjust(left=.089,right=.982,bottom=.29,top=.87,wspace=.32)
    green,red=sweep_plot.GREEN,sweep_plot.RED
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlim(43,70000)
        major=[64,256,1024,4096,16384,50000]
        ax.set_xticks(major,labels=['64','256','1,024','4,096','16,384','50,000'],fontsize=7)
        ax.xaxis.set_minor_locator(FixedLocator(np.setdiff1d(SIZES,major)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(which='major',color='#c7c7c7',lw=.55)
        ax.grid(which='minor',color='#dedede',lw=.42,ls=':')
        ax.set_axisbelow(True)
    left,right=axes
    left.set_yscale('log')
    sweep_plot.draw_medians(left,SIZES,median,limits[0],limits[1])
    guide=median[-4]*(SIZES[-4:]/SIZES[-4])**REF
    left.plot(SIZES[-4:],guide,'--',color=red,lw=1.4)
    left.set_yticks([.16,.20,.25,.30,.35,.40],labels=['0.16','0.20','0.25','0.30','0.35','0.40'])
    left.yaxis.set_minor_formatter(NullFormatter())
    left.set_ylim(.155,.405)
    left.set(title='Median projection error',xlabel='Source sample size $n$',ylabel=r'$L^2(\nu)$ error')
    right.fill_between(SIZES[1:],local_ci[0],local_ci[1],color=green,alpha=.17,linewidth=0)
    right.errorbar(SIZES[1:],local,yerr=(local-local_ci[0],local_ci[1]-local),
                   fmt='o-',mfc='white',ms=3.6,color=green,lw=1,capsize=2)
    right.axhline(REF,color=red,ls='--',lw=1.3)
    right.axhline(0,color='#686868',lw=.6)
    right.set(title='Slope between adjacent sizes',xlabel='Larger sample size',ylabel='Log--log slope')
    right.set_yticks([-.35,-.25,-.15,-.05,.05])
    fig.text(.52,.077,r'Green markers show medians or slopes of medians. Error bars show pointwise 95\% bootstrap intervals.',
             ha='center',fontsize=8)
    fig.text(.52,.025,r'Red dashes use the theoretical exponent $-18/52$. The error reference starts at the median for $n=16{,}384$.',
             ha='center',fontsize=8)
    fig.savefig(path,backend='pgf')
    plt.close(fig)


def appendix_pages(tmp):
    median,ci,local,local_ci,slope,slope_ci,doubling,doubling_ci=summarize()
    plot(median,ci,local,local_ci,tmp/"extended_torus.pdf")
    intro=r"""\newpage
\pdfbookmark[0]{Larger samples on the 16-dimensional torus}{largersample}
{\LARGE Larger samples on $\mathbb T^{16}$}\par\vspace{5pt}
We extended the standalone projection experiment with the original kernel, length scale $0.5$,
ridge $\lambda_n=0.1n^{-36/52}$, input $g+0.8Jg$, and 4,096-point integration rule.
This comparison uses eight independent trials per size, including the first eight archived
replicates at each earlier size.\par\vspace{6pt}
\includegraphics[width=\linewidth]{extended_torus.pdf}\par\vspace{6pt}
{\large Projection error from 16,384 to 50,000 samples}\par\vspace{4pt}
\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}ccc@{}}\toprule
Source sample size & Median error & 95\% bootstrap interval & Anchored reference\\\midrule
"""
    lines=[]
    for i in range(-4,0):
        guide=median[-4]*(SIZES[i]/SIZES[-4])**REF
        lines.append(f"{SIZES[i]:,} & {median[i]:.4f} & $[{ci[0,i]:.4f}, {ci[1,i]:.4f}]$ & {guide:.4f}"+r"\\")
    earlier=(SIZES>=4096)&(SIZES<=16384)
    earlier_slope=np.polyfit(np.log(SIZES[earlier]),np.log(median[earlier]),1)[0]
    if doubling_ci[0] > REF:
        comparison=r"The observed decline on the last doubling remains slower than the reference exponent $-18/52$."
    elif doubling_ci[1] < REF:
        comparison=r"The observed decline on the last doubling is faster than the reference exponent $-18/52$."
    else:
        comparison=r"The bootstrap interval for the last doubling includes the reference exponent $-18/52$."
    end=(r"\bottomrule\end{tabular*}\par\vspace{8pt}" +
         f"The fitted slope across these four sizes is ${slope:.3f}$ "
         +r"(95\% interval "
         +f"$[{slope_ci[0]:.3f}, {slope_ci[1]:.3f}]$). "
         +f"From 25,000 to 50,000 samples the median error falls by {100*(1-median[-1]/median[-3]):.1f}"
         +r"\%, compared with " +f"{100*(1-2**REF):.1f}"+r"\% for $n^{-18/52}$. "
         +f"The observed slope on that doubling is ${doubling:.3f}$ "
         +f"($[{doubling_ci[0]:.3f}, {doubling_ci[1]:.3f}]$). "
         +r"The reference uses the observed 16,384-sample median as its intercept.\par\vspace{7pt}"
         +f"From 4,096 to 16,384 samples the slope was ${earlier_slope:.3f}$. "
         +f"From 32,768 to 50,000 it was ${local[-1]:.3f}$ "
         +r"with a 95\% interval from "+f"${local_ci[0,-1]:.3f}$ to ${local_ci[1,-1]:.3f}$. "
         +comparison+r"\par\vspace{7pt}"
         +r"All fits use every training point as a kernel center. At the checked relative residual tolerance of $2\times10^{-8}$, solving the equations exactly could change any reported error by at most $5.1\times10^{-6}$. "
         +r"Intervals use 4,000 bootstrap resamples drawn independently within each size and condition on the common integration rule.")
    return [intro+"\n".join(lines)+"\n"+end, proof_page()]


def proof_page():
    proof=r"""\newpage
\pdfbookmark[0]{The covariance step in the rate proof}{rateproof}
{\LARGE Checking the rate proof on this kernel}\par\vspace{7pt}
The theorem is an asymptotic upper bound at fixed dimension. Its proof first controls
the difference between the empirical and population gradient covariance operators, $C_n$ and $C$,
after regularization. The event it uses is
\[
 \|E_n\|_{\mathrm{op}}\leq\tfrac12,\qquad
 E_n=(C+\lambda I)^{-1/2}(C_n-C)(C+\lambda I)^{-1/2}.
\]
For the original seven sample sizes this event is impossible for every realization of the training data.
The table checks it using the spectrum of the actual periodic Mat\'ern kernel.\par\vspace{7pt}
\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}rrrr@{}}\toprule
$n$ & Effective dimension $D_1$ & $D_2$ & Lower bound on $\|E_n\|$ & Upper bound on event probability\\\midrule
"""
    spectra={int(r["n"]):r for r in read(DIAG/"population_dimensions.csv") if r['d']=='16'}
    bounds={int(r["n"]):r for r in read(DIAG/"proof_event_enclosures.csv")}
    proof_rows=[]
    for n in (64,4096,8192,16384,25000,32768,50000):
        r,b=spectra[n],bounds[n]
        lower=float(b['uniform_design_norm_lower'])
        bound=float(b['proof_event_probability_upper'])
        if lower>.5:
            probability='0'
        elif bound<1:
            probability=f"${np.ceil(bound*100_000)/1000:.3f}"+r"\%$"
        else:
            probability='100'+r'\%'
        lower=max(0.,lower)
        # Round the lower bound downward.
        proof_rows.append(f"{n:,} & {float(r['dimension']):,.0f} & {float(r['dimension2']):,.0f} & "
                          +f"{np.floor(lower*1000)/1000:.3f} & {probability}"+r"\\")
    tail=r"""\bottomrule\end{tabular*}\par\vspace{9pt}
For gradient covariance eigenvalues $\eta_m$ at Fourier frequencies $m\ne0$, let
$w_m=\eta_m/(\eta_m+\lambda)$, $D_1=\sum_m w_m$ and $D_2=\sum_m w_m^2$.
On the uniform torus the pointwise and integrated effective dimensions in the manuscript both equal $D_1$.
Translation and coordinate symmetry give every observed point the same gradient leverage.
Testing $E_n$ in a normalized derivative direction anchored at any training point yields
\[
 \|E_n\|_{\rm op}\ \geq\ D_1/(dn)-D_2/D_1 .
\]
At $n=4{,}096$ a conservative numerical enclosure still puts the right side above $0.513$, exceeding the proof's threshold.
At larger sizes we test $E_n$ on a fixed first Fourier mode and bound the variance of its squared norm. This bounds the event probability below $0.833\%$ through 32,768 samples. At 50,000 this test gives only the trivial upper bound of one.\par\vspace{9pt}
{\large What this says about the slope}\par\vspace{4pt}
Even the first stochastic term in the proof, which applies the population regularized inverse to the empirical rotation labels,
has root-mean-square size $0.8\sqrt{D_2/(16n)}$ on this benchmark.
On the last doubling, from 25,000 to 50,000, $D_2$ grows from 38,625 to 54,885.
The rotation term consequently falls from $0.2486$ to $0.2095$, a slope of $-0.247$. Under the asymptotic power $D_2\propto n^{16/52}$ its slope would be $-0.346$. The kernel spectrum accounts for part of the finite-sample gap even when using the population inverse.\par\vspace{6pt}
At the original seven sizes, the population-inverse RMS slope is $-0.206$. In six rotation-only trials the ratio of empirical to population-inverse RMS rises from $0.353$ to $0.800$, contributing $+0.202$ to the log slope. The fitted rotation-only RMS slope is therefore $-0.004$. This quantifies the additional effect of estimating the inverse on that earlier range. Neither calculation determines the sample size at which the full estimator will attain the asymptotic exponent.
"""
    return proof+"\n".join(proof_rows)+"\n"+tail
