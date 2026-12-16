"""
bift: P(r) by Bayesian indirect Fourier transform (Hansen 2000), in pure Python + numba.

Adapted from BioXTAS RAW (J. B. Hopkins and the RAW developers, GNU GPL v3):
https://github.com/jbhopkins/bioxtasraw

Moved from Sexier v7.2 without any change to the formulas. Entry points:
- doBift(): finds the best Dmax and alpha, or the best alpha only if fixed_dmax is given
- dmax_profile(): evidence around the best Dmax, to see how well the data define it
- is_prepared() and prepare(): numba compiles the calculation at its first use (about 10 s,
  once, then kept in its cache)
Set abort_check (a threading.Event) to stop a running calculation.
"""
import os
import threading

import numpy as np
import scipy.interpolate
import scipy.optimize
from numba import jit
from scipy.integrate import trapezoid


class BiftAborted(Exception):
    """The calculation was stopped with abort_check."""


@jit(nopython=True, cache=True)
def createTransMatrix(q, r):
    """
    Matrix such that when you take T dot P(r) you get I(q),
    The A_ij matrix in equation (2) of Hansen 2000.
    """
    T = np.outer(q, r)
    T = 4*np.pi*(r[1]-r[0])*np.where(T==0, 1, np.sin(T)/T)
    return T

@jit(nopython=True, cache=True)
def distDistribution_Sphere(i0_meas, N, dmax):
    """Creates the initial P(r) function for the prior as a sphere."""
    r = np.linspace(0, dmax, N+1)
    p = r**2 * (1 - 1.5*(r/dmax) + 0.5*(r/dmax)**3)
    p = p * i0_meas/(4*np.pi*dmax**3/24.)
    return p, r

@jit(nopython=True, cache=True)
def makePriorDistribution(i0, N, dmax, dist_type='sphere'):
    if dist_type == 'sphere':
        p, r = distDistribution_Sphere(i0, N, dmax)
    else:
        r = np.linspace(0, dmax, N+1)
        p = np.zeros_like(r)
    return p, r

@jit(nopython=True, cache=True)
def bift_inner_loop(f, p, B, alpha, N, sum_dia):
    ite, maxit, minit, xprec, dotsp, omega = 0, 2000, 100, 0.999, 0, 0.5
    sigma = np.zeros_like(p)
    while ite < maxit and not (ite > minit and dotsp > xprec):
        ite += 1
        sigma[1:-1] = np.abs(p[1:-1]+1e-10)
        p_neg_idx = p[1:-1]<=0
        f_neg_idx = f[1:-1]<=0
        p[1:-1][p_neg_idx] = p[1:-1][p_neg_idx]*-1+1e-10
        f[1:-1][f_neg_idx] = f[1:-1][f_neg_idx]*-1+1e-10
        for k in range(2, N-1): p[k] = (f[k-1] + f[k+1])/2.
        p[1], p[-2] = f[2]/2., p[-3]/2.
        p[0], p[-1] = f[0], f[-1]
        sigma[0] = 10
        for k in range(1, N):
            fsumi = 0
            for j in range(1, N): fsumi += B[k, j]*f[j]
            fsumi -= B[k, k]*f[k]
            fx = (2*alpha*p[k]/sigma[k]+sum_dia[k]-fsumi)/(2*alpha/sigma[k]+B[k,k])
            f[k] = (1-omega)*f[k]+omega*fx
        gradsi = -2*(f[1:-1]-p[1:-1])/sigma[1:-1]
        gradci = 2*(np.sum(B[1:-1,1:-1]*f[1:-1], axis=1)-sum_dia[1:-1])
        wgrads = np.sqrt(np.abs(np.sum(gradsi**2)))
        wgradc = np.sqrt(np.abs(np.sum(gradci**2)))
        if wgrads*wgradc == 0: dotsp = 1
        else: dotsp = np.sum(gradsi*gradci)/(wgrads*wgradc)
    return f, p, sigma, dotsp, xprec

@jit(nopython=True, cache=True, nogil=True)  # nogil keeps the window responsive
def getEvidence(params, q, i, err, N):
    alpha, dmax = params
    alpha = np.exp(alpha)
    err = err**2
    p, r = makePriorDistribution(i[0], N, dmax, 'sphere')
    T = createTransMatrix(q, r)
    p[0] = 0
    f = np.zeros_like(p)
    norm_T = T/err.reshape((err.size, 1))
    sum_dia = np.sum(norm_T*i.reshape((i.size, 1)), axis=0)
    sum_dia[0] = 0
    B = np.dot(T.T, norm_T)
    B[0,:], B[:,0] = 0, 0
    c1 = np.sum(np.sum(T[1:4,1:-1]*p[1:-1], axis=1)/err[1:4])
    c2 = np.sum(i[1:4]/err[1:4])
    p[1:-1] = p[1:-1]*(c2/c1)
    f[1:-1] = p[1:-1]*1.001
    f, p, sigma, dotsp, xprec = bift_inner_loop(f, p, B, alpha, N, sum_dia)
    s = np.sum(-(f[1:-1]-p[1:-1])**2/sigma[1:-1])
    c = np.sum((i[1:-1]-np.sum(T[1:-1,1:-1]*f[1:-1], axis=1))**2/err[1:-1])/(i.size - p.size)
    u = np.sqrt(np.abs(np.outer(f[1:-1], f[1:-1])))*B[1:-1, 1:-1]/alpha
    for j in range(0, u.shape[0]): u[j, j] += 1
    rlogdet = np.log(np.abs(np.linalg.det(u)))
    evidence = -np.log(abs(dmax))+(alpha*s-0.5*c*i.size)-0.5*rlogdet-np.log(abs(alpha))
    if evidence <= 0 and dotsp < xprec: evidence *= 30
    elif dotsp < xprec: evidence /= 30.
    return evidence, c, f, r


def is_prepared():
    """True if the compiled functions are already loaded in this session."""
    return bool(getEvidence.signatures) and bool(makePriorDistribution.signatures)


def prepare():
    """Compiles the functions, or loads them from the cache, with the types used by doBift."""
    q = np.linspace(0.01, 0.3, 30)
    i = np.exp(-(q * 20.0)**2 / 3)
    err = 0.01 * i + 1e-4
    getEvidence((10.0, 50.0), q, i, err, 20)            # called directly
    getEvidence(np.array([10.0, 50.0]), q, i, err, 20)  # called by scipy.optimize
    makePriorDistribution(i[0], 20, 50.0, 'sphere')


def getEvidenceOptimize(params, q, i, err, N, abort_check):
    if abort_check.is_set(): raise BiftAborted()
    evidence, _, _, _ = getEvidence(params, q, i, err, N)
    return -evidence

def calc_bift_errors(opt_params, q, i, err, N, mc_runs=300, abort_check=threading.Event(), single_proc=False, nprocs=0, vary_dmax=True):
    alpha_opt, dmax_opt = opt_params
    mult = 3.0
    ev_array, c_array = np.zeros(mc_runs), np.zeros(mc_runs)
    f_array = np.zeros((mc_runs, N+1)); r_array = np.zeros((mc_runs, N+1))
    max_dmax = dmax_opt+0.1*dmax_opt*0.5*mult
    _, ref_r = makePriorDistribution(i[0], N, max_dmax, 'sphere')
    run_mc = True
    while run_mc:
        alpha_array = alpha_opt+0.1*alpha_opt*(np.random.random(mc_runs)-0.5)*mult
        dmax_array = dmax_opt+0.1*dmax_opt*(np.random.random(mc_runs)-0.5)*mult
        if not vary_dmax: dmax_array[:] = dmax_opt
        alpha_array[0], dmax_array[0] = alpha_opt, dmax_opt
        pts = list(zip(alpha_array, dmax_array))
        results = []
        for params in pts:
            if abort_check.is_set(): raise BiftAborted()
            results.append(getEvidence(params, q, i, err, N))
        for res_idx, res in enumerate(results):
            evidence, c, f, r = res
            dmax = dmax_array[res_idx]
            interp = scipy.interpolate.interp1d(r, f, copy=False)
            f_interp = np.zeros_like(ref_r)
            f_interp[ref_r<dmax] = interp(ref_r[ref_r<dmax])
            ev_array[res_idx], c_array[res_idx] = evidence, c
            f_array[res_idx,:], r_array[res_idx,:] = f_interp, ref_r
        if np.abs(ev_array).max() >= 9e8:
            mult /= 2.
            if mult < 0.001 or (hasattr(abort_check, 'is_set') and abort_check.is_set()): run_mc = False
        else: run_mc = False
    ev_max = ev_array.max()
    prob = np.exp(ev_array - ev_max)**(1./c_array.min()); prob /= prob.sum()
    p_avg = np.sum(f_array*prob[:,None], axis=0)
    err = np.sqrt(np.abs(np.sum((f_array-p_avg)**2*prob[:,None], axis=0)))
    alpha, dmax, c, evidence = np.sum(alpha_array*prob), np.sum(dmax_array*prob), np.sum(c_array*prob), np.sum(ev_array*prob)
    area = trapezoid(f_array, r_array, axis=1)
    area2 = trapezoid(f_array*r_array**2, r_array, axis=1)
    rg_array = np.sqrt(abs(area2/(2.*area))); i0_array = area*4*np.pi
    rg, i0 = np.sum(rg_array*prob), np.sum(i0_array*prob)
    sd_alpha, sd_dmax = np.sqrt(np.sum((alpha_array - alpha)**2*prob)), np.sqrt(np.sum((dmax_array - dmax)**2*prob))
    sd_c, sd_ev = np.sqrt(np.sum((c_array - c)**2*prob)), np.sqrt(np.sum((ev_array - evidence)**2*prob))
    sd_rg, sd_i0 = np.sqrt(np.sum((rg_array - rg)**2*prob)), np.sqrt(np.sum((i0_array - i0)**2*prob))
    return ref_r, p_avg, err, (alpha, sd_alpha), (dmax, sd_dmax), (c, sd_c), (evidence, sd_ev), (rg, sd_rg), (i0, sd_i0)

def make_fit(q, r, pr):
    qr = np.outer(q, r)
    with np.errstate(invalid='ignore'):
        sinc_qr = np.where(qr==0, 1, np.sin(qr)/qr)
    i = 4*np.pi*trapezoid(pr*sinc_qr, r, axis=1)
    return i

def best_alpha(dmax, q, i, err, N, alpha_min, alpha_max, n=0):
    """Best alpha (as a logarithm) for this Dmax and its evidence. n > 0: coarse search first."""
    if n:
        points = np.linspace(alpha_min, alpha_max, n)
        k = int(np.argmax([getEvidence((a, dmax), q, i, err, N)[0] for a in points]))
        alpha_min, alpha_max = points[max(k-1, 0)], points[min(k+1, n-1)]
    res = scipy.optimize.minimize_scalar(
        lambda a: -getEvidence((a, dmax), q, i, err, N)[0],
        bounds=(alpha_min, alpha_max), method='bounded', options={'xatol': 0.05})
    return res.x, -res.fun

def dmax_profile(result, npts, abort_check=threading.Event()):
    """
    Evidence for the Dmax values around the result of doBift, with the best alpha for each.

    Returns a dictionary: dmax, evidence (0 = best), best, sd (standard deviation of Dmax
    weighted by the probability exp(evidence)), low and high: limits of the plausible values,
    where the evidence is less than 2 below the best (95 % for a Gaussian distribution).
    """
    q, i, err, d = result['q'], result['i'], result['err'], result['details']
    N = min(npts, len(q)//2) - 1
    best = d['dmax']
    found = {best: (d['alpha'], d['evidence'])}
    step = 0.04 * best
    while True:
        for direction in (1, -1):
            dmax, alpha, missing = best, d['alpha'], 0
            top = max(e for _, e in found.values())
            while 0.4*best < dmax + direction*step < 3*best:
                if abort_check.is_set(): raise BiftAborted()
                dmax = dmax + direction*step
                # getEvidence multiplies the evidence by 30 when it has not converged: such a
                # value says nothing about Dmax. Try other alphas, or else leave the point out.
                def converged(e): return e > top - 10*abs(top)
                new_alpha, evidence = best_alpha(dmax, q, i, err, N, alpha-1.5, alpha+1.5)
                if not converged(evidence):
                    new_alpha, evidence = best_alpha(dmax, q, i, err, N, alpha-3, alpha+3, 15)
                if not converged(evidence):
                    missing += 1
                    if missing == 8: break
                    continue
                alpha = new_alpha
                found[dmax] = (alpha, evidence)
                top = max(top, evidence)
                if evidence < top - 8: break
        dmaxs = np.array(sorted(found))
        ev = np.array([found[x][1] for x in dmaxs])
        ev -= ev.max()
        # A very well defined Dmax gives a narrow peak: it needs a smaller step
        if np.count_nonzero(ev > -2) >= 5 or step < 0.004*best: break
        step /= 3
        found = {best: (d['alpha'], d['evidence'])}
    p = np.exp(ev)
    p /= p.sum()
    mean = np.sum(p*dmaxs)
    k, last = int(np.argmax(ev)), len(ev) - 1
    a = b = k
    while a > 0 and ev[a] > -2: a -= 1
    while b < last and ev[b] > -2: b += 1
    low = np.interp(-2, ev[a:a+2], dmaxs[a:a+2]) if a < k else dmaxs[k]
    high = np.interp(-2, ev[b-1:b+1][::-1], dmaxs[b-1:b+1][::-1]) if b > k else dmaxs[k]
    return dict(dmax=dmaxs, evidence=ev, best=dmaxs[k], sd=np.sqrt(np.sum(p*(dmaxs-mean)**2)),
                low=float(low), high=float(high))

def doBift(q, i, err, filename, npts, alpha_min, alpha_max, alpha_n, dmax_min, dmax_max, dmax_n, mc_runs, queue=None, abort_check=threading.Event(), single_proc=True, nprocs=0, fixed_dmax=None):
    start_idx = 0
    for j in range(i.size):
        if i[j] == 0 or err[j] == 0: start_idx = j+1
        else: break
    end_idx = i.size
    for j in range(i.size, 0, -1):
        if i[j-1] == 0 or err[j-1] == 0: end_idx = j-1
        else: break
    q, i, err = q[start_idx:end_idx], i[start_idx:end_idx], err[start_idx:end_idx]
    i_zeros, err_zeros = np.argwhere(i==0), np.argwhere(err==0)
    both_zeros = np.intersect1d(i_zeros, err_zeros)
    q, i, err = np.delete(q, both_zeros), np.delete(i, both_zeros), np.delete(err, both_zeros)
    if npts > len(q)//2: npts = len(q)//2
    alpha_min, alpha_max = np.log(alpha_min), np.log(alpha_max)
    alpha_points = np.linspace(alpha_min, alpha_max, alpha_n)
    dmax_points = np.linspace(dmax_min, dmax_max, dmax_n)
    all_posteriors = np.zeros((dmax_points.size, alpha_points.size))
    N = npts - 1
    if abort_check.is_set(): return None
    if fixed_dmax: dmax_points = []
    for d_idx, dmax in enumerate(dmax_points):
        pts = [(alpha, dmax) for alpha in alpha_points]
        results = []
        for params in pts:
            if abort_check.is_set(): return None
            results.append(getEvidence(params, q, i, err, N))
        for res_idx, res in enumerate(results): all_posteriors[d_idx, res_idx] = res[0]
        if queue is not None: queue.put({'update': {'spoint': (d_idx+1)*len(alpha_points), 'tpoint': len(alpha_points)*len(dmax_points)}})
        if abort_check.is_set(): return None
    if queue is not None: queue.put({'update': {'status': 'Running minimization'}})
    if fixed_dmax:
        alpha = best_alpha(fixed_dmax, q, i, err, N, alpha_min, alpha_max, alpha_n)[0]
        opt_res = {'success': True, 'x': (alpha, fixed_dmax)}
    else:
        min_idx = np.unravel_index(np.argmax(all_posteriors, axis=None), all_posteriors.shape)
        min_dmax, min_alpha = dmax_points[min_idx[0]], alpha_points[min_idx[1]]
        opt_res = scipy.optimize.minimize(getEvidenceOptimize, (min_alpha, min_dmax), (q, i, err, N, abort_check), method='Powell')
    if abort_check.is_set(): return None
    if opt_res.get('success'):
        alpha, dmax = opt_res.get('x')
        if dmax > 0:
            evidence, c, f, r = getEvidence((alpha, dmax), q, i, err, N)
            if queue is not None: queue.put({'update': {'status': 'Calculating Monte Carlo errors'}})
            pr = f
            area, area2 = trapezoid(pr, r), trapezoid(np.array(pr)*np.array(r)**2, r)
            rg, i0 = np.sqrt(abs(area2/(2.*area))), area*4*np.pi
            fit, q_extrap = make_fit(q, r, pr), np.concatenate((np.arange(0, q[1]-q[0], q[1]), q))
            fit_extrap = make_fit(q_extrap, r, pr)
            err_calc = calc_bift_errors((alpha, dmax), q, i, err, N, mc_runs, abort_check, single_proc, nprocs, vary_dmax=not fixed_dmax)
            if abort_check.is_set(): return None
            r_err, _, pr_err, a_res, d_res, c_res, ev_res, rg_res, i0_res = err_calc
            interp = scipy.interpolate.interp1d(r_err, pr_err, copy=False)
            err_interp = interp(r)
            results = {'dmax': dmax, 'dmaxer': d_res[1], 'rg': rg, 'rger': rg_res[1], 'i0': i0, 'i0er': i0_res[1], 'chisq': c, 'chisq_er': c_res[1], 'alpha': alpha, 'alpha_er': a_res[1], 'evidence': evidence, 'evidence_er': ev_res[1], 'qmin': q[0], 'qmax': q[-1], 'algorithm': 'BIFT', 'filename': os.path.splitext(filename)[0]+'.ift'}
            final_results = {'pr': pr, 'r': r, 'pr_err': err_interp, 'fit': fit, 'q': q, 'i': i, 'err': err, 'details': results, 'fit_extrap': fit_extrap, 'q_extrap': q_extrap}
            return final_results
    return None
