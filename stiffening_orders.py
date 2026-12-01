"""Reproduce the NRCS stiffening-trap figure and its numerical data.

Requires NumPy, SciPy and Matplotlib. Run from any directory.
The exact curve comes from the variance ODE, not a fitted series.
"""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, quad
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ORDERS = (2, 3, 4, 6, 8)
RTOL, ATOL = 2e-12, 2e-14


def exact_work(eps, r):
    # Integrate h and its accumulated integral in dimensionless time.
    def rhs(s, z):
        h, _ = z
        return [-r * (1 + eps*s)*h + eps/(1 + eps*s)**2, h]
    sol = solve_ivp(rhs, (0, 1), [0., 0.], method='DOP853',
                    rtol=RTOL, atol=ATOL)
    assert sol.success
    return eps * sol.y[1, -1] / 2


def coefficients(r, max_order=8):
    # Return a_m such that beta W = sum_m a_m eps**m, m>=2.
    j = np.arange(1, max_order)
    n = len(j)
    def rhs(s, z):
        h = z[:n]
        prev = np.r_[0., h[:-1]]
        dh = -r*h-r*s*prev + (-1.)**(j-1)*j*s**(j-1)
        return np.r_[dh, h]
    sol = solve_ivp(rhs, (0, 1), np.zeros(2*n), method='DOP853',
                    rtol=RTOL, atol=ATOL)
    assert sol.success
    return sol.y[n:, -1]/2


def validate():
    # Analytic sudden expansion and ordinary LRT coefficient.
    m = np.arange(2, 9)
    np.testing.assert_allclose(coefficients(0), (-1.)**m/(2*m), rtol=1e-10)
    for r in (.1, 1., 10.):
        a = coefficients(r)
        np.testing.assert_allclose(a[0], (r+np.expm1(-r))/(2*r*r), rtol=1e-10)
        # Independent integration of the ordered third-order kernel.
        # beta*lambda0**3 R3, after scaling t by tau.
        val = quad(lambda d: quad(lambda b: -(np.exp(-r*d) + r*d/2 *
            (np.exp(-r*(b+d))+np.exp(-r*d))) * (1-b-d), 0, 1-d,
            epsabs=1e-12)[0], 0, 1, epsabs=1e-12)[0]
        np.testing.assert_allclose(a[1], val, rtol=1e-10)
        # Independent exact double integral, at a large amplitude.
        eps = .8
        q = quad(lambda s: quad(lambda u: np.exp(-r*((s-u)+eps*(s*s-u*u)/2)) /
            (1+eps*u)**2, 0, s, epsabs=1e-12)[0], 0, 1, epsabs=1e-12)[0]
        np.testing.assert_allclose(exact_work(eps,r), eps**2*q/2, rtol=1e-10)


def main():
    validate()
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 11,
                         'axes.titlesize': 11, 'legend.fontsize': 9,
                         'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    eps = np.linspace(.01, .9, 180)
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharex='col',
                             layout='constrained')
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    styles = ['--', '-.', ':', '--', '-.']
    rows = []
    for col, r in enumerate((.1, 1., 10.)):
        exact = np.array([exact_work(e, r) for e in eps])
        a = coefficients(r)
        approximations = []
        axes[0,col].plot(eps, exact, 'k-', lw=2.2, label='Exact')
        for M, color, ls in zip(ORDERS, colors, styles):
            approx = np.sum(a[:M-1,None]*eps[None,:]**np.arange(2,M+1)[:,None], axis=0)
            approximations.append(approx)
            err = np.abs(approx-exact)/exact
            axes[0,col].plot(eps, approx, color=color, ls=ls, lw=1.4, label=f'$M={M}$')
            axes[1,col].semilogy(eps, np.maximum(err,1e-13), color=color, ls=ls, lw=1.4)
        axes[0,col].set_title(fr'$\tau/\tau_R={r:g}$')
        axes[0,col].axhline(0, color='0.65', lw=.6)
        axes[1,col].set_xlabel(r'$\delta\lambda/\lambda_0$')
        axes[1,col].set_ylim(1e-12, 3)
        for ax in axes[:,col]:
            ax.grid(alpha=.17)
            ax.set_xlim(0,.9)
        rows.extend(np.column_stack([np.full_like(eps,r),eps,exact,*approximations]))
        print(f'r={r:g}, coefficients={a}, errors at eps=.5:',
              [float(abs(np.sum(a[:M-1]*.5**np.arange(2,M+1))-exact_work(.5,r))/exact_work(.5,r)) for M in ORDERS])
    axes[0,0].set_ylabel(r'$\beta W_{\mathrm{irr}}$')
    axes[1,0].set_ylabel('Absolute relative error')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=6,frameon=False)
    fig.savefig(OUT/'stiffening_orders.pdf')
    fig.savefig(OUT/'stiffening_orders.png',dpi=220)
    np.savetxt(OUT/'stiffening_orders.csv', np.asarray(rows), delimiter=',',
               header='tau_over_tau_R,epsilon,beta_W_exact,'+','.join(f'beta_W_M{M}' for M in ORDERS), comments='')


if __name__ == '__main__':
    main()
