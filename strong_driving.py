import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss

# Dimensionless variables a=delta lambda/lambda_0, b=tau/tau_R.
# Integrate the triangle 0<u<s<1 via u=s*x.
nodes, weights = leggauss(180)
s = ((nodes+1)/2)[:, None]
x = ((nodes+1)/2)[None, :]
u = s*x
w = (weights[:, None]*weights[None, :]/4)*s
gap = s-u
diff = (s*s-u*u)/2
bs = np.geomspace(.01, 100, 160)
orders = (2, 4, 8, 16, 32)
amps = (.5, .9, 2., 5.)

def compute(a, b):
    # Exact positive lag representation, avoiding W-Delta F cancellation.
    pref = .5*a*a*w/(1+a*u)**2
    exact = np.sum(pref*np.exp(-b*(gap+a*diff)))
    # Average-work Taylor coefficients from the variance recursion.
    # v_n=(-1)^n b^n/(n-1)! integral u*diff^(n-1)*exp(-b*(s-u)) du.
    partial = { }
    dyn = a/2
    free = a/2
    term = -a*b*u*np.exp(-b*gap)*w
    for n in range(1, max(orders)):
        m = n+1
        dyn += a/2*np.sum(term)
        free += (-1)**(m-1)*a**m/(2*m)
        if m in orders:
            partial[m] = dyn-free
        term *= -a*b*diff/n
    # Alternative expansion of the exact lag kernel about midpoint stiffness.
    # Expand only the history-dependent exponential, retaining equilibrium lag.
    base = pref*np.exp(-b*(1+a/2)*gap)
    z = -b*a*(diff-gap/2)
    term = base.copy()
    total = np.sum(term)
    centered = {}
    for k in range(1, 33):
        term *= z/k
        total += np.sum(term)
        if k in (2, 4, 8, 16, 32):
            centered[k] = total
    return exact, partial, centered

fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
fig2, axes2 = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
colors = plt.cm.viridis(np.linspace(.15,.85,len(orders)))
rows=[]
for a, ax, ax2 in zip(amps, axes.flat, axes2.flat):
    results=[compute(a,b) for b in bs]
    exact=np.array([r[0] for r in results])
    ax.plot(bs,exact,'k',lw=2.3,label='Exact',zorder=10)
    ax2.plot(bs,exact,'k',lw=2.3,label='Exact',zorder=10)
    for m,c in zip(orders,colors):
        p=np.array([r[1][m] for r in results]); q=np.array([r[2][m] for r in results])
        ax.plot(bs,p,color=c,lw=1.4,label=f'Order {m}')
        ax2.plot(bs,q,color=c,lw=1.4,ls='--',label=f'Order {m}')
    for axis in (ax,ax2):
        axis.set_xscale('log'); axis.set_title(rf'$\delta\lambda/\lambda_0={a:g}$')
        axis.set_xlabel(r'$\tau/\tau_R$'); axis.set_ylabel(r'$\beta W_{\rm irr}$')
        axis.grid(alpha=.2,which='both')
    ax.set_yscale('symlog',linthresh=1e-4)
    ax2.set_yscale('log')
    for b,r in zip(bs,results):
        rows.append([a,b,r[0],*[r[1][m] for m in orders],*[r[2][m] for m in orders]])
    print('a=',a,'centered max relative error order 32=',max(abs(r[2][32]/r[0]-1) for r in results))
axes.flat[0].legend(fontsize=8,ncol=2)
axes2.flat[0].legend(fontsize=8,ncol=2)
fig.savefig('strong_driving_taylor.png',dpi=220)
fig2.savefig('strong_driving_centered.png',dpi=220)
np.savetxt('strong_driving.csv',rows,delimiter=',',header='a,b,exact,'+','.join(f'taylor_{m}' for m in orders)+','+','.join(f'centered_{m}' for m in orders),comments='')
