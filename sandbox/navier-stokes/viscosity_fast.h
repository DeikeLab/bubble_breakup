/**
# Fast implicit viscous solver

Drop-in replacement of [viscosity.h](/src/viscosity.h) (same interface: `viscosity()`,
`viscosity_explicit()`, `struct Viscosity`) built on [poisson_fast.h](poisson_fast.h):

* **One operator definition.** As suggested in the "Possible improvements" of
  [viscosity.h](/src/viscosity.h#possible-improvements), `relax_viscosity()` and
  `residual_viscosity()` are no longer written separately: both are derived by the generic
  machinery of [poisson_fast.h](poisson_fast.h#one-definition-for-residual-and-relaxation)
  from the face coefficients and explicit (cross-derivative) parts of the viscous fluxes, given
  once below. The same machinery gives the Poisson--Helmholtz operator.

* **Self-tuning solver.** The solve uses the self-tuning `mg_solve()` of
  [poisson_fast.h](poisson_fast.h): only the tolerance is prescribed.

* **Coarse grids for large density ratios.** The operator multiplies the fluxes by $\Delta t/\rho$.
  Stock restricts $\rho$ arithmetically, so a coarse cell half water, half air gets
  $\rho \approx 500$: the heavy phase dominates and the coarse correction ignores the stiff
  light-phase part ($\Delta t\,\mu/\rho$ underestimated ~250 times in that cell). Here the coarse
  levels average the coefficient $1/\rho$, i.e. use the harmonic mean of $\rho$ as the operator
  stores it (axisymmetric: $c_m\rho_f$, which also speeds up the coarse correction near the
  axis); a coarse cell with a child $\rho \le 0$ gets the stock average. The fine-grid
  discretisation is unchanged (convergence to the same tolerance).
  `VISC_HARMONIC=0` in the environment restores the stock restriction.

* **Better initial guess.** The solve starts from
  $\mathbf{u}^* + (\Delta t^n/\Delta t^{n-1})\,\delta\mathbf{u}^{n-1}$, the predicted velocity
  plus the viscous increment of the previous time step (stored in a non-dumped field) scaled
  with the time step (the increment is $\approx \Delta t\,\nu\nabla^2\mathbf{u}$). Its field is
  allocated only where the solves need more than one cycle above the minimum; it is then used
  only while it lowers the solver work (cycles weighted by their cost, BiCGStab included,
  guess passes included), see `viscosity()`. `VISC_GUESS=0` (never) or `1` (always)
  in the environment overrides the decision, `VISC_GSCALE=0` drops the time-step scaling. Not with an infinite tolerance (`TOLERANCE = HUGE`:
  a fixed number of cycles, whose result depends on the starting point), where the solve
  starts from $\mathbf{u}^*$ as in stock.

* **Learned over-relaxation.** The relaxation of the viscous solve is over- or under-relaxed with
  two weights learned online for each solve type: one in the bulk, one in cells where opposite
  face coefficients jump (interfaces, coarse/fine boundaries), see
  [poisson_fast.h](poisson_fast.h). Weights move only when paired probe blocks show a lower
  convergence factor per unit of work. `MG_OMEGA=1` in the environment switches it off.

* **Fused residual.** On trees the residual computes the face fluxes one face field at a
  time for all components together (same additions in the same order as stock: identical
  numbers, fewer passes). `VISC_FAST_RESIDUAL=0` uses the stock per-component loops.

* **Density-aware smoother classification** (`VISC_RHOCLASS=1`, off by default): cells next to
  a jump of $\rho$ also get the jump-cell weight.

The environment switches (with `MG_AUTO=0` of [poisson_fast.h](poisson_fast.h)) isolate each
ingredient, e.g. for ablation studies. */

#include "poisson_fast.h"

static int viscosity_harmonic = 1, viscosity_guessopt = -1, viscosity_gscale = 1,
  viscosity_fastres = 1, viscosity_rhoclass = 0;

static void viscosity_options (void)
{
  static int init = 0;
  if (!init) {
    char * e;
    if ((e = getenv ("VISC_HARMONIC"))) viscosity_harmonic = atoi (e);
    if ((e = getenv ("VISC_GUESS"))) viscosity_guessopt = atoi (e);
    if ((e = getenv ("VISC_GSCALE"))) viscosity_gscale = atoi (e);
    if ((e = getenv ("VISC_FAST_RESIDUAL"))) viscosity_fastres = atoi (e);
    if ((e = getenv ("VISC_RHOCLASS"))) viscosity_rhoclass = atoi (e);
    init = 1;
  }
}

struct Viscosity {
  face vector mu;
  scalar rho;
  double dt;
};

/**
## Axisymmetry and spherical symmetry

See [viscosity.h](/src/viscosity.h#axisymmetry). */

#if AXI
# define lambda ((coord){1., 1. + dt/rho[]*(mu.x[] + mu.x[1] + \
					    mu.y[] + mu.y[0,1])/2./sq(y), 0})
#elif SPHERISYM
# define lambda ((coord){1. + 2.*dt/rho[]*(mu.x[] + mu.x[1])/sq(x), 0})
#else // !AXI && !SPHERISYM
# define lambda ((coord){1.,1.,1.})
#endif

/**
## The viscous operator, defined once

For the component $u_x$, $\Delta$ times the flux of $2\mu\mathbf{D}$ through a face is
$C\,(\delta u_x + E)$, with $\delta u_x$ the difference of $u_x$ across the face:

* an $x$-face: coefficient $C = 2\mu_x$, no explicit part;
* a $y$-face: $C = \mu_y$, explicit part $E = \Delta\,\partial_x u_y$ (four-point average of
  $u_y$);
* a $z$-face: same as $y$ with $z$.

`o` is the face offset (0: lower face, 1: upper face). In the explicit parts `ua` is the field
used for the corner values: $\mathbf{u}$ itself, except for red/black Gauss--Seidel where it is
a copy (corners have the colour of the relaxed cell). `foreach_dimension()` rotates these
definitions to the other components.

The relaxation and the residual below are derived from these definitions with the macros of
[poisson_fast.h](poisson_fast.h#one-definition-for-residual-and-relaxation), in the order of
[viscosity.h](/src/viscosity.h): the same numbers as stock, and the same cost per sweep.
`VISC_E*` are written without outer parentheses on purpose (`a + E` must expand to `a + b - c`,
Basilisk's order). */

#define VISC_CX(o) (2.*mu.x[o])
#define VISC_CY(o) (mu.y[0,o])
#define VISC_EY(o) (u.y[1,0] + ua.y[1,2*(o)-1])/4. - (u.y[-1,0] + ua.y[-1,2*(o)-1])/4.
#define VISC_CZ(o) (mu.z[0,0,o])
#define VISC_EZ(o) (u.z[1,0,0] + ua.z[1,0,2*(o)-1])/4. - (u.z[-1,0,0] + ua.z[-1,0,2*(o)-1])/4.

/**
## Relaxation (derived) */

static void relax_viscosity (scalar * a, scalar * b, int l, void * data)
{
  struct Viscosity * p = (struct Viscosity *) data;
  MG_OPREP;
  (const) face vector mu = p->mu;
  (const) scalar rho = p->rho;
  double dt = p->dt;
  vector u = vector(a[0]), r = vector(b[0]);

#if JACOBI
  vector w[];
#else
  vector w = u;
#endif

#if GAUSS_SEIDEL || _GPU
  vector ua[];
  foreach_level (l)
    foreach_dimension()
      ua.x[] = u.x[];
  boundary_level ((scalar *){ua}, l);
  for (int parity = 0; parity < 2; parity++)
    foreach_level_or_leaf (l)
#if dimension == 2
      if (level == 0 || ((point.i + parity) % 2) != (point.j % 2))
#elif dimension == 3
      if (level == 0 || ((point.i + point.j + point.k + parity) % 2))
#endif
#else
  vector ua = u;
  foreach_level_or_leaf (l)
#endif
  {
    /* VISC_RHOCLASS=1: cells next to a density jump also get the jump-cell weight (the
       stiffness is dt mu/(rho Delta^2): a jump of rho alone is missed by the face test) */
    bool kr = false;
    if (_ojump && viscosity_rhoclass)
      foreach_dimension()
	kr = kr || rho[1] > MG_CJUMP*rho[] || rho[] > MG_CJUMP*rho[1] ||
	  rho[-1] > MG_CJUMP*rho[] || rho[] > MG_CJUMP*rho[-1];
    foreach_dimension() {
      double n = 0., d = 0.;
      bool k = kr;
      MG_STENCIL0 (n, d, VISC_CX, u.x[1], u.x[-1]);
      MG_CJUMPED (k, VISC_CX);
#if dimension > 1
      MG_STENCIL (n, d, VISC_CY, VISC_EY, (u.x[0,1]), (u.x[0,-1]));
      MG_CJUMPED (k, VISC_CY);
#endif
#if dimension > 2
      MG_STENCIL (n, d, VISC_CZ, VISC_EZ, (u.x[0,0,1]), (u.x[0,0,-1]));
      MG_CJUMPED (k, VISC_CZ);
#endif
      w.x[] = MG_OVER (u.x[], (r.x[]*sq(Delta) + dt/rho[]*n)/
		       (lambda.x*sq(Delta) + dt/rho[]*d), k);
    }
  }

#if JACOBI
  foreach_level_or_leaf (l)
    foreach_dimension()
      u.x[] = (u.x[] + 2.*w.x[])/3.;
#endif

#if TRASH
  vector u1[];
  foreach_level_or_leaf (l)
    foreach_dimension()
      u1.x[] = u.x[];
  trash ({u});
  foreach_level_or_leaf (l)
    foreach_dimension()
      u.x[] = u1.x[];
#endif
}

/**
## Residual (derived) */

static double residual_viscosity (scalar * a, scalar * b, scalar * resl,
				  void * data)
{
  struct Viscosity * p = (struct Viscosity *) data;
  (const) face vector mu = p->mu;
  (const) scalar rho = p->rho;
  double dt = p->dt;
  vector u = vector(a[0]), r = vector(b[0]), res = vector(resl[0]);
  vector ua = u;
  double maxres = 0.;
#if TREE
  /* conservative coarse/fine discretisation (2nd order); boundary conditions applied
     manually, so that all components are treated simultaneously */
  boundary ({u});
  if (res.x.i != r.x.i && viscosity_fastres) {
    /* one face field at a time, for all the components together: the normal fluxes, then the
       tangential ones, the partial divergence kept in res. Same additions in the same order as
       the per-component version below (identical numbers) and the same storage (one face
       vector), with half the passes over the grid in 2D, a third in 3D
       (the factor 1. [*], exact, tells qcc's dimensional analysis that res first holds a
       partial divergence, which has other units than the residual) */
    {
      face vector fn[];                // u.x through x-faces (rotated: u.y through y-faces...)
      foreach_face()
	fn.x[] = MG_FLUX0 (VISC_CX, (u.x[] - u.x[-1]), 0)/Delta;
      foreach()
	foreach_dimension()
	  res.x[] = (fn.x[1] - fn.x[])*(1. [*]);
    }
#if dimension == 2
    {
      face vector ft[];                // u.x through y-faces (rotated: u.y through x-faces)
      foreach_face (y, x)
	ft.y[] = MG_FLUX (VISC_CY, VISC_EY, (u.x[] - u.x[0,-1]), 0)/Delta;
      foreach (reduction(max:maxres))
	foreach_dimension() {
	  double div = res.x[]*(1. [*]) + (ft.y[0,1] - ft.y[]);
	  res.x[] = r.x[] - lambda.x*u.x[] + dt/rho[]*div/Delta;
	  if (fabs (res.x[]) > maxres)
	    maxres = fabs (res.x[]);
	  else if (res.x[] != res.x[])
	    maxres = HUGE;
	}
    }
#elif dimension == 3
    {
      face vector ft[];                // u.x through y-faces (rotated: u.y/z, u.z/x)
      foreach_face (y, z, x)
	ft.y[] = MG_FLUX (VISC_CY, VISC_EY, (u.x[] - u.x[0,-1]), 0)/Delta;
      foreach()
	foreach_dimension()
	  res.x[] += (ft.y[0,1] - ft.y[])*(1. [*]);
    }
    {
      face vector fs[];                // u.x through z-faces (rotated: u.y/x, u.z/y)
      foreach_face (z, x, y)
	fs.z[] = MG_FLUX (VISC_CZ, VISC_EZ, (u.x[] - u.x[0,0,-1]), 0)/Delta;
      foreach (reduction(max:maxres))
	foreach_dimension() {
	  double div = res.x[]*(1. [*]) + (fs.z[0,0,1] - fs.z[]);
	  res.x[] = r.x[] - lambda.x*u.x[] + dt/rho[]*div/Delta;
	  if (fabs (res.x[]) > maxres)
	    maxres = fabs (res.x[]);
	  else if (res.x[] != res.x[])
	    maxres = HUGE;
	}
    }
#else // dimension == 1
    foreach (reduction(max:maxres)) {
      res.x[] = r.x[] - lambda.x*u.x[] + dt/rho[]*(res.x[]*(1. [*]))/Delta;
      if (fabs (res.x[]) > maxres)
	maxres = fabs (res.x[]);
      else if (res.x[] != res.x[])
        maxres = HUGE;
    }
#endif
  }
  else {
    /* stock per-component loops: always when res is b (operator application of the Krylov
       solver: res cannot hold partial sums), else with VISC_FAST_RESIDUAL=0 */
    foreach_dimension() {
      face vector taux[];
      foreach_face(x)
        taux.x[] = MG_FLUX0 (VISC_CX, (u.x[] - u.x[-1]), 0)/Delta;
#if dimension > 1
      foreach_face(y)
	taux.y[] = MG_FLUX (VISC_CY, VISC_EY, (u.x[] - u.x[0,-1]), 0)/Delta;
#endif
#if dimension > 2
      foreach_face(z)
	taux.z[] = MG_FLUX (VISC_CZ, VISC_EZ, (u.x[] - u.x[0,0,-1]), 0)/Delta;
#endif
      foreach (reduction(max:maxres)) {
        double div = 0.;
        foreach_dimension()
	  div += taux.x[1] - taux.x[];
        res.x[] = r.x[] - lambda.x*u.x[] + dt/rho[]*div/Delta;
        if (fabs (res.x[]) > maxres)
	  maxres = fabs (res.x[]);
        else if (res.x[] != res.x[])
          maxres = HUGE;
      }
    }
  }
#else
  /* "naive" discretisation (only 1st order on trees) */
  foreach (reduction(max:maxres))
    foreach_dimension() {
      double div = MG_FLUX0 (VISC_CX, (u.x[1] - u.x[]), 1)
	- MG_FLUX0 (VISC_CX, (u.x[] - u.x[-1]), 0)
#if dimension > 1
	+ MG_FLUX (VISC_CY, VISC_EY, (u.x[0,1] - u.x[]), 1)
	- MG_FLUX (VISC_CY, VISC_EY, (u.x[] - u.x[0,-1]), 0)
#endif
#if dimension > 2
	+ MG_FLUX (VISC_CZ, VISC_EZ, (u.x[0,0,1] - u.x[]), 1)
	- MG_FLUX (VISC_CZ, VISC_EZ, (u.x[] - u.x[0,0,-1]), 0)
#endif
	;
      res.x[] = r.x[] - lambda.x*u.x[] + dt/rho[]*div/sq(Delta);
      if (fabs (res.x[]) > maxres)
	maxres = fabs (res.x[]);
      else if (res.x[] != res.x[])
        maxres = HUGE;
    }
#endif
  return maxres;
}

/* q = L u: the residual with r = 0, negated (bitwise as the Krylov solver's generic
   zero/residual/negate sequence), with the fused passes and without the max reduction */
static void apply_viscosity (scalar * a, scalar * ql, void * data)
{
  struct Viscosity * p = (struct Viscosity *) data;
  (const) face vector mu = p->mu;
  (const) scalar rho = p->rho;
  double dt = p->dt;
  vector u = vector(a[0]), q = vector(ql[0]);
  vector ua = u;
#if TREE
  boundary ({u});
  {
    face vector fn[];
    foreach_face()
      fn.x[] = MG_FLUX0 (VISC_CX, (u.x[] - u.x[-1]), 0)/Delta;
    foreach()
      foreach_dimension()
	q.x[] = (fn.x[1] - fn.x[])*(1. [*]);
  }
#if dimension == 2
  {
    face vector ft[];
    foreach_face (y, x)
      ft.y[] = MG_FLUX (VISC_CY, VISC_EY, (u.x[] - u.x[0,-1]), 0)/Delta;
    foreach()
      foreach_dimension() {
	double div = q.x[]*(1. [*]) + (ft.y[0,1] - ft.y[]);
	q.x[] = - (0. - lambda.x*u.x[] + dt/rho[]*div/Delta);
      }
  }
#elif dimension == 3
  {
    face vector ft[];
    foreach_face (y, z, x)
      ft.y[] = MG_FLUX (VISC_CY, VISC_EY, (u.x[] - u.x[0,-1]), 0)/Delta;
    foreach()
      foreach_dimension()
	q.x[] += (ft.y[0,1] - ft.y[])*(1. [*]);
  }
  {
    face vector fs[];
    foreach_face (z, x, y)
      fs.z[] = MG_FLUX (VISC_CZ, VISC_EZ, (u.x[] - u.x[0,0,-1]), 0)/Delta;
    foreach()
      foreach_dimension() {
	double div = q.x[]*(1. [*]) + (fs.z[0,0,1] - fs.z[]);
	q.x[] = - (0. - lambda.x*u.x[] + dt/rho[]*div/Delta);
      }
  }
#else // dimension == 1
  foreach()
    q.x[] = - (0. - lambda.x*u.x[] + dt/rho[]*(q.x[]*(1. [*]))/Delta);
#endif
#else // !TREE
  foreach()
    foreach_dimension() {
      double div = MG_FLUX0 (VISC_CX, (u.x[1] - u.x[]), 1)
	- MG_FLUX0 (VISC_CX, (u.x[] - u.x[-1]), 0)
#if dimension > 1
	+ MG_FLUX (VISC_CY, VISC_EY, (u.x[0,1] - u.x[]), 1)
	- MG_FLUX (VISC_CY, VISC_EY, (u.x[] - u.x[0,-1]), 0)
#endif
#if dimension > 2
	+ MG_FLUX (VISC_CZ, VISC_EZ, (u.x[0,0,1] - u.x[]), 1)
	- MG_FLUX (VISC_CZ, VISC_EZ, (u.x[] - u.x[0,0,-1]), 0)
#endif
	;
      q.x[] = - (0. - lambda.x*u.x[] + dt/rho[]*div/sq(Delta));
    }
#endif
}

#undef lambda

/**
## User interface

### Implicit treatment

Restriction of $\rho$ to the coarse levels, on a copy (the user's field is not modified). The
operator multiplies the flux divergence by $\Delta t/\rho$ and nothing else ($\rho$ includes the metric:
axisymmetric $\rho = c_m\rho_f$), so the coarse coefficient is the average of $1/\rho$: the harmonic
mean of the stored $\rho$. (In viscosity-embed_fast.h $\rho$ also multiplies the mass term, hence the
volume-weighted mean of $\rho_f$ there.) Children with $\rho \le 0$ would make it meaningless:
such a cell gets the stock average. */

static void restriction_harmonic (Point point, scalar s)
{
  double sum = 0., hs = 0.;
  bool pos = true;
  foreach_child() {
    sum += s[];
    if (s[] > 0.)
      hs += 1./s[];
    else
      pos = false;
  }
  s[] = pos ? (1 << dimension)/hs : sum/(1 << dimension);
}

static vector viscosity_du;      // viscous increment of the previous step (not dumped)
static bool viscosity_du_set = false;

/* The initial guess costs two passes over the grid and saves cycles only when the solves need
   more than the minimum (NITERMIN). Measured on windows of VISC_GW solves. A trial needs the
   mean number of cycles without the guess to exceed the minimum by more than one cycle
   (deterministic: the same on every MPI rank). Its field is allocated only for the first
   trial, which needs two consecutive windows asking for it: the field then stays for the rest
   of the run (Basilisk never shrinks the per-cell storage) and makes every loop over the grid
   slightly slower. The guess is kept if the trial window costs less solver work than the
   window without it, the guess passes included (VISC_GWORK per solve). Work is the work model
   of the solver: each plain V-cycle weighted by its number of relaxations, each BiCGStab cycle
   at its own cost, so changes of solver strategy count. Wall time would include them too, but
   over a window of a few solves its noise (other jobs, memory bandwidth) exceeds the gain and
   the decision flips at random. Work is deterministic: the same on every MPI rank and from run
   to run. The decision (on or off) is kept for VISC_GK windows, then measured again. */
#define VISC_GWORK 1.
#define VISC_GW 16
#define VISC_GK 32
enum { VISC_GMEASURE, VISC_GTRIAL, VISC_GON, VISC_GOFF };
static int viscosity_gstate = VISC_GMEASURE;
static int viscosity_gn = 0;           // solves in the current window or period
static double viscosity_gsum = 0.;     // cycles in the current window
static double viscosity_gt = 0.;       // solver work in the current window
static double viscosity_gt0 = 0.;      // the same without the guess (last window)
static double viscosity_dtprev = 0.;   // time step of the stored increment (0: no valid one)
static int viscosity_ufield = -1;      // the velocity field the increment belongs to
static bool viscosity_gwant = false;   // first window asking for the first trial

/* a new run() in the same program, or a restart: no previous increment */
event viscosity_du_reset (i = 0) {
  viscosity_gstate = VISC_GMEASURE, viscosity_gn = 0, viscosity_gsum = 0.;
  viscosity_gt = 0., viscosity_gwant = false, viscosity_dtprev = 0.;
  viscosity_ufield = -1;
}

/* the state after a solve that took n cycles and work t (guess passes included) */
static void viscosity_gupdate (int n, double t)
{
  int st = viscosity_gstate;
  viscosity_gn++;
  if (st == VISC_GMEASURE || st == VISC_GTRIAL) {
    viscosity_gsum += n, viscosity_gt += t;
    if (viscosity_gn == VISC_GW) {
      double m = viscosity_gsum/VISC_GW, tw = viscosity_gt;
      if (st == VISC_GMEASURE) {
	bool pays = m > NITERMIN + 1.;
	/* the first trial allocates the field for the rest of the run: it needs two
	   consecutive windows that ask for it */
	if (pays && !viscosity_du_set && !viscosity_gwant)
	  viscosity_gwant = true;               // one more window without the guess
	else {
	  viscosity_gt0 = tw, viscosity_gwant = false;
	  st = pays ? VISC_GTRIAL : VISC_GOFF;
	}
      }
      else
	st = tw < viscosity_gt0 ? VISC_GON : VISC_GOFF;
      viscosity_gn = 0, viscosity_gsum = 0., viscosity_gt = 0.;
    }
  }
  else if (viscosity_gn == VISC_GK*VISC_GW)
    st = VISC_GMEASURE, viscosity_gn = 0, viscosity_gsum = 0., viscosity_gt = 0.;
  viscosity_gstate = st;
}

static void viscosity_du_alloc (void)
{
  if (!viscosity_du_set) {
    viscosity_du = new vector;
    foreach_dimension()
      viscosity_du.x.nodump = true;
    foreach()                          // (also gives qcc's interpreter a dimension-free value)
      foreach_dimension()
	viscosity_du.x[] = 0.;
    viscosity_du_set = true;
  }
}

trace
mgstats viscosity (vector u, face vector mu, scalar rho, double dt,
		   int nrelax = 4, scalar * res = NULL)
{
  vector r[];
  foreach()
    foreach_dimension()
      r.x[] = u.x[];

  /* qcc's static interpreter (dimensional analysis) returns zeros from timer_start(): it then
     checks every path, guess included */
  timer tv = timer_start();
  bool qi = tv.tv.tv_sec == 0;
  MgState * S = qi ? NULL : mg_find (u.x.i, dimension, nrelax, residual_viscosity);
  double w0 = S ? S->work : 0.;
  viscosity_options();
  /* the increment history belongs to one velocity field (the first one solved): other fields
     solved with this function start from their predicted velocity, as in stock */
  if (viscosity_ufield < 0 && !qi)
    viscosity_ufield = u.x.i;
  bool own = u.x.i == viscosity_ufield;
  /* with an infinite tolerance the solve is a fixed number of cycles (e.g. a pseudo-time march
     to a steady state): its result depends on the starting point, which stays the stock one */
  bool finite = TOLERANCE < HUGE && own;
  /* the guess needs a valid increment (from a converged solve of this run: dtprev > 0) and a
     moderate extrapolation (dt at most twice the previous one) */
  double sc = viscosity_gscale && viscosity_dtprev > 0. ? dt/viscosity_dtprev : 1.;
  bool guess = finite && viscosity_guessopt != 0 && viscosity_du_set &&
    viscosity_dtprev > 0. && sc <= 2. &&
    (viscosity_guessopt == 1 ||
     viscosity_gstate == VISC_GTRIAL || viscosity_gstate == VISC_GON);
  if (qi)
    viscosity_du_alloc();
  if (qi || guess) {
    foreach()
      foreach_dimension()
	u.x[] += sc*viscosity_du.x[];
  }

  scalar rhoc = rho;
  bool copy = !is_constant (rho) && viscosity_harmonic;
  if (copy) {
    rhoc = new scalar;
    rhoc.nodump = true;                // solver temporary: never dumped
    foreach()
      rhoc[] = rho[];
    rhoc.restriction = restriction_harmonic;
  }
  restriction ({mu,rhoc});
  struct Viscosity p = { mu, rhoc, dt };
  mg_register_op (residual_viscosity, apply_viscosity, MG_NULL_NONE, 1);   // identity term
  mg_guess0 = (scalar *){r}, mg_guess0_differs = guess;   // stock retry: from u*, as stock
  mgstats s = mg_solve ((scalar *){u}, (scalar *){r},
			residual_viscosity, relax_viscosity, &p, nrelax, res);

  /* solver work of this solve (stock algorithm, MG_AUTO=0: estimated from the cycles), plus
     the guess passes when used */
  if (finite && viscosity_guessopt < 0 && S) {
    double wk = S->work - w0;
    if (!(wk > 0.))
      wk = s.i*MG_CP (s.nrelax);
    viscosity_gupdate (s.i, wk + (guess ? VISC_GWORK : 0.));
  }
  bool next = finite && viscosity_guessopt != 0 &&
    (viscosity_guessopt == 1 ||
     viscosity_gstate == VISC_GTRIAL || viscosity_gstate == VISC_GON);
  if (qi || next) {
    viscosity_du_alloc();
    foreach()
      foreach_dimension()
	viscosity_du.x[] = u.x[] - r.x[];
    /* only the increment of a converged solve is valid (a non-finite residual never converges,
       see poisson_fast.h) */
    viscosity_dtprev = s.resa <= TOLERANCE ? dt : 0.;
  }
  if (copy)
    delete ({rhoc});
  return s;
}

/**
### Explicit treatment */

trace
mgstats viscosity_explicit (vector u, face vector mu, scalar rho, double dt)
{
  vector r[];
  mgstats mg = {0};
  viscosity_options();
  struct Viscosity p = { mu, rho, dt };
  mg.resb = residual_viscosity ((scalar *){u}, (scalar *){u}, (scalar *){r}, &p);
  foreach()
    foreach_dimension()
      u.x[] += r.x[];
  return mg;
}
