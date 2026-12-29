/**
# Fast viscous solver with embedded boundaries

Drop-in replacement of [viscosity-embed.h](/src/viscosity-embed.h) (same interface:
`viscosity()`, `struct Viscosity`, `TOLERANCE_MU`), which
[centered.h](/src/navier-stokes/centered.h) includes when `EMBED` is defined. The discrete
equations are those of [viscosity-embed.h](/src/viscosity-embed.h): for each velocity
component $v_i$
$$
\frac{\Delta t} \nabla (\mu \nabla v_i^{n+1}) - (\rho + \lambda_i) v_i^{n+1}
+ \underbrace{\rho v_i^{n}}_{r_i} = 0,
$$
with the embedded-boundary flux of [embed.h](/src/embed.h). The solve differs as in
[viscosity_fast.h](viscosity_fast.h):

* **Self-tuning solver.** The solve uses the self-tuning `mg_solve()` of
  [poisson_fast.h](poisson_fast.h): only the tolerance is prescribed.

* **Coarse grids: stock restriction of $\rho$.** Here $\rho$ is the mass term of the operator
  (not a factor of the fluxes, as in [viscosity_fast.h](viscosity_fast.h)). Where the mass term
  dominates, the coarse correction of a constant fine correction $e$ is $e$ only if the coarse
  $\rho$ is the arithmetic mean of the fine ones (the residual is restricted arithmetically):
  a harmonic mean would make it 250 times too large in a coarse cell half water, half air.
  Where the viscous term dominates, $\rho$ does not matter. The stock (arithmetic) restriction
  is therefore kept; `VISC_HARMONIC=1` selects a volume-weighted harmonic mean, for comparison
  only.

* **Better initial guess.** The solve can start from
  $\mathbf{u}^* + (\Delta t^n/\Delta t^{n-1})\,\delta\mathbf{u}^{n-1}$, the predicted velocity
  plus the scaled viscous increment of the previous converged solve (stored in a non-dumped
  field), only in full fluid cells whose neighbours are all full fluid, checked on the current
  geometry: cut cells and their neighbours start from $\mathbf{u}^*$ as in stock (there the
  V-cycle is only marginally convergent, and the increment, concentrated near the embedded
  boundary, can make it diverge). As in [viscosity_fast.h](viscosity_fast.h), the field is
  allocated only where solves need more than one cycle above the minimum, and the guess is kept
  only while it lowers the solver work. `VISC_GUESS=0` (never, nothing allocated) or `1`
  (always) overrides the decision. Not with an infinite tolerance (`TOLERANCE = HUGE`: a fixed
  number of cycles, whose result depends on the starting point).

* **Stock relaxation.** The weights that [poisson_fast.h](poisson_fast.h) learns to over-relax
  the update are not used here: near the embedded boundary the relaxation is only marginally
  convergent and over-relaxing it costs more cycles than it saves. The operator is registered
  as not using them, so the solver makes no weight probes for it.

* **Limitation (inherited from stock).** Each velocity component is diffused separately,
  $\nabla\cdot(\mu\nabla v_i)$: with variable $\mu$ the term $(\nabla\mathbf{u})^T\cdot\nabla\mu$ of
  the full stress divergence is missing (also for incompressible flow). Two-phase flows with
  embedded boundaries and a viscosity jump need the full stress (not implemented here).

* **Fewer passes for the residual.** On trees the face fluxes of all the components are
  computed together, one face direction at a time: same operations in the same order as
  stock (identical numbers) and the same temporary storage, with fewer passes over the grid. */

#include "poisson_fast.h"

struct Viscosity {
  face vector mu;
  scalar rho;
  double dt;
  double (* embed_flux) (Point, scalar, vector, double *);
};

/**
## Axisymmetry

See [viscosity-embed.h](/src/viscosity-embed.h). */

#if AXI
# define lambda ((coord){0, dt*(mu.x[] + mu.x[1]			\
				+ mu.y[] + mu.y[0,1])*sq(cs[])		\
	/(fm.x[] + fm.x[1] + fm.y[] + fm.y[0,1] + SEPS)/(cm[] + SEPS)})
#else // not AXI
# define lambda ((coord){0.,0.,0.})
#endif

/**
## Relaxation

As stock ("naive" gradients, not the face_gradient_* macros). */

static void relax_diffusion (scalar * a, scalar * b, int l, void * data)
{
  struct Viscosity * p = (struct Viscosity *) data;
  (const) face vector mu = p->mu;
  (const) scalar rho = p->rho;
  double dt = p->dt;
  vector u = vector(a[0]), r = vector(b[0]);

  double (* embed_flux) (Point, scalar, vector, double *) = p->embed_flux;
  foreach_level_or_leaf (l, nowarning) {
    double avgmu = 0.;
    foreach_dimension()
      avgmu += mu.x[] + mu.x[1];
    avgmu = dt*avgmu + SEPS;
    foreach_dimension() {
      double c = 0.;
      double d = embed_flux ? embed_flux (point, u.x, mu, &c) : 0.;
      scalar s = u.x;
      double a = 0.;
      foreach_dimension()
	a += mu.x[1]*s[1] + mu.x[]*s[-1];
      u.x[] = (dt*a + (r.x[] - dt*c)*sq(Delta))/
	(sq(Delta)*(rho[] + lambda.x + dt*d) + avgmu);
    }
  }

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
## Residual */

static int viscosity_harmonic = 0, viscosity_guessopt = -1, viscosity_gscale = 1,
  viscosity_fastres = 1;

/* environment switches (ablation studies): VISC_HARMONIC=1 harmonic restriction of rho,
   VISC_GUESS=0/1 never/always the initial guess, VISC_GSCALE=0 guess not scaled with the
   time step, VISC_FAST_RESIDUAL=0 stock per-component residual loops */
static void viscosity_options (void)
{
  static int init = 0;
  if (!init) {
    char * e;
    if ((e = getenv ("VISC_HARMONIC"))) viscosity_harmonic = atoi (e);
    if ((e = getenv ("VISC_GUESS"))) viscosity_guessopt = atoi (e);
    if ((e = getenv ("VISC_GSCALE"))) viscosity_gscale = atoi (e);
    if ((e = getenv ("VISC_FAST_RESIDUAL"))) viscosity_fastres = atoi (e);
    init = 1;
  }
}

static double residual_diffusion (scalar * a, scalar * b, scalar * resl,
				  void * data)
{
  struct Viscosity * p = (struct Viscosity *) data;
  (const) face vector mu = p->mu;
  (const) scalar rho = p->rho;
  double dt = p->dt;
  double (* embed_flux) (Point, scalar, vector, double *) = p->embed_flux;
  vector u = vector(a[0]), r = vector(b[0]), res = vector(resl[0]);
  double maxres = 0.;
#if TREE
  /* conservative coarse/fine discretisation (2nd order) */
#if dimension > 1
  if (res.x.i != r.x.i && viscosity_fastres) {
    /* one face direction at a time, for all the components together: the fluxes of u.x
       through the x-faces (rotated: u.y through the y-faces...), then through the next
       direction; the partial sum of the fluxes kept in res (the exact factor 1. [*] tells
       qcc's dimensional analysis that it has other units than the residual) */
    {
      face vector fn[];
      foreach_face()
	fn.x[] = mu.x[]*face_gradient_x (u.x, 0);
      foreach()
	foreach_dimension()
	  res.x[] = (fn.x[] - fn.x[1])*(1. [*]);
    }
#if dimension == 3
    {
      face vector ft[];                // u.x through y-faces (rotated: u.y/z, u.z/x)
      foreach_face (y, z, x)
	ft.y[] = mu.y[]*face_gradient_y (u.x, 0);
      foreach()
	foreach_dimension()
	  res.x[] += (ft.y[] - ft.y[0,1])*(1. [*]);
    }
#endif
    {
      face vector fl[];                // u.x through the last direction (2D: y, 3D: z)
#if dimension == 2
      foreach_face (y, x)
	fl.y[] = mu.y[]*face_gradient_y (u.x, 0);
#else
      foreach_face (z, x, y)
	fl.z[] = mu.z[]*face_gradient_z (u.x, 0);
#endif
      foreach (reduction(max:maxres), nowarning)
	foreach_dimension() {
#if dimension == 2
	  double a = res.x[]*(1. [*]) + (fl.y[] - fl.y[0,1]);
#else
	  double a = res.x[]*(1. [*]) + (fl.z[] - fl.z[0,0,1]);
#endif
	  res.x[] = r.x[] - (rho[] + lambda.x)*u.x[] - dt*a/Delta;
	  if (embed_flux) {
	    double c, d = embed_flux (point, u.x, mu, &c);
	    res.x[] -= dt*(c + d*u.x[]);
	  }
	  if (fabs (res.x[]) > maxres)
	    maxres = fabs (res.x[]);
	  else if (res.x[] != res.x[])
	    maxres = HUGE;
	}
    }
    return maxres;
  }
#endif // dimension > 1
  /* one component at a time (stock; also when res is b: operator application of the
     Krylov solver, where res cannot hold partial sums) */
  foreach_dimension() {
    scalar s = u.x;
    face vector g[];
    foreach_face()
      g.x[] = mu.x[]*face_gradient_x (s, 0);
    foreach (reduction(max:maxres), nowarning) {
      double a = 0.;
      foreach_dimension()
	a += g.x[] - g.x[1];
      res.x[] = r.x[] - (rho[] + lambda.x)*u.x[] - dt*a/Delta;
      if (embed_flux) {
	double c, d = embed_flux (point, u.x, mu, &c);
	res.x[] -= dt*(c + d*u.x[]);
      }
      if (fabs (res.x[]) > maxres)
	maxres = fabs (res.x[]);
      else if (res.x[] != res.x[])
        maxres = HUGE;
    }
  }
#else
  /* "naive" discretisation (only 1st order on trees) */
  foreach (reduction(max:maxres), nowarning)
    foreach_dimension() {
      scalar s = u.x;
      double a = 0.;
      foreach_dimension()
	a += mu.x[0]*face_gradient_x (s, 0) - mu.x[1]*face_gradient_x (s, 1);
      res.x[] = r.x[] - (rho[] + lambda.x)*u.x[] - dt*a/Delta;
      if (embed_flux) {
	double c, d = embed_flux (point, u.x, mu, &c);
	res.x[] -= dt*(c + d*u.x[]);
      }
      if (fabs (res.x[]) > maxres)
	maxres = fabs (res.x[]);
      else if (res.x[] != res.x[])
        maxres = HUGE;
    }
#endif
  return maxres;
}

#if TREE && dimension > 1
/* q = L u: the residual with r = 0, negated (bitwise as the Krylov solver's generic
   zero/residual/negate sequence), with the fused passes and without the max reduction */
static void apply_diffusion (scalar * a, scalar * ql, void * data)
{
  struct Viscosity * p = (struct Viscosity *) data;
  (const) face vector mu = p->mu;
  (const) scalar rho = p->rho;
  double dt = p->dt;
  double (* embed_flux) (Point, scalar, vector, double *) = p->embed_flux;
  vector u = vector(a[0]), q = vector(ql[0]);
  {
    face vector fn[];
    foreach_face()
      fn.x[] = mu.x[]*face_gradient_x (u.x, 0);
    foreach()
      foreach_dimension()
	q.x[] = (fn.x[] - fn.x[1])*(1. [*]);
  }
#if dimension == 3
  {
    face vector ft[];
    foreach_face (y, z, x)
      ft.y[] = mu.y[]*face_gradient_y (u.x, 0);
    foreach()
      foreach_dimension()
	q.x[] += (ft.y[] - ft.y[0,1])*(1. [*]);
  }
#endif
  {
    face vector fl[];
#if dimension == 2
    foreach_face (y, x)
      fl.y[] = mu.y[]*face_gradient_y (u.x, 0);
#else
    foreach_face (z, x, y)
      fl.z[] = mu.z[]*face_gradient_z (u.x, 0);
#endif
    foreach (nowarning)
      foreach_dimension() {
#if dimension == 2
	double a = q.x[]*(1. [*]) + (fl.y[] - fl.y[0,1]);
#else
	double a = q.x[]*(1. [*]) + (fl.z[] - fl.z[0,0,1]);
#endif
	double v = 0. - (rho[] + lambda.x)*u.x[] - dt*a/Delta;
	if (embed_flux) {
	  double c, d = embed_flux (point, u.x, mu, &c);
	  v -= dt*(c + d*u.x[]);
	}
	q.x[] = - v;
      }
  }
}
#endif

#undef lambda

/**
## User interface

Optional (`VISC_HARMONIC=1`, comparison only, see above): restriction of
$\rho = c_m\rho_f$ ($c_m$ the volume fraction, $\rho_f$ the fluid density) to the coarse levels,
on a copy (the user's field is not modified): the stock average where the fluid children have
the same $\rho_f$ (to a relative 1e-10), else $\bar{c}_m \sum c_m / \sum (c_m/\rho_f)$, the
volume fraction times the weighted harmonic mean of $\rho_f$ (the arithmetic mean is dominated
by the heavy phase, the harmonic one by the light phase). Children with $c_m = 0$ or
$\rho = 0$ (solid) carry no density. */

static void restriction_harmonic_embed (Point point, scalar s)
{
  double sum = 0., cms = 0., w = 0., q0 = -1.;
  bool uniform = true;
  foreach_child() {
    sum += s[];
    if (cm[] > 0. && s[] > 0.) {
      double q = s[]/cm[];
      if (q0 < 0.)
	q0 = q;
      else if (fabs (q - q0) > 1e-10*q0)
	uniform = false;
      cms += cm[], w += cm[]/q;
    }
  }
  s[] = uniform || w <= 0. ? sum/(1 << dimension) : cms/(1 << dimension)*cms/w;
}

double TOLERANCE_MU = 0.; // default to TOLERANCE

static vector viscosity_du;      // viscous increment of the previous step (not dumped)
static bool viscosity_du_set = false;
static double viscosity_dtprev = 0.;   // time step of the stored increment (0: no valid one)
static int viscosity_ufield = -1;      // the velocity field the increment belongs to

/* Decision on the guess: as in viscosity_fast.h (windows of VISC_GW solves; the field is
   allocated after two consecutive windows whose solves need more than one cycle above the
   minimum; the guess is kept if a trial window costs less solver work, VISC_GWORK per solve
   for its passes; measured again after VISC_GK windows). */
#define VISC_GWORK 1.
#define VISC_GW 16
#define VISC_GK 32
enum { VISC_GMEASURE, VISC_GTRIAL, VISC_GON, VISC_GOFF };
static int viscosity_gstate = VISC_GMEASURE;
static int viscosity_gn = 0;
static double viscosity_gsum = 0., viscosity_gt = 0., viscosity_gt0 = 0.;
static bool viscosity_gwant = false;

/* a new run() in the same program (new grid, i = 0): no previous increment */
event viscosity_du_reset (i = 0) {
  viscosity_gstate = VISC_GMEASURE, viscosity_gn = 0, viscosity_gsum = 0.;
  viscosity_gt = 0., viscosity_gwant = false, viscosity_dtprev = 0.;
  viscosity_ufield = -1;
}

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
	if (pays && !viscosity_du_set && !viscosity_gwant)
	  viscosity_gwant = true;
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
    foreach()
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
      r.x[] = rho[]*u.x[];

  /* qcc's static interpreter (dimensional analysis) returns zeros from timer_start(): it then
     checks every path, guess included */
  timer tv = timer_start();
  bool qi = tv.tv.tv_sec == 0;
  MgState * S = qi ? NULL : mg_find (u.x.i, dimension, nrelax, residual_diffusion);
  double w0 = S ? S->work : 0.;
  viscosity_options();
  if (viscosity_ufield < 0 && !qi)
    viscosity_ufield = u.x.i;
  double tol = TOLERANCE_MU ? TOLERANCE_MU : TOLERANCE;
  /* with an infinite tolerance the solve is a fixed number of cycles (e.g. a pseudo-time march
     to a steady state): its result depends on the starting point, which stays the stock one */
  bool finite = tol < HUGE && u.x.i == viscosity_ufield;
  /* the increment is ~ dt nu lap(u): scaled with the time step (exact if dt is constant); valid
     only from a converged solve of this run (dtprev > 0), and only for dt <= 2 dtprev */
  double sc = viscosity_gscale && viscosity_dtprev > 0. ? dt/viscosity_dtprev : 1.;
  bool guess = finite && viscosity_guessopt != 0 && viscosity_du_set &&
    viscosity_dtprev > 0. && sc <= 2. &&
    (viscosity_guessopt == 1 ||
     viscosity_gstate == VISC_GTRIAL || viscosity_gstate == VISC_GON);
  if (qi)
    viscosity_du_alloc();
  if (qi || guess)
    foreach() {
      bool full = true;              // on the current geometry
      foreach_neighbor (1)
	if (cs[] < 1.)
	  full = false;
      if (full)
	foreach_dimension()
	  u.x[] += sc*viscosity_du.x[];
    }

  /* as stock: with embedded boundaries rho is often cm itself, and this restriction is also what
     refreshes the coarse levels of cs (and of fs when mu = fm), used by embed_flux() on the
     coarse grids. The optional harmonic copy below is restricted separately. */
  restriction ({mu, rho});
  scalar rhoc = rho;
  bool copy = !is_constant (rho) && viscosity_harmonic;
  if (copy) {
    rhoc = new scalar;
    /* same attributes as rho (prolongation, refinement, boundary conditions: with embedded
       boundaries rho = cm uses the fraction-aware prolongation of cs), except the restriction */
    scalar_clone (rhoc, rho);
    rhoc.nodump = true;                // solver temporary: never dumped
    foreach()
      rhoc[] = rho[];
    rhoc.restriction = restriction_harmonic_embed;
    restriction ({rhoc});
  }
  struct Viscosity p = { mu, rhoc, dt };
  p.embed_flux = u.x.boundary[embed] != antisymmetry ? embed_flux : NULL;
  /* mass term: no null space; stock relaxation: no weight probes */
#if TREE && dimension > 1
  mg_register_op (residual_diffusion, apply_diffusion, MG_NULL_NONE, 0);
#else
  mg_register_op (residual_diffusion, NULL, MG_NULL_NONE, 0);
#endif
  mgstats s = mg_solve ((scalar *){u}, (scalar *){r},
			residual_diffusion, relax_diffusion, &p, nrelax, res,
			minlevel = 1, // fixme: because of root level
			              // BGHOSTS = 2 bug on trees
			tolerance = tol);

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
    foreach() {
      bool full = true;                // a full fluid cell with full fluid neighbours
      foreach_neighbor (1)
	if (cs[] < 1.)
	  full = false;
      foreach_dimension()
	viscosity_du.x[] = full ? u.x[] - r.x[]/rho[] : 0.;   // r = rho u*
    }
    viscosity_dtprev = s.resa <= tol ? dt : 0.;   // only a converged increment is valid
  }
  if (copy)
    delete ({rhoc});
  return s;
}
