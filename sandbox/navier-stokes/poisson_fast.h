/**
# Fast multigrid Poisson--Helmholtz solver

Drop-in replacement of [poisson.h](/src/poisson.h) (same interface: `mg_cycle()`, `mg_solve()`,
`mgstats`, `poisson()`, `project()`, `TOLERANCE`, `NITERMAX`, `NITERMIN`) with two changes.

1. **One operator definition.** The residual and the relaxation of a linear operator are both
derived from a single description of its face fluxes (see [below](#one-definition-for-residual-and-relaxation)),
instead of being written twice by hand. [viscosity_fast.h](viscosity_fast.h) uses the same
machinery.

2. **A self-tuning `mg_solve()`.** The user prescribes only the tolerance. For each solve type
(pressure, viscosity, diffusion, ...) the solver learns from measured wall time when to leave plain
V-cycles for a robust BiCGStab accelerated by the same V-cycle, and the number of relaxations of
that preconditioner. Convergence is always checked on the true residual at the same tolerance;
if BiCGStab fails, plain V-cycles (stock algorithm) finish the solve.

3. **Stock retry.** A solve that ends unconverged, or whose residual becomes non-finite, or
grows above `MG_RGROW` times the initial one in an over-relaxed cycle, is redone from its initial guess by the stock
algorithm (weight 1, nrelax up to 100, NITERMAX cycles). A plain cycle that increases the
residual drops the over-relaxation for the rest of the solve, and nrelax follows the stock rule
up to 100 once BiCGStab is no longer possible. `MG_ROBUST=0` restores the previous behaviour.

## Use

Put this file, [viscosity_fast.h](viscosity_fast.h) and the two one-line files `poisson.h` and
`viscosity.h` of this folder in a directory `DIR` and compile with

~~~bash
qcc -I$DIR ... (DIR must be an absolute path)
~~~

so that every `#include "poisson.h"` (from [centered.h](/src/navier-stokes/centered.h),
[diffusion.h](/src/diffusion.h), ...) resolves to this file.

Run-time switch: the global `mg_auto`, or the environment variable `MG_AUTO`:

* 1 (default): self-tuning solver;
* 0: stock `mg_solve()` algorithm;
* 2: stock algorithm, with the per-solve-type timing report.

Over-relaxation (default mode only): multi-component (viscous) solves learn their weights; single-
unknown solves (pressure, scalar diffusion) use the fixed weight `MG_POMEGA` (default 1: the stock
sweep).
`MG_OMEGA=w` fixes every weight to w, `MG_OCLASS=0` ties the bulk and interface weights.

`mg_report = true` (or the environment variable `MG_REPORT`) prints the per-solve-type report at
the end of the run (to stderr, lines starting with `mg:`). On GPUs (`_GPU`) and for block (multilayer) fields the stock algorithm is
used. */

/**
## Multigrid cycle */

trace
void mg_cycle (scalar * a, scalar * res, scalar * da,
	       void (* relax) (scalar * da, scalar * res,
			       int depth, void * data),
	       void * data,
	       int nrelax, int minlevel, int maxlevel)
{
  restriction (res);
  minlevel = min (minlevel, maxlevel);
  for (int l = minlevel; l <= maxlevel; l++) {
    if (l == minlevel)
      foreach_level_or_leaf (l)
	for (scalar s in da)
	  foreach_blockf (s)
	    s[] = 0.;
    else {
      boundary_level (da, l - 1);
      foreach_level (l)
	for (scalar s in da)
	  foreach_blockf (s)
	    s[] = bilinear (point, s);
    }
    for (int i = 0; i < nrelax; i++) {
      boundary_level (da, l);
      relax (da, res, l, data);
    }
  }
  foreach() {
    scalar s, ds;
    for (s, ds in a, da)
      foreach_blockf (s)
	s[] += ds[];
  }
}

int NITERMAX = 100, NITERMIN = 1;
double TOLERANCE = 1e-3 [*];

typedef struct {
  int i;              // number of iterations
  double resb, resa;  // maximum residual before and after the iterations
  double sum;         // sum of r.h.s.
  int nrelax;         // number of relaxations
  int minlevel;       // minimum level of the multigrid hierarchy
} mgstats;

/**
## One definition for residual and relaxation

Each unknown component $a$ obeys a linear equation in conservative form
$$
\lambda a + \frac{\beta}{\Delta^2}\sum_d \left(G_d[1] - G_d[0]\right) = b,
\qquad G_d = C_d\,\left(a - a_{-d} + E_d\right),
$$
where $G_d$ is $\Delta$ times the flux through the face $d$, $C_d$ is its implicit face
coefficient and $E_d$ its explicit part (terms that do not involve $a$, for example the
cross-derivatives of the viscous stress). An operator is described **only** by $C_d$ and $E_d$,
given as macros of the face offset `o` (0: left face, 1: right face) along `x`
(`foreach_dimension()` rotates them). Everything else is derived from them, identically for
every operator, with the operations in the order of Basilisk's own `poisson.h` and
`viscosity.h` (the same numbers as stock, and the same cost per sweep):

* $\Delta$ times the face flux, given the face difference $\delta_d a$: `MG_FLUX0` for a face
  without explicit part, `MG_FLUX` with one; `MG_FLUXG` for operators with $E_d = 0$, given the
  face gradient `face_gradient_x()`, which includes the embedded-boundary correction. On trees
  the fluxes are stored on the faces, so that the flux of a coarse/fine face is the one of the
  fine faces (conservative residual);
* the relaxation, obtained by moving the diagonal part of the same fluxes to the left-hand side:
$$
a \leftarrow \frac{\Delta^2 b - \beta \sum_d \left(C_d[1]\,(a_{+d} + E_d[1])
  + C_d[0]\,(a_{-d} - E_d[0])\right)}{\lambda\Delta^2 - \beta\sum_d \left(C_d[1] + C_d[0]\right)}
$$
`MG_STENCIL0` (face pair without explicit part) and `MG_STENCIL` (with one) accumulate the
numerator `n` and the denominator `d`.

The explicit parts `E` are written without outer parentheses: `a + E` must expand to
`a + b - c`, the order of Basilisk's expressions (a literal zero `E` would not be removed by the
compiler: `x + 0.` is not `x` when `x` is $-0$, so operators without explicit part use the
`0` macros). Macro arguments containing a comma, such as `u.x[0,1]`, must be parenthesised:
`(u.x[0,1])`.

For the Poisson--Helmholtz equation $\nabla\cdot(\alpha\nabla a) + \lambda a = b$:
$C_d = \alpha_d$, no explicit part, $\beta = 1$. For the viscous problem see
[viscosity_fast.h](viscosity_fast.h). */

#define MG_FLUX0(C, diff, o)           ((C(o))*(diff))
#define MG_FLUX(C, E, diff, o)         ((C(o))*((diff) + E(o)))
#define MG_FLUXG(C, grad, o)           ((C(o))*(grad))
#define MG_STENCIL0(n, d, C, ap, am)   { n += (C(1))*(ap) + (C(0))*(am);	\
                                         d += (C(1)) + (C(0)); }
#define MG_STENCIL(n, d, C, E, ap, am) { n = n + (C(1))*((ap) + E(1)) - (C(0))*(- (am) + E(0)); \
                                         d = d + (C(1)) + (C(0)); }

/* over-relaxation weights of the update, set by the self-tuning solver for each solve type
   (1 outside it: the stock path is unchanged bit for bit). Coefficient-dependent (the idea of
   learned smoothers, Weymouth 2022, made online): `mg_omegac` applies in cells where two
   opposite face coefficients differ by more than MG_CJUMP (interfaces, coarse/fine jumps),
   `mg_omega` elsewhere. `MG_CJUMPED` flags such a cell from the same coefficients the
   stencil uses. MG_OMEGA in the environment fixes both weights; MG_OCLASS=0 ties them. */
double mg_omega = 1., mg_omegac = 1.;
static double mg_omega_env = 0.;
static double mg_pomega = 1.;   // fixed weight of single-unknown solves (MG_POMEGA)
static double mg_ostab = 0.7;   // BiCGStab omega stabilisation threshold (MG_OSTAB, 0: off)
static int mg_useapply = 1;     // dedicated operator applications (MG_APPLY=0: generic path)
static int mg_oclass = 1;
static int mg_robust = 1;       // stock retry, weight drop, uncapped nrelax (MG_ROBUST=0: off)
/* stock initial guess of the next solve, if the caller has it unchanged during the solve
   (viscosity_fast.h: u*, its right-hand side): the retry then needs no copy of the guess;
   mg_guess0_differs: the solve starts from another guess */
scalar * mg_guess0 = NULL;
bool mg_guess0_differs = true;
#define MG_CJUMP 1.5
/* a relaxation function starts with MG_OPREP: local copies of the weights, so that the
   compiler need not reload the globals after every store into the field */
#define MG_OPREP double _om = mg_omega, _omc = mg_omegac;		\
                 int _ojump = (_om != _omc), _o1 = (_om == 1. && _omc == 1.)
#define MG_CJUMPED(k, C) { if (_ojump)		/* flag needed only then */	\
      k = k || (C(1)) > MG_CJUMP*(C(0)) || (C(0)) > MG_CJUMP*(C(1)); }
#define MG_OVER(old, new, k) (_o1 ? (new) : (old) + ((k) ? _omc : _om)*((new) - (old)))

/**
## Self-tuning multigrid solver

### Settings and per-solve-type state */

int mg_auto = 1;          // 0: stock algorithm, 1: self-tuning, 2: stock + timing report
bool mg_report = false;   // print the per-solve-type report at the end of the run

static int mg_mode (void)
{
#if _GPU
  return 0;
#else
  /* qcc's static interpreter (dimensional analysis, checks of the test suite) overloads
     timer_start() to return zeros: it then checks the stock path, which applies the same
     mg_cycle()/residual() to the fields (the interpreter cannot handle the bookkeeping below).
     A real run never has tv_sec = 0. */
  timer t = timer_start();
  if (t.tv.tv_sec == 0)
    return 0;
  static int init = 0;
  if (!init) {
    char * e = getenv ("MG_AUTO");
    if (e) mg_auto = atoi (e);
    char * w = getenv ("MG_OMEGA");
    if (w) mg_omega_env = atof (w);
    char * oc = getenv ("MG_OCLASS");
    if (oc) mg_oclass = atoi (oc);
    char * pw = getenv ("MG_POMEGA");
    if (pw) mg_pomega = atof (pw);
    char * os = getenv ("MG_OSTAB");
    if (os) mg_ostab = atof (os);
    char * ap = getenv ("MG_APPLY");
    if (ap) mg_useapply = atoi (ap);
    char * rb = getenv ("MG_ROBUST");
    if (rb) mg_robust = atoi (rb);
    if (mg_auto == 2 || getenv ("MG_REPORT")) mg_report = true;
    init = 1;
  }
  return mg_auto;
#endif
}

#define MG_NRMAX 16       // maximum nrelax
#define MG_NST 32         // maximum number of solve types
#define MG_CP(n) ((n) + 2.)   // work model of a plain V-cycle
#define MG_CK(n) ((n) + 3.5)  // work model of a Krylov V-cycle
#define MG_RK0 1.6        // initial guess of the Krylov reduction per V-cycle (ln 5)
#define MG_QSTALL 0.95    // stall: a cycle reducing the residual by less than this
#define MG_BLK 6          // solves per probe block (preconditioner nrelax)
#define MG_OBLK 12        // solves per probe block (over-relaxation weights)
#define MG_MOVE 1.01      // accept an nrelax probe if this much more efficient
#define MG_WANT 0.5       // see mg_free_slots()
#define MG_DOMEGA 0.1     // probe step of the weights
#define MG_OMOVE 1.02     // accept a weight probe if this much more efficient
#define MG_RGROW 10.      // stock retry if the residual grows this much above the initial one

typedef struct {
  double (* residual) (scalar *, scalar *, scalar *, void *);
  void (* relax) (scalar *, scalar *, int, void *);
  void * data;
  int minlevel;
  void (* apply) (scalar *, scalar *, void *);   // q = L p, or NULL (see mg_register_apply())
} MgCtx;

/* Known operators, identified by their residual function. Each registers:
   - a dedicated application q = L p, or NULL: the Krylov solver then avoids the zeroing and
     negation passes and the global max reduction of a residual call (each computes -(0 - L p)
     with the arithmetic of its residual: results bitwise as with the generic path);
   - its null space: MG_NULL_NONE when the operator has an identity or mass term (viscosity:
     never singular, no test, no projection), MG_NULL_TEST when it depends on the problem
     (Poisson: constants are a null vector with periodic or Neumann conditions and lambda = 0);
   - whether its relaxation uses the over-relaxation weights (embedded viscosity does not: the
     solver then makes no weight probes).
   An unregistered residual (diffusion.h, user code) gets the generic application, the null
   space test, and a linearity check before its first BiCGStab (see mg_bicgstab()). */
#define MG_NULL_TEST -1
#define MG_NULL_NONE 0
#define MG_NAPPLY 8
static double (* mg_ares[MG_NAPPLY]) (scalar *, scalar *, scalar *, void *);
static void (* mg_aop[MG_NAPPLY]) (scalar *, scalar *, void *);
static int mg_anull[MG_NAPPLY], mg_aomega[MG_NAPPLY];
static int mg_napply = 0;

static void mg_register_op (double (* residual) (scalar *, scalar *, scalar *, void *),
			    void (* apply) (scalar *, scalar *, void *),
			    int nullspace, int omega)
{
  for (int i = 0; i < mg_napply; i++)
    if (mg_ares[i] == residual)
      return;
  if (mg_napply < MG_NAPPLY) {
    mg_ares[mg_napply] = residual, mg_aop[mg_napply] = apply;
    mg_anull[mg_napply] = nullspace, mg_aomega[mg_napply] = omega;
    mg_napply++;
  }
}

static void mg_register_apply (double (* residual) (scalar *, scalar *, scalar *, void *),
			       void (* apply) (scalar *, scalar *, void *))
{
  mg_register_op (residual, apply, MG_NULL_TEST, 1);
}

static int mg_find_op (double (* residual) (scalar *, scalar *, scalar *, void *))
{
  for (int i = 0; i < mg_napply; i++)
    if (mg_ares[i] == residual)
      return i;
  return -1;
}

/* State of a solve type, keyed by the operator (its residual function), the index of the first
   unknown and the number of unknowns (no strings, memset or pointer casts: qcc's static
   interpreter must accept this code). Reset at each new run (i = 0). */
typedef struct {
  double (* fres) (scalar *, scalar *, scalar *, void *);
  int idx, nl, nrelax, nrk, dir, singular, lin;  // lin: -1 untested, 1 linear, 0 no BiCGStab
  long n, nk, nfb, nref, cyc, cyck, cycfb, nks, tn, nret, cycr;
  double rk, work, want, stall, tplain, tkry, ttot, tfb;
  double rkn[MG_NRMAX + 1], pfn[MG_NRMAX + 1]; // per preconditioner nrelax: Krylov reduction per
                                              // V-cycle, fallbacks per Krylov solve (EMA)
  double tp[MG_NRMAX + 1], tk[MG_NRMAX + 1];  // s per cell per plain / Krylov V-cycle (EMA)
  int bpos, bn, bcnt[2];                      // paired probe block (preconditioner nrelax)
  double bsum[2], btm[2];
  double omega, omegac, on, osum[2], ocyc[2], owk[2]; // over-relaxation weights (bulk, jump cells)
  int opos, odir[2], ocnt[2], opar, oblk;     // and their probe block (opar: weight probed)
} MgState;

static MgState mg_st[MG_NST];
static int mg_nst = 0;
static long mg_breakdown = 0, mg_omegafix = 0, mg_restart = 0, mg_capped = 0, mg_nonfinite = 0,
  mg_grew = 0, mg_nonlinear = 0;
/* stock retries by cause (non-finite, growth, unconverged), retries still unconverged, retries
   without a saved guess, saved guess lent to BiCGStab, weight drops, cycles above MG_NRMAX,
   unconverged solves not retried (they were the stock algorithm already) */
static long mg_ret[3] = {0, 0, 0}, mg_retfail = 0, mg_nosave = 0, mg_lent = 0, mg_odrop = 0,
  mg_uncap = 0, mg_retskip = 0;

static MgState * mg_find (int idx, int nl, int nrelax,
			  double (* fres) (scalar *, scalar *, scalar *, void *))
{
  for (int i = 0; i < mg_nst; i++)
    if (mg_st[i].idx == idx && mg_st[i].nl == nl && mg_st[i].fres == fres)
      return &mg_st[i];
  int k = mg_nst < MG_NST ? mg_nst++ : MG_NST - 1;
  MgState * s = &mg_st[k];
  s->fres = fres; s->idx = idx; s->nl = nl;
  s->nrelax = s->nrk = nrelax > 0 ? min (nrelax, MG_NRMAX) : 4;
  s->dir = 1; s->singular = -1; s->lin = -1;
  s->n = s->nk = s->nfb = s->nref = s->cyc = s->cyck = s->cycfb = s->nks = s->tn = 0;
  s->nret = s->cycr = 0;
  s->rk = s->work = s->want = s->stall = s->tplain = s->tkry = s->ttot = s->tfb = 0.;
  s->bpos = s->bn = s->bcnt[0] = s->bcnt[1] = 0;
  s->bsum[0] = s->bsum[1] = s->btm[0] = s->btm[1] = 0.;
  s->omega = s->omegac = s->on = 1.; s->osum[0] = s->osum[1] = 0.;
  s->ocyc[0] = s->ocyc[1] = s->owk[0] = s->owk[1] = 0.;
  s->opos = s->ocnt[0] = s->ocnt[1] = s->opar = s->oblk = 0; s->odir[0] = s->odir[1] = 1;
  for (int m = 0; m <= MG_NRMAX; m++)
    s->tp[m] = s->tk[m] = s->rkn[m] = s->pfn[m] = 0.;
  return s;
}

/* Krylov reduction per V-cycle expected with nrelax n: measured for n, else for any n, else a
   prior */
static double mg_rk (MgState * S, int n)
{
  return S->rkn[n] > 0. ? S->rkn[n] : S->rk > 0. ? S->rk : MG_RK0;
}

/* a new run() in the same program: new grid and fields, no learned state */
event mg_state_reset (i = 0) {
  mg_nst = 0;
}

event mg_stats_report (t = end)
{
  if (mg_report && pid() == 0) {
    for (int i = 0; i < mg_nst; i++) {
      MgState * s = &mg_st[i];
      scalar v = {s->idx};
      int op = mg_find_op (s->fres), ow = s->nl > 1 && (op < 0 || mg_aomega[op]);
      fprintf (stderr, "mg: %-8s solves %ld krylov %ld refused %ld fallback %ld"
	       " retry %ld cycles %ld (krylov %ld fallback %ld retry %ld) nrelax %d (krylov %d)",
	       v.name ? v.name : "?", s->n, s->nk, s->nref, s->nfb, s->nret, s->cyc, s->cyck,
	       s->cycfb, s->cycr, s->nrelax, s->nrk);
      if (ow)
	fprintf (stderr, " omega %.2f/%.2f", s->omega, s->omegac);
      else if (s->nl == 1 && mg_pomega != 1.)
	fprintf (stderr, " omega %.2f", mg_pomega);
      fprintf (stderr, " rk %.3g singular %d linear %d"
	       " time %.4g (plain %.4g krylov %.4g fallback %.4g)\n",
	       mg_rk (s, s->nrk), s->singular, s->lin, s->ttot, s->tplain, s->tkry, s->tfb);
    }
    fprintf (stderr, "mg: breakdown %ld omegafix %ld restart %ld capped %ld nonfinite %ld"
	     " nonlinear %ld datasize-growth %ld datasize %ld\n",
	     mg_breakdown, mg_omegafix, mg_restart, mg_capped, mg_nonfinite, mg_nonlinear,
	     mg_grew, (long) (datasize/sizeof(double)));
    fprintf (stderr, "mg: retry nonfinite %ld growth %ld unconverged %ld failed %ld nosave %ld"
	     " lent %ld omegadrop %ld uncapped %ld stockalready %ld\n", mg_ret[0], mg_ret[1],
	     mg_ret[2], mg_retfail, mg_nosave, mg_lent, mg_odrop, mg_uncap, mg_retskip);
  }
}

/**
### List helpers (all fields of a list, one pass, one reduction) */

static scalar * mg_clone (scalar * l, int homogeneous)
{
  scalar * c = list_clone (l);
  if (homogeneous)
    for (int k = 0; k < nboundary; k++)
      for (scalar s in c)
	s.boundary[k] = s.boundary_homogeneous[k];
  return c;
}

static void mg_set (scalar * l, double v) {
  foreach()
    for (scalar s in l)
      s[] = v;
}

static void mg_copy (scalar * d, scalar * o) {
  foreach() {
    scalar s, t;
    for (s, t in d, o)
      s[] = t[];
  }
}

static void mg_axpy (scalar * ly, double a, scalar * lx) {   // ly += a lx
  foreach() {
    scalar s, t;
    for (s, t in ly, lx)
      s[] += a*t[];
  }
}

static void mg_dot2 (scalar * la, scalar * lb, double * ab, double * bb) {  // a.b, b.b
  double s1 = 0., s2 = 0.;
  foreach (reduction(+:s1) reduction(+:s2)) {
    scalar s, t;
    for (s, t in la, lb)
      s1 += s[]*t[]*dv(), s2 += t[]*t[]*dv();
  }
  *ab = s1, *bb = s2;
}

static void mg_dot3 (scalar * lt, scalar * lr, double * tt, double * tr, double * rr) {
  double s1 = 0., s2 = 0., s3 = 0.;
  foreach (reduction(+:s1) reduction(+:s2) reduction(+:s3)) {
    scalar s, t;
    for (s, t in lt, lr)
      s1 += s[]*s[]*dv(), s2 += s[]*t[]*dv(), s3 += t[]*t[]*dv();
  }
  *tt = s1, *tr = s2, *rr = s3;
}

static double mg_axpy_max (scalar * ly, double a, scalar * lx) {  // ly += a lx, max |ly|
  double m = 0.;
  foreach (reduction(max:m)) {
    scalar s, t;
    for (s, t in ly, lx) {
      s[] += a*t[];
      if (fabs (s[]) > m) m = fabs (s[]);
      else if (s[] != s[]) m = HUGE;
    }
  }
  return m;
}

static double mg_max (scalar * l) {
  double m = 0.;
  foreach (reduction(max:m))
    for (scalar s in l)
      if (fabs (s[]) > m) m = fabs (s[]);
      else if (s[] != s[]) m = HUGE;
  return m;
}

/* projection onto the complement of the tested null vector (all components equal to 1): one
   joint mean (with several unknowns, a constant in a single component need not be a null vector) */
static void mg_demean (scalar * l, double vol) {
  double m = 0.;
  foreach (reduction(+:m))
    for (scalar s in l)
      m += s[]*dv();
  m /= vol*list_len (l);
  foreach()
    for (scalar s in l)
      s[] -= m;
}

/* qq = L pp. The residual function returns b - L a; here b aliases res = qq, set to zero, so
   that no extra field is needed (see mg_free_slots()). Valid for residuals which read b only in
   the cell where they write res, as all those of this folder and of Basilisk do. */
static void mg_apply (MgCtx * c, scalar * pp, scalar * qq) {
  if (c->apply) {
    c->apply (pp, qq, c->data);
    return;
  }
  mg_set (qq, 0.);
  c->residual (pp, qq, qq, c->data);
  foreach()
    for (scalar s in qq)
      s[] = - s[];
}

static void mg_prec (MgCtx * c, scalar * rr, scalar * zz, scalar * dzz, int nrelax) {
  mg_set (zz, 0.);          // zz = M rr: one V-cycle from zero
  mg_cycle (zz, rr, dzz, c->relax, c->data, nrelax, c->minlevel, grid->maxdepth);
}

/**
### Robust BiCGStab

Right-preconditioned by one V-cycle, on the unchanged operator: restart on breakdown, omega
stabilisation, residual replacement every 5 iterations, restart from the best iterate on
stagnation, iteration cap. On entry `r = b - L x` and `*resa = max|r|`. Returns the number of
V-cycles; `x` holds the best iterate and `*resa` its true residual.

Basilisk never shrinks the per-cell data size (`datasize`): every temporary field allocated
here would slow down all later cycles of all solvers. Only 6 temporary lists are allocated
(`xb`, `ph`, `rh`, `pp`, `v`, `t`): `dz` is the caller's idle correction field and `sh` shares
the storage of `ph`; `xs`, if not NULL, serves as `xb` (the caller's copy of the initial guess,
when keeping both would grow datasize). The residual function adds one face vector of scratch
(`dimension` fields).
The caller counts any growth of `datasize` during the solve (report: `datasize-growth`).

Non-finite values: every Krylov coefficient is checked with `isfinite()`, and the max-norms of
this file (residuals included) return HUGE when a field holds a NaN, so that a non-finite
iterate is never accepted, stored as the best, or declared converged. A non-finite coefficient
ends the iteration with the best iterate; a zero omega restarts it (no division by zero in the
next beta).

An operator without a dedicated application (unregistered residual) is checked once per solve
type, at its first BiCGStab: L 0 = 0 and L 2p = 2 L p on homogeneous corrections. If it fails
(affine or nonlinear residual), the iteration stops with the initial iterate and that solve
type never uses BiCGStab again (`*lin = 0`). */

static int mg_bicgstab (MgCtx * c, scalar * kx, scalar * b, scalar * r, scalar * dz,
			int nrelax, double tol, int maxit, double * resa, int * singular,
			int * lin, scalar * xs)
{
  scalar * xb = xs ? xs : mg_clone (kx, 1), * ph = mg_clone (kx, 1), * sh = ph,
    * rh = mg_clone (b, 0), * pp = mg_clone (b, 0),
    * v = mg_clone (b, 0), * t = mg_clone (b, 0);
  double vol = 0.;
  foreach (reduction(+:vol))
    vol += dv();
  double best = *resa, bestw = *resa;
  mg_copy (xb, kx);
  int ncyc = 0, nrst = 0, win = 0, it, fresh = 1, setnrh = 0, nonfin = 0;
  double rho = 1., alpha = 1., omega = 1., nrh = 0.;
  for (it = 0; it < maxit && *resa > tol; it++) {
    if (fresh) {
      mg_copy (rh, r); mg_set (pp, 0.); mg_set (v, 0.);
      rho = alpha = omega = 1.;
      fresh = 0; setnrh = 1;
    }
    double rhon, nr;
    mg_dot2 (rh, r, &rhon, &nr);
    if (!isfinite (rhon) || !isfinite (nr)) { nonfin = 1; break; }
    nr = sqrt (nr);
    if (setnrh) nrh = nr, setnrh = 0;
    if (!(fabs (rhon) > 1e-10*nr*nrh)) {           // breakdown 1: new shadow residual
      mg_breakdown++;
      mg_copy (rh, r); mg_set (pp, 0.); mg_set (v, 0.);
      rho = alpha = omega = 1.;
      rhon = nr*nr; nrh = nr;
      if (!(rhon > 0.)) break;
    }
    double beta = (rhon/rho)*(alpha/omega);
    if (!isfinite (beta)) { nonfin = 1; break; }
    foreach() {                                    // pp = r + beta (pp - omega v)
      scalar s1, s2, s3;
      for (s1, s2, s3 in pp, r, v)
	s1[] = s2[] + beta*(s1[] - omega*s3[]);
    }
    mg_prec (c, pp, ph, dz, nrelax); ncyc++;
    mg_apply (c, ph, v);
    if (*lin < 0) {                                // generic operator: linear ? (once)
      mg_set (dz, 0.);
      mg_apply (c, dz, t);
      double z0 = mg_max (t);
      foreach()
	for (scalar s in ph)
	  s[] *= 2.;
      mg_apply (c, ph, t);
      foreach()
	for (scalar s in ph)
	  s[] /= 2.;                               // exact: ph unchanged
      double de = 0., vm = 0.;
      foreach (reduction(max:de) reduction(max:vm)) {
	scalar s1, s2;
	for (s1, s2 in t, v) {
	  double e = fabs (s1[] - 2.*s2[]);
	  if (e > de) de = e;
	  else if (e != e) de = HUGE;
	  if (fabs (s2[]) > vm) vm = fabs (s2[]);
	}
      }
      *lin = z0 == 0. && de <= 1e-10*vm;
      if (!*lin) { mg_nonlinear++; break; }
    }
    if (*singular < 0) {                           // L 1 = 0 ? (once per solve type)
      double zm = mg_max (ph), lr = zm > 0. ? mg_max (v)/zm : 0.;
      mg_set (dz, 1.);
      mg_apply (c, dz, t);
      *singular = lr > 0. && mg_max (t) <= 1e-10*lr;
    }
    if (*singular) mg_demean (ph, vol);            // L kills constants: v unchanged
    double rv, nv;
    mg_dot2 (rh, v, &rv, &nv);
    if (!isfinite (rv) || !isfinite (nv)) { nonfin = 1; break; }
    nv = sqrt (nv);
    if (!(fabs (rv) > 1e-12*nrh*nv)) {             // breakdown 2
      mg_breakdown++;
      fresh = 1;
      continue;
    }
    alpha = rhon/rv;
    if (!isfinite (alpha)) { nonfin = 1; break; }
    if (mg_axpy_max (r, - alpha, v) <= tol) {      // r = s
      mg_axpy (kx, alpha, ph);
      *resa = c->residual (kx, b, r, c->data);     // accept only on the true residual
      if (*resa < best) best = *resa, mg_copy (xb, kx);
      if (*resa <= tol) break;
      fresh = 1;
      continue;
    }
    mg_axpy (kx, alpha, ph);                       // x += alpha ph (ph becomes sh)
    mg_prec (c, r, sh, dz, nrelax); ncyc++;
    mg_apply (c, sh, t);
    if (*singular) mg_demean (sh, vol);
    double tt, ts, ns;
    mg_dot3 (t, r, &tt, &ts, &ns);
    if (!isfinite (tt) || !isfinite (ts) || !isfinite (ns)) { nonfin = 1; break; }
    ns = sqrt (ns);
    if (!(tt > 0.)) {
      *resa = c->residual (kx, b, r, c->data);
      fresh = 1;
      continue;
    }
    omega = ts/tt;
    if (fabs (ts) < mg_ostab*sqrt (tt)*ns) {       // omega stabilisation
      mg_omegafix++;
      omega = (ts >= 0. ? 1. : -1.)*mg_ostab*ns/sqrt (tt);
    }
    if (!isfinite (omega)) { nonfin = 1; break; }
    double rmax = 0.;
    foreach (reduction(max:rmax)) {
      scalar x1, s1, r1, t1;
      for (x1, s1 in kx, sh)
	x1[] += omega*s1[];
      for (r1, t1 in r, t) {
	r1[] -= omega*t1[];
	if (fabs (r1[]) > rmax) rmax = fabs (r1[]);
	else if (r1[] != r1[]) rmax = HUGE;
      }
    }
    *resa = rmax;
    rho = rhon;
    if (omega == 0.) {                             // breakdown 3 (possible with MG_OSTAB=0)
      mg_breakdown++;
      fresh = 1;
    }
    if ((it + 1) % 5 == 0 || *resa <= tol) {       // residual replacement
      *resa = c->residual (kx, b, r, c->data);
      if (*resa < best) best = *resa, mg_copy (xb, kx);
      if (++win >= 2) {                            // stagnation over 2 windows
	if (best > 0.5*bestw) {
	  if (nrst >= 3) break;
	  mg_restart++; nrst++;
	  mg_copy (kx, xb);
	  *resa = c->residual (kx, b, r, c->data);
	  fresh = 1;
	}
	bestw = best; win = 0;
      }
    }
  }
  if (it >= maxit) mg_capped++;
  if (nonfin) mg_nonfinite++;
  *resa = c->residual (kx, b, r, c->data);
  if (nonfin || !(*resa <= best)) {              // return the best iterate
    mg_copy (kx, xb);
    *resa = c->residual (kx, b, r, c->data);
  }
  if (!xs)
    delete (xb), free (xb);
  delete (ph), free (ph);
  delete (rh), free (rh); delete (pp), free (pp);
  delete (v), free (v); delete (t), free (t);
  return ncyc;
}

/**
### Cost model

Timing samples are clipped to [0.5, 2] times the running average (a process stall must not
corrupt the learned costs). A missing cost is scaled from the nearest measured number of
relaxations with the work model (only ratios of costs are used). */

static double mg_clip (double x, double ref)
{
  return x > 2.*ref ? 2.*ref : x < 0.5*ref ? 0.5*ref : x;
}

static double mg_cost (MgState * S, int n, int k)
{
  double * t = k ? S->tk : S->tp;
  if (t[n] > 0.) return t[n];
  for (int d = 1; d <= MG_NRMAX; d++)
    for (int m = n - d; m <= n + d; m += 2*d)
      if (m >= 1 && m <= MG_NRMAX && t[m] > 0.)
	return t[m]*(k ? MG_CK(n)/MG_CK(m) : MG_CP(n)/MG_CP(m));
  if (k && S->tp[n] > 0.) return S->tp[n]*MG_CK(n)/MG_CP(n);
  double c = k ? MG_CK(n) : MG_CP(n);
  for (int m = 1; m <= MG_NRMAX; m++)
    if (S->tp[m] > 0.) return S->tp[m]*c/MG_CP(m);
  return c;
}

/* A BiCGStab solve whose temporary lists do not fit in freed field slots grows datasize for
   the rest of the run, i.e. slows down every later cycle of every solver. Growth is therefore
   never decided on timing (noisy, e.g. under load), only
   for robustness: when plain cycles of this solve type stall persistently (moving average of
   stalled solves over ~50 solves above MG_WANT), or when a solve has used half of NITERMAX. */
static int mg_free_slots (void)
{
  int nf = 0, nvar = datasize/sizeof(real);
  for (int i = 0; i < nvar; i++) {
    scalar sb = {i};
    if (sb.freed) nf++;
  }
  return nf;
}

/**
### Solver

Plain V-cycles with the stock rule for the number of relaxations, starting from the caller's
value (at most MG_NRMAX) as stock does. After each cycle, the remaining cost of plain cycles (observed reduction) is compared
with that of BiCGStab (learned reduction per V-cycle); a stalled cycle always switches. The
number of relaxations of the preconditioner is learned separately, with paired probe blocks
counted over Krylov solves only. All decisions use globally reduced quantities (MPI-consistent). */

static mgstats mg_solve_auto (scalar * a, scalar * b,
			      double (* residual) (scalar *, scalar *, scalar *, void *),
			      void (* relax) (scalar *, scalar *, int, void *),
			      void * data, int nrelax, scalar * res, int minlevel,
			      double tolerance, int stockmode, scalar * g0)
{
  MgState * S = mg_find (a[0].i, list_len (a), nrelax, residual);
  int op = mg_find_op (residual);
  MgCtx c = { residual, relax, data, minlevel,
	      op >= 0 && mg_useapply ? mg_aop[op] : NULL };
  if (op >= 0 && mg_anull[op] == MG_NULL_NONE)
    S->singular = 0;                               // declared: no null space
  if (c.apply)
    S->lin = 1;                                    // dedicated application: linear
  scalar * da = mg_clone (a, 1), * pres = res;
  if (!res)
    res = list_clone (b);
  /* copy of the initial guess for a stock retry: in freed slots (no datasize growth), or in new
     ones once this solve type has needed a retry */
  int nl = list_len (a), nfree = mg_free_slots(), why = 0, lent = 0;
  int pure = !g0 || !mg_guess0_differs;   // so far the stock algorithm from the stock guess
  scalar * a0 = NULL;
  if (!g0 && !stockmode && mg_robust && (nfree >= nl || S->nret > 0))
    a0 = list_clone (a), mg_copy (a0, a);
  mgstats s = {0};
  double sum = 0., ncell = 0.;
  scalar rhs = b[0];
  foreach (reduction(+:sum) reduction(+:ncell))
    sum += rhs[], ncell++;
  s.sum = sum;
  /* the solve starts from the caller's nrelax, as stock: callers that carry it (centered.h
     passes mgp.nrelax back) carry it, callers that pass a constant (layered/nh.h, henry.h,
     diffusion.h, neumann.c) restart from it. Carrying it for them as well lowered nrelax in
     one-cycle solves: converged, but less accurate beyond the tolerance (dispersion.c). */
  timer T0 = timer_start();
  int n = nrelax > 0 ? (stockmode ? nrelax : min (nrelax, MG_NRMAX)) : 4, npl = 0, nkry = 0;
  if (n != (nrelax > 0 ? nrelax : 4)) pure = 0;
  double tpc[MG_NRMAX + 1];  // time of the plain cycles per nrelax (nrelax changes within a solve)
  int npc[MG_NRMAX + 1];
  for (int m = 0; m <= MG_NRMAX; m++)
    tpc[m] = 0., npc[m] = 0;
  s.nrelax = n;

  /* over-relaxation weight: learned per solve type by paired probe blocks (solves alternating
     omega and omega +- MG_DOMEGA), efficiency = log residual reduction per unit of work (the
     weight does not change the cost of a sweep: no timing noise) */
  int oprobe = 0, oslot = 0;
  double om = 1., omc = 1.;
  /* single-unknown solves (pressure, scalar diffusion): fixed weight, no learning. Their
     solves take a few cycles, where the probes cost more than they can gain; multi-component
     (viscous) solves take more cycles and learn */
  int olearn = !stockmode && list_len (a) > 1 && (op < 0 || mg_aomega[op]);
  if (!stockmode && !olearn) om = omc = mg_pomega;
  if (olearn) {
    /* probes only where something can be gained: solves of two cycles or more on average
       (with one cycle per solve the probes would only perturb the solution) */
    if (S->opos == 0 && S->n >= 4 && S->n % (S->n < 200 ? 12 : 30) == 0 &&
	S->cyc >= 2.*S->n) {
      int k = S->opar = mg_oclass ? S->oblk % 2 : 0;    // alternate bulk / jump weight
      double w0 = k ? S->omegac : S->omega;
      double np = w0 + MG_DOMEGA*S->odir[k];
      if (np < 0.45 || np > 1.65)
	S->odir[k] = - S->odir[k], np = w0 + MG_DOMEGA*S->odir[k];
      S->opos = 1; S->on = np; S->oblk++;
      S->osum[0] = S->osum[1] = 0.; S->ocnt[0] = S->ocnt[1] = 0;
      S->ocyc[0] = S->ocyc[1] = S->owk[0] = S->owk[1] = 0.;
    }
    oprobe = S->opos > 0; oslot = oprobe ? (S->opos + 1) % 2 : 0;
    om = S->omega; omc = mg_oclass ? S->omegac : S->omega;
    if (oprobe && oslot) {
      if (S->opar) omc = S->on;
      else { om = S->on; if (!mg_oclass) omc = S->on; }
    }
  }
  mg_omega = stockmode ? 1. : mg_omega_env > 0. ? mg_omega_env : om;   // MG_AUTO=2: stock sweep
  mg_omegac = stockmode ? 1. : mg_omega_env > 0. ? mg_omega_env : omc;
  double resb = s.resb = s.resa = residual (a, b, res, data);
  double work = 0., tpl0 = timer_elapsed (T0), tkr = 0., tfb = 0.;
  int krylov = 0, wanted = 0;
  double cp = 1., ck = 1., lred = 0., lwork = 0., rprev = resb;  // per-cycle reductions (omega)
  if (!stockmode)
    cp = mg_cost (S, n, 0), ck = mg_cost (S, S->nrk, 1);
  int kallow = S->lin != 0 &&
    (S->stall > MG_WANT || nfree >= 6*nl + dimension), stalled = 0;  // peak of mg_bicgstab()
  /* a stalled cycle switches to BiCGStab, unless BiCGStab with this preconditioner has mostly
     failed lately (it would then cost its cycles and fall back anyway): the cost model decides */
  double pf = S->pfn[S->nrk];
  for (s.i = 0; s.i < NITERMAX && (s.i < NITERMIN || s.resa > tolerance); s.i++) {
    double tc0 = stockmode ? 0. : timer_elapsed (T0);
    if (mg_omega != 1. || mg_omegac != 1.) pure = 0;
    mg_cycle (a, res, da, relax, data, n, minlevel, grid->maxdepth);
    s.resa = residual (a, b, res, data);
    if (!stockmode && n <= MG_NRMAX)
      tpc[n] += timer_elapsed (T0) - tc0, npc[n]++;
    work += MG_CP(n); npl++;
    if (s.resa > 0. && rprev > 0.)
      lred += log (rprev/s.resa), lwork += MG_CP(n);
    rprev = s.resa;
    if (s.resa <= tolerance && s.i + 1 >= NITERMIN) { s.i++; break; }
    if (stockmode) {                               // stock mg_solve algorithm
      if (s.resa > tolerance) {
	if (resb/s.resa < 1.2 && n < 100) n++;
	else if (resb/s.resa > 10 && n > 2) n--;
      }
      resb = s.resa;
      continue;
    }
    /* non-finite, or diverging with a weight other than 1 (stock cycles may well raise the
       residual at first): stock retry */
    if (mg_robust && (!(s.resa < HUGE) || (s.resa > tolerance && s.resa > MG_RGROW*s.resb &&
					   (mg_omega != 1. || mg_omegac != 1.)))) {
      why = s.resa < HUGE ? 2 : 1, s.i++;
      break;
    }
    // only finite, positive residuals (the test suite traps floating-point exceptions)
    if (!(s.resa > tolerance && resb > 0. && tolerance > 0.)) {
      resb = s.resa;
      continue;
    }
    double q = s.resa/resb, R = log (s.resa/tolerance);
    double rk = mg_rk (S, S->nrk);
    resb = s.resa;
    if (!(q < MG_QSTALL)) stalled = 1;
    if (mg_robust && q > 1. && (mg_omega != 1. || mg_omegac != 1.)) {  // worse: weight 1 from now on
      mg_omega = mg_omegac = 1., mg_odrop++;
      if (olearn) {
	if (oprobe && oslot)                       // the probed weight: probe the other way
	  S->odir[S->opar] = - S->odir[S->opar];
	else
	  S->omega = 1. + 0.5*(S->omega - 1.), S->omegac = 1. + 0.5*(S->omegac - 1.);
	S->opos = 0, oprobe = 0;
      }
    }
    if (s.i + 1 >= NITERMIN &&
	((!(q < MG_QSTALL) && pf < 0.5) ||
	 ck*R/rk + 2.*ck + pf*cp*R/(- log (q)) < cp*R/(- log (q)))) {
      wanted = 1;
      if ((kallow || s.i >= NITERMAX/2) && S->lin != 0 && NITERMAX - s.i >= 8) {  // room for BiCGStab + fallback
	krylov = 1; s.i++;
	break;
      }
    }
    /* stock rule, capped at MG_NRMAX while BiCGStab is still possible */
    int nmax = !mg_robust || (S->lin != 0 && NITERMAX - s.i >= 9) ? MG_NRMAX : 100;
    if (q > 1./1.2 && n >= nmax && n < 100) pure = 0;
    if (q > 1./1.2 && n < nmax) n++;
    else if (q < 0.1 && n > 2) n--;
    if (n > MG_NRMAX) mg_uncap++;
    cp = mg_cost (S, min (n, MG_NRMAX), 0);
  }
  s.nrelax = n, S->nrelax = n;                     // returned: callers such as centered.h pass it back
  if (!stockmode) {
    S->want = 0.98*S->want + 0.02*wanted;
    S->stall = 0.98*S->stall + 0.02*stalled;
    if (wanted && !krylov) S->nref++;
  }
  double tpl = timer_elapsed (T0) - tpl0;

  int nuse = S->nrk, kprobe = 0, kslot = 0;
  double r1 = s.resa, rkry = s.resa;   // residual before / right after BiCGStab
  if (krylov) {
    int kperiod = S->nk < 50 ? 8 : 20;
    if (S->bpos == 0 && S->nk >= 4 && S->nk % kperiod == 0) {
      int np = S->nrk + S->dir;
      if (np < 1 || np > MG_NRMAX) S->dir = - S->dir, np = S->nrk + S->dir;
      S->bpos = 1; S->bn = np;
      S->bsum[0] = S->bsum[1] = S->btm[0] = S->btm[1] = 0.; S->bcnt[0] = S->bcnt[1] = 0;
    }
    kprobe = S->bpos > 0; kslot = kprobe ? (S->bpos + 1) % 2 : 0;
    if (kprobe && kslot) nuse = S->bn;
    double tk0 = timer_elapsed (T0), R = log (s.resa/tolerance);
    double rk = mg_rk (S, nuse);
    int maxit = (int) (1.5*R/rk) + 3;              // ~3x the expected iterations
    maxit = maxit < 8 ? 8 : maxit > 60 ? 60 : maxit;
    /* budget: NITERMAX cycles in all, as stock; BiCGStab (two cycles per iteration) may use at
       most half of what is left, so the fallback always keeps the other half */
    int kmax = (NITERMAX - s.i)/4;
    if (maxit > kmax) maxit = kmax;
    /* null space tested again every 256 Krylov solves of this type, and after 32 when the grid
       has changed (boundary conditions or geometry may have changed); never for operators
       declared without null space */
    if (S->singular != 0 || op < 0 || mg_anull[op] != MG_NULL_NONE)
      if (S->nk % 256 == 255 || (grid->tn != S->tn && S->nk - S->nks >= 32))
	S->singular = -1;
    if (S->singular < 0)
      S->tn = grid->tn, S->nks = S->nk;
    /* the saved guess becomes BiCGStab's best-iterate copy when both would not fit in freed
       slots (datasize as without the copy): a retry then starts from BiCGStab's result */
    scalar * xs = a0 && mg_free_slots() < 6*nl + dimension ? a0 : NULL;
    if (xs) lent = 1, mg_lent++;
    size_t ds0 = datasize;
    nkry = mg_bicgstab (&c, a, b, res, da, nuse, tolerance, maxit, &s.resa, &S->singular,
			&S->lin, xs);
    if (xs && s.resa > tolerance)
      mg_copy (a0, a);
    if (datasize > ds0) mg_grew++;                 // the memory gate missed a temporary
    tkr = timer_elapsed (T0) - tk0;
    rkry = s.resa;
    s.i += nkry; S->nk++; S->cyck += nkry;
    work += nkry*MG_CK(nuse);
    if (nkry > 0 && s.resa > 0. && r1 > 0.) {
      double obs = log (r1/s.resa)/nkry;
      if (!(obs > 0.05)) obs = 0.05;               // (also a non-finite residual)
      S->rk = S->rk > 0. ? 0.7*S->rk + 0.3*obs : obs;
      S->rkn[nuse] = S->rkn[nuse] > 0. ? 0.7*S->rkn[nuse] + 0.3*obs : obs;
    }
    resb = s.resa;
    /* fallback: stock algorithm, with the rest of the budget (at least half of what was left
       when BiCGStab started) */
    S->pfn[nuse] *= 0.9;                           // expected cost of a failure (switching)
    if (s.resa > tolerance) {
      double tf0 = timer_elapsed (T0);
      int i0 = s.i;
      S->nfb++;
      S->pfn[nuse] += 0.1;
      mg_omega = mg_omegac = 1.;                  // stock relaxation
      int nr = n;
      for (; s.i < NITERMAX && s.resa > tolerance; s.i++) {
	mg_cycle (a, res, da, relax, data, nr, minlevel, grid->maxdepth);
	s.resa = residual (a, b, res, data);
	work += MG_CP(nr);
	if (mg_robust && !(s.resa < HUGE)) {
	  why = 1, s.i++;
	  break;
	}
	if (s.resa > tolerance) {
	  if (resb/s.resa < 1.2 && nr < 100) nr++;
	  else if (resb/s.resa > 10 && nr > 2) nr--;
	}
	resb = s.resa;
      }
      tfb = timer_elapsed (T0) - tf0;
      S->cycfb += s.i - i0;
    }
  }

  /* stock retry from the caller's stock guess, else from the initial guess (or the BiCGStab
     result it was lent for), else (no copy) from the last iterate if no worse, else from zero:
     weight 1, nrelax up to 100, a full NITERMAX budget */
  if (!why && mg_robust && !stockmode && tolerance > 0. && s.resa > tolerance) {
    if (krylov || !pure) why = 3;
    else mg_retskip++;                             // plain stock cycles all along: same result
  }
  if (why) {
    int i0 = s.i, nr = nrelax > 0 ? nrelax : 4, i;
    double rf = s.resa;
    int zero = !(s.resb < HUGE) || (!g0 && !a0 && !(rf <= s.resb));  // non-finite guess: zero
    const char * from = zero ? "zero" : g0 ? "stock guess" :
      a0 ? (lent ? "bicgstab result" : "initial guess") : "last iterate";
    mg_ret[why - 1]++, S->nret++;
    if (zero)
      mg_set (a, 0.), mg_nosave += !g0 && !a0;
    else if (g0 || a0)
      mg_copy (a, g0 ? g0 : a0);
    mg_omega = mg_omegac = 1.;
    double rb = s.resa = residual (a, b, res, data);
    for (i = 0; i < NITERMAX && (i < NITERMIN || s.resa > tolerance); i++) {
      mg_cycle (a, res, da, relax, data, nr, minlevel, grid->maxdepth);
      s.resa = residual (a, b, res, data);
      work += MG_CP(nr);
      if (s.resa > tolerance) {
	if (rb/s.resa < 1.2 && nr < 100) nr++;
	else if (rb/s.resa > 10 && nr > 2) nr--;
      }
      rb = s.resa;
    }
    s.i += i, s.nrelax = S->nrelax = nr, S->cycr += i;
    if (s.resa > tolerance) mg_retfail++;
    if (pid() == 0) {
      scalar v = a[0];
      fprintf (stderr, "mg: stock retry of %s (%s, from %s): %d cycles res %g -> %g,"
	       " stock %d cycles res %g, tolerance %g\n", v.name ? v.name : "?",
	       why == 1 ? "non-finite" : why == 2 ? "growth" : "unconverged", from,
	       i0, s.resb, rf, i, s.resa, tolerance), fflush (stderr);
    }
  }

  // measured costs, per cell (max over processes: one reduction per solve)
  double tm[4 + MG_NRMAX + 1];
  tm[0] = tpl, tm[1] = tkr, tm[2] = timer_elapsed (T0), tm[3] = tfb;
  for (int m = 0; m <= MG_NRMAX; m++)
    tm[4 + m] = tpc[m];
  mpi_all_reduce_array (tm, MPI_DOUBLE, MPI_MAX, 4 + MG_NRMAX + 1);
  S->tplain += tm[0]; S->tkry += tm[1]; S->ttot += tm[2]; S->tfb += tm[3];
  if (!stockmode)                                  // per cycle, for each nrelax used
    for (int m = 1; m <= MG_NRMAX; m++)
      if (npc[m] > 0 && tm[4 + m] > 0.) {
	double c1 = tm[4 + m]/npc[m]/ncell;
	S->tp[m] = S->tp[m] > 0. ? 0.8*S->tp[m] + 0.2*mg_clip (c1, S->tp[m]) : c1;
      }
  if (krylov && nkry > 0 && tm[1] > 0.) {
    double c1 = tm[1]/nkry/ncell;
    S->tk[nuse] = S->tk[nuse] > 0. ? 0.8*S->tk[nuse] + 0.2*mg_clip (c1, S->tk[nuse]) : c1;
  }
  if (kprobe) {                                    // probe block of the preconditioner
    /* every trial counts, failures included: total progress (log residual reduction by
       BiCGStab, clipped at the target, zero for no progress) over total time per cell
       (BiCGStab and, after a failure, the fallback it made necessary) */
    if (nkry > 0 && r1 > tolerance && tm[1] > 0.) {
      double pr = log (r1/(rkry > tolerance ? rkry : tolerance));
      if (!(pr > 0.)) pr = 0.;
      S->bsum[kslot] += pr, S->btm[kslot] += (tm[1] + tm[3])/ncell, S->bcnt[kslot]++;
    }
    if (++S->bpos > MG_BLK) {
      S->bpos = 0;
      if (S->bcnt[0] > 0 && S->bcnt[1] > 0 && S->btm[0] > 0. && S->btm[1] > 0. &&
	  S->bsum[1]/S->btm[1] > MG_MOVE*S->bsum[0]/S->btm[0])
	S->nrk = S->bn;
      else
	S->dir = - S->dir;
    }
  }
  if (oprobe) {
    /* efficiency of a weight: log reduction of every plain cycle summed over the block, divided
       by their total work (the convergence factor over the many cycles of a half block resolves
       small differences, which integer cycle counts of a few solves cannot do) */
    if (s.resb > tolerance && lwork > 0.)
      S->osum[oslot] += lred, S->owk[oslot] += lwork, S->ocnt[oslot]++, S->ocyc[oslot] += s.i;
    if (++S->opos > MG_OBLK) {
      S->opos = 0;
      /* with solves of one or two cycles nothing can be gained: no move, and the stock sweep */
      if (S->ocnt[0] > 0 && S->ocnt[1] > 0 && S->owk[0] > 0. && S->owk[1] > 0. &&
	  S->ocyc[0]/S->ocnt[0] >= 2. &&
	  S->osum[1]/S->owk[1] > MG_OMOVE*S->osum[0]/S->owk[0]) {
	if (S->opar) S->omegac = S->on;          // keep going in this direction
	else S->omega = S->on;
      }
      else
	S->odir[S->opar] = - S->odir[S->opar];
      if (S->ocnt[0] > 0 && S->ocyc[0]/S->ocnt[0] < 2.)
	S->omega = S->omegac = 1.;
    }
  }
  mg_omega = mg_omegac = 1.;
  S->n++; S->cyc += s.i; S->work += work;
  s.minlevel = minlevel;
  if (s.resa > tolerance) {
    scalar v = a[0];
    fprintf (ferr,
	     "src/poisson.h:%d: warning: convergence for %s not reached after %d iterations\n"
	     "  res: %g sum: %g nrelax: %d tolerance: %g\n", LINENO, v.name,
	     s.i, s.resa, s.sum, s.nrelax, tolerance), fflush (ferr);
  }
  if (!pres)
    delete (res), free (res);
  delete (da), free (da);
  if (a0)
    delete (a0), free (a0);
  return s;
}

/**
### Generic interface */

trace
mgstats mg_solve (scalar * a, scalar * b,
		  double (* residual) (scalar * a, scalar * b, scalar * res,
				       void * data),
		  void (* relax) (scalar * da, scalar * res, int depth,
				  void * data),
		  void * data = NULL,
		  int nrelax = 4,
		  scalar * res = NULL,
		  int minlevel = 0,
		  double tolerance = TOLERANCE)
{
  int mode = mg_mode();
  scalar * g0 = mg_guess0;
  mg_guess0 = NULL;
  if (!g0) mg_guess0_differs = true;
  if (mode) {
    int blk = 0;
    for (scalar s in a)
      if (s.block > 1) blk = 1;
    if (!blk)
      return mg_solve_auto (a, b, residual, relax, data, nrelax, res, minlevel,
			    tolerance, mode == 2, g0);
  }

  /**
  Stock algorithm (interpreter, GPUs, block fields, `mg_auto = 0`). */

  scalar * da = list_clone (a), * pres = res;
  if (!res)
    res = list_clone (b);
  for (int b = 0; b < nboundary; b++)
    for (scalar s in da)
      s.boundary[b] = s.boundary_homogeneous[b];
  mgstats s = {0};
  double sum = 0.;
  scalar rhs = b[0];
  foreach (reduction(+:sum))
    sum += rhs[];
  s.sum = sum;
  s.nrelax = nrelax > 0 ? nrelax : 4;
  double resb;
  resb = s.resb = s.resa = (* residual) (a, b, res, data);
  for (s.i = 0;
       s.i < NITERMAX && (s.i < NITERMIN || s.resa > tolerance);
       s.i++) {
    mg_cycle (a, res, da, relax, data,
	      s.nrelax,
	      minlevel,
	      grid->maxdepth);
    s.resa = (* residual) (a, b, res, data);
    if (s.resa > tolerance) {
      if (resb/s.resa < 1.2 && s.nrelax < 100)
	s.nrelax++;
      else if (resb/s.resa > 10 && s.nrelax > 2)
	s.nrelax--;
    }
    resb = s.resa;
  }
  s.minlevel = minlevel;
  if (s.resa > tolerance) {
    scalar v = a[0]; // fixme: should not be necessary
    fprintf (ferr,
	     "src/poisson.h:%d: warning: convergence for %s not reached after %d iterations\n"
	     "  res: %g sum: %g nrelax: %d tolerance: %g\n", LINENO, v.name,
	     s.i, s.resa, s.sum, s.nrelax, tolerance), fflush (ferr);
  }
  if (!pres)
    delete (res), free (res);
  delete (da), free (da);
  return s;
}

/**
## Application to the Poisson--Helmholtz equation

$$
\nabla\cdot (\alpha\nabla a) + \lambda a = b
$$
The operator is entirely defined by its face coefficient (`POISSON_C`, here $\alpha$) and
no explicit part; the relaxation and the residual below are both derived from it. */

struct Poisson {
  scalar a, b;
  (const) face vector alpha;
  (const) scalar lambda;
  double tolerance;
  int nrelax, minlevel;
  scalar * res;
#if EMBED
  double (* embed_flux) (Point, scalar, vector, double *);
#endif
};

#define POISSON_C(o) (alpha.x[o])

static void relax (scalar * al, scalar * bl, int l, void * data)
{
  scalar a = al[0], b = bl[0];
  struct Poisson * p = (struct Poisson *) data;
  MG_OPREP;
  (const) face vector alpha = p->alpha;
  (const) scalar lambda = p->lambda;
#if JACOBI
  scalar c[];
#else
  scalar c = a;
#endif
#if GAUSS_SEIDEL || _GPU
  for (int parity = 0; parity < 2; parity++)
    foreach_level_or_leaf (l, nowarning)
#if dimension == 2
      if (level == 0 || ((point.i + parity) % 2) != (point.j % 2))
#elif dimension == 3
      if (level == 0 || ((point.i + point.j + point.k + parity) % 2))
#endif
#else
  foreach_level_or_leaf (l, nowarning)
#endif
  {
    /* the relaxation with beta = 1, in stock's evaluation order (sums started from the right-hand
       side and the diagonal, then n/d): same numbers as stock, and the cheapest order */
    double n = - sq(Delta)*b[], d = - lambda[]*sq(Delta);
    foreach_dimension()
      MG_STENCIL0 (n, d, POISSON_C, a[1], a[-1]);
#if EMBED
    /* the embedded-boundary flux is part of the two sums, as in stock: folding it into b and
       lambda instead gives the same numbers but is slower */
    if (p->embed_flux) {
      double ce, e = p->embed_flux (point, a, alpha, &ce);
      n -= ce*sq(Delta), d += e*sq(Delta);
    }
    if (!d)
      c[] = 0., b[] = 0.;
    else
#endif // EMBED
    {
      double v = n/d;
      if (!_o1) {                                  // over-relaxation: never in stock mode
	bool k = false;
	foreach_dimension()
	  MG_CJUMPED (k, POISSON_C);
	v = a[] + (k ? _omc : _om)*(v - a[]);
      }
      c[] = v;
    }
  }
#if JACOBI
  foreach_level_or_leaf (l)
    a[] = (a[] + 2.*c[])/3.;
#endif
#if TRASH
  scalar a1[];
  foreach_level_or_leaf (l)
    a1[] = a[];
  trash ({a});
  foreach_level_or_leaf (l)
    a[] = a1[];
#endif
}

static double residual (scalar * al, scalar * bl, scalar * resl, void * data)
{
  scalar a = al[0], b = bl[0], res = resl[0];
  struct Poisson * p = (struct Poisson *) data;
  (const) face vector alpha = p->alpha;
  (const) scalar lambda = p->lambda;
  double maxres = 0.;
#if TREE
  /* conservative coarse/fine discretisation (2nd order) */
  face vector g[];
  foreach_face()
    g.x[] = MG_FLUXG (POISSON_C, face_gradient_x (a, 0), 0);
#endif
  /* stock arithmetic, operation for operation (residuals bitwise equal to stock's: same
     convergence decisions and same printed residuals) */
  foreach (reduction(max:maxres), nowarning) {
    double r = b[] - lambda[]*a[];
    foreach_dimension()
#if TREE
      r -= (g.x[1] - g.x[])/Delta;
#else // "naive" discretisation (only 1st order on trees)
      r += (MG_FLUXG (POISSON_C, face_gradient_x (a, 0), 0) -
	    MG_FLUXG (POISSON_C, face_gradient_x (a, 1), 1))/Delta;
#endif
#if EMBED
    if (p->embed_flux) {
      double c, e = p->embed_flux (point, a, alpha, &c);
      r += c + e*a[];
    }
#endif // EMBED
    res[] = r;
    if (fabs (r) > maxres)
      maxres = fabs (r);
    else if (r != r)           // NaN (comparisons ignore it): never converged
      maxres = HUGE;
  }
  return maxres;
}

/* q = L a: the residual above with b = 0, negated, in one pass and without reduction */
static void apply_poisson (scalar * al, scalar * ql, void * data)
{
  scalar a = al[0], q = ql[0];
  struct Poisson * p = (struct Poisson *) data;
  (const) face vector alpha = p->alpha;
  (const) scalar lambda = p->lambda;
#if TREE
  face vector g[];
  foreach_face()
    g.x[] = MG_FLUXG (POISSON_C, face_gradient_x (a, 0), 0);
#endif
  foreach (nowarning) {
    double r = 0. - lambda[]*a[];
    foreach_dimension()
#if TREE
      r -= (g.x[1] - g.x[])/Delta;
#else
      r += (MG_FLUXG (POISSON_C, face_gradient_x (a, 0), 0) -
	    MG_FLUXG (POISSON_C, face_gradient_x (a, 1), 1))/Delta;
#endif
#if EMBED
    if (p->embed_flux) {
      double c, e = p->embed_flux (point, a, alpha, &c);
      r += c + e*a[];
    }
#endif // EMBED
    q[] = - r;
  }
}

/**
## User interface */

trace
mgstats poisson (scalar a, scalar b,
		 (const) face vector alpha = {{-1}},
		 (const) scalar lambda = {-1},
		 double tolerance = 0.,
		 int nrelax = 4,
		 int minlevel = 0,
		 scalar * res = NULL,
		 double (* flux) (Point, scalar, vector, double *) = NULL)
{
  if (alpha.x.i < 0)
    alpha[] = {1.,1.,1.};
  if (lambda.i < 0)
    lambda[] = 0.;
  restriction ({alpha,lambda});
  double defaultol = TOLERANCE;
  if (tolerance)
    TOLERANCE = tolerance;
  struct Poisson p = {a, b, alpha, lambda, tolerance, nrelax, minlevel, res };
#if EMBED
  if (!flux && a.boundary[embed] != symmetry)
    p.embed_flux = embed_flux;
  else
    p.embed_flux = flux;
#endif // EMBED
  mg_register_op (residual, apply_poisson, MG_NULL_TEST, 1);
  mgstats s = mg_solve ({a}, {b}, residual, relax, &p,
			nrelax, res, max(1, minlevel));
  if (tolerance)
    TOLERANCE = defaultol;
  return s;
}

trace
mgstats project (face vector uf, scalar p,
		 (const) face vector alpha = unityf,
		 double dt = 1.,
		 int nrelax = 4)
{
  scalar div[];
  foreach() {
    div[] = 0.;
    foreach_dimension()
      div[] += uf.x[1] - uf.x[];
    div[] /= dt*Delta;
  }
  mgstats mgp = poisson (p, div, alpha,
			 tolerance = TOLERANCE/sq(dt), nrelax = nrelax);
  foreach_face()
    uf.x[] -= dt*alpha.x[]*face_gradient_x (p, 0);
  return mgp;
}
