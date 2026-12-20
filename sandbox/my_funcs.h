// my_funcs.h -- tagging of droplets/bubbles and the interface output it writes. Include it after
// fractions.h, curvature.h (tension.h), tag.h and sandbox/facets_output.h (plic_buffer). Contents:
//   1. output_iface    interface/iface_<i>.bin: full PLIC + thin gas structures, written by
//                      countDropsBubble_app (reuses its tags, volumes, areas, curvature)
//   2. countDropsBubble_app   tagging of droplets/bubbles: tagging/*.out every step, and the interface
//                      file when its last argument is a file name
// Readers: python_scripts/read_iface.py (iface), python_scripts/tracking_* (tagging).
// Tests: validation/run_all.sh.

//
// Relative tolerance for the untagged (orphan) volume/area warning in
// countDropsBubble_app. Can be overridden before including this file.
#ifndef ORPHAN_TOL
# define ORPHAN_TOL 1e-6
#endif
//
// Axisymmetric runs (axi.h), dv() is the
// volume per radian, and the interface area and the error estimates are
// weighted in the same way. Volume, area and volume errors are written
// multiplied by 2 pi (values of the 3D DPS), the centroid and the velocity
// of each DPS lie on the axis (y = 0), and the curvature of an interface
// cell is bounded with the 3D value D - 1 = 2.
#if AXI
# define AXI_FACTOR (2.*pi)
# define D_PHYS 3.
#else
# define AXI_FACTOR 1.
# define D_PHYS dimension
#endif
//

// ============================================================
// 1. interface output with thin gas structures: output_iface
// ============================================================
// Run-time diagnostics of thin gas structures (threads, necks, ligaments) for the sub-Hinze analysis
// (hit_tex/pb_hit.tex, measurements M6, M9, M10 and the local pressure of M7).
//
// ============================================================
// countDropsBubble_app (..., p, name): with name != NULL, ONE binary file per printed step
// (e.g. "interface/iface_000909250.bin"), written by the tagging itself so that its gas tags, region
// volumes/areas and curvature are reused (no tag/curvature/area pass here):
//   header = int32 istep, float64 t, int32 nplic, int32 nthin, int32 NPLIC, int32 NTHIN   (28 bytes)
//   then nplic x NPLIC float32 : every interfacial cell: PLIC centroid x y z, unit normal gas -> liquid,
//                             area (plic_buffer), cell velocity ux uy uz (iface_plic_buffer)
//   then nthin x NTHIN float32 : one sample per interfacial cell that belongs to a THIN gas structure:
//   - the height-function curvature is defined and the local radius 1/|kb| < thin_rmax
//     (global, default 0 -> THIN_CELLS * Delta_min, THIN_CELLS = 24), kb = - kappa(c) (positive for a convex bubble:
//     cylinder of radius a -> ~1/a, sphere -> 4/d);
//   - and the cell is not on a (near-)sphere: EITHER its region is not spherical, sphericity
//     psi_j = pi d_j^2 / A_j < THIN_PSI (d_j volume-equivalent diameter, A_j interface area of the
//     region; sphere 1, 2:1 spheroid 0.93, free ligament of length 10 a ~0.64), OR the cell is much
//     more curved than the region's sphere, kb > THIN_KSPH * 4 / d_j (thread on a big body).
// So isolated (near-)spherical bubbles are excluded; threads, necks, ligaments (free or attached)
// are kept. (Curvature alone cannot do it: a short free thread has kb d_j ~ 4, as a sphere;
// sphericity alone cannot either: a big bubble with a short thread has psi ~ 0.9.)
// Region ids: the tags of countDropsBubble_app itself, with its owner rule for interfacial cells,
// so id j (1-based) = column 2 of tagging/bubbles_f1.out + 1 at this istep.
// 2D / axi (validation runs): (x, y) = (axis, radius), z = 0; area = ring area 2 pi y L in axi;
// gradient zz = hoop strain u_r/r in axi. (The PLIC block keeps plic_buffer: segment length.)
// Thin sample columns:
//   0-2   PLIC centroid x, y, z
//   3-5   unit normal, gas -> liquid
//   6     facet area
//   7     kb (bubble-convex mean curvature, 1/length)
//   8     Delta (cell size)
//   9     region id j (1-based, as tagging)
//   10-12 velocity u (cell)
//   13-21 velocity gradient du_i/dx_k (centred, cell), order xx xy xz yx yy yz zx zy zz
//   22    pressure p in the cell
//   23    pressure 2 cells into the liquid along the dominant normal axis (local liquid pressure)
// (region volume, centroid, velocity: tagging/bubbles_f1.out, row j at this istep; not repeated here)
// Thread axis, radius profile r(s), neck radius and its time history, tip position, taper and the
// axial strain e.(grad u).e follow in post-processing (python_scripts/read_iface.py).
// Serial: stdio; MPI: collective MPI-IO into one file. Reader: python_scripts/read_iface.py.
// ============================================================
#ifndef THIN_CELLS
# define THIN_CELLS 24.  // keep structures with local radius < THIN_CELLS * Delta_min (We 6: threads up to ~22 dx)
#endif
#ifndef THIN_PSI
# define THIN_PSI 0.9    // keep regions with sphericity pi d^2 / A below this
#endif
#ifndef THIN_KSPH
# define THIN_KSPH 1.5   // or keep cells with kb > THIN_KSPH * (sphere curvature 4 / d_j)
#endif
double thin_rmax = 0.;   // keep local radius 1/|kb| < thin_rmax; 0: THIN_CELLS * Delta_min
#define NTHIN 24
#define NPLIC 10

// plic_buffer (7 floats per interfacial cell, sandbox/facets_output.h) + the cell velocity: same
// cells, same foreach(serial) order, so row k of both loops is the same cell.
static float * iface_plic_buffer (scalar c, vector u, int *nk)
{
  int k7 = 0;
  float * b7 = plic_buffer (c, &k7);
  float * b = k7 > 0 ? malloc (NPLIC*k7*sizeof(float)) : NULL;
  int k = 0;
  foreach(serial)
    if (c[] > 1e-6 && c[] < 1. - 1e-6 && b) {
      assert (k < k7);
      for (int q = 0; q < 7; q++)
        b[NPLIC*k + q] = b7[7*k + q];
      b[NPLIC*k + 7] = u.x[];
      b[NPLIC*k + 8] = u.y[];
#if dimension > 2
      b[NPLIC*k + 9] = u.z[];
#else
      b[NPLIC*k + 9] = 0.;
#endif
      k++;
    }
  assert (k == k7);
  free (b7);
  *nk = k;
  return b;
}

// Thin samples from the gas tags of countDropsBubble_app (passed by output_iface):
// m = tags (operators for tags set), n = number of regions, vol/area = per-region volume and interface
// area (reduced over MPI; per radian in AXI), kappa = curvature of c. Nothing is recomputed here.
static float * thin_buffer (scalar c, vector u, scalar p, scalar m, int n,
                            const double * vol, const double * area, scalar kappa, int *nk_out)
{
  double dmin = L0/(1 << grid->maxdepth);
  double kthin = 1./(thin_rmax > 0. ? thin_rmax : THIN_CELLS*dmin);

  // pass 1: count, pass 2: fill
  int nk = 0;
  foreach (serial)
    if (c[] > 1e-6 && c[] < 1. - 1e-6 && kappa[] != nodata && fabs(kappa[]) > kthin)
      nk++;
  float * buf = (nk > 0) ? malloc (NTHIN*nk*sizeof(float)) : NULL;
  int k = 0;
  foreach (serial)
    if (c[] > 1e-6 && c[] < 1. - 1e-6 && kappa[] != nodata && fabs(kappa[]) > kthin && buf) {
      coord nb = interface_normal (point, c), pc;
#if dimension == 2
      nb.z = 0.;
#endif
      double alpha = plane_alpha (c[], nb);
      double Ac = pow (Delta, dimension - 1)*plane_area_center (nb, alpha, &pc);
#if dimension == 2
      pc.z = 0.;
#endif
      // region (1-based, 0 = none): the tag nearest to the PLIC centroid in the 3x3(x3) stencil,
      // the owner rule of the interface loop of tagging
      coord oi = {x + pc.x*Delta, y + pc.y*Delta, z + pc.z*Delta};
      int j = 0;
      double d2min = HUGE;
      foreach_neighbor(1)
        if (m[] > 0 && (int) m[] <= n) {
          double d2 = sq(x - oi.x) + sq(y - oi.y) + sq(z - oi.z);
          if (d2 < d2min) d2min = d2, j = (int) m[];
        }
      double kb = - kappa[];
      double dj = j ? cbrt (6.*AXI_FACTOR*vol[j - 1]/pi) : 0.;
      double Aj = j ? AXI_FACTOR*area[j - 1] : 0.;
      if (j && Aj > 0. && (pi*sq(dj)/Aj < THIN_PSI || kb*dj > 4.*THIN_KSPH)) {
      double nn = sqrt (sq(nb.x) + sq(nb.y) + sq(nb.z));
      coord ng = {nn > 0. ? - nb.x/nn : 0., nn > 0. ? - nb.y/nn : 0., nn > 0. ? - nb.z/nn : 0.};
      float * r = buf + NTHIN*k;
      r[0] = x + pc.x*Delta, r[1] = y + pc.y*Delta, r[2] = z + pc.z*Delta;
#if AXI
      Ac *= 2.*pi*r[1];     // ring area (x = axis, y = radius)
#endif
      r[3] = ng.x, r[4] = ng.y, r[5] = ng.z;
      r[6] = Ac;
      r[7] = kb;
      r[8] = Delta;
      r[9] = j;
#if dimension == 2
      // 2D / axi: (x, y) = (axis, radius); the 3x3 layout is kept, out-of-plane terms 0 except the axi
      // hoop strain u_r/r in zz (so that the trace is div u in both cases)
      r[10] = u.x[], r[11] = u.y[], r[12] = 0.;
      r[13] = (u.x[1] - u.x[-1])/(2.*Delta);
      r[14] = (u.x[0,1] - u.x[0,-1])/(2.*Delta);
      r[15] = 0.;
      r[16] = (u.y[1] - u.y[-1])/(2.*Delta);
      r[17] = (u.y[0,1] - u.y[0,-1])/(2.*Delta);
      r[18] = r[19] = r[20] = 0.;
#if AXI
      r[21] = u.y[]/max(y, Delta/2.);
#else
      r[21] = 0.;
#endif
      r[22] = p[];
      if (fabs(ng.x) >= fabs(ng.y))
        r[23] = ng.x > 0. ? p[2] : p[-2];
      else
        r[23] = ng.y > 0. ? p[0,2] : p[0,-2];
#else
      r[10] = u.x[], r[11] = u.y[], r[12] = u.z[];
      r[13] = (u.x[1] - u.x[-1])/(2.*Delta);
      r[14] = (u.x[0,1] - u.x[0,-1])/(2.*Delta);
      r[15] = (u.x[0,0,1] - u.x[0,0,-1])/(2.*Delta);
      r[16] = (u.y[1] - u.y[-1])/(2.*Delta);
      r[17] = (u.y[0,1] - u.y[0,-1])/(2.*Delta);
      r[18] = (u.y[0,0,1] - u.y[0,0,-1])/(2.*Delta);
      r[19] = (u.z[1] - u.z[-1])/(2.*Delta);
      r[20] = (u.z[0,1] - u.z[0,-1])/(2.*Delta);
      r[21] = (u.z[0,0,1] - u.z[0,0,-1])/(2.*Delta);
      r[22] = p[];
      // liquid side: 2 cells along the dominant component of the gas -> liquid normal
      double ax = fabs(ng.x), ay = fabs(ng.y), az = fabs(ng.z);
      if (ax >= ay && ax >= az)
        r[23] = ng.x > 0. ? p[2] : p[-2];
      else if (ay >= az)
        r[23] = ng.y > 0. ? p[0,2] : p[0,-2];
      else
        r[23] = ng.z > 0. ? p[0,0,2] : p[0,0,-2];
#endif
      k++;
      }
    }
  *nk_out = k;
  return buf;
}

#ifdef _MPI
// Plain C (no Basilisk constructs): qcc does not parse MPI types and warns here; harmless.
// Writes the two blocks of every rank collectively: PLIC block (all ranks, in rank order),
// then thin block (all ranks, in rank order).
static void iface_write_mpi (const char *name, int istep, double tt,
                             float *bp, int kp, float *bt, int kt, long long tot[2])
{
  MPI_File fh;
  int rank;
  MPI_Comm_rank (MPI_COMM_WORLD, &rank);
  MPI_File_open (MPI_COMM_WORLD, (char *) name, MPI_MODE_CREATE | MPI_MODE_WRONLY,
                 MPI_INFO_NULL, &fh);
  MPI_File_set_size (fh, 0);
  long long kl[2] = {kp, kt}, before[2] = {0, 0};
  MPI_Exscan (kl, before, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0)
    before[0] = before[1] = 0;                 // MPI_Exscan leaves rank 0 undefined
  MPI_Allreduce (kl, tot, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  const long long head = 5*sizeof(int) + sizeof(double);
  if (rank == 0) {
    char h[5*sizeof(int) + sizeof(double)];
    int np = (int) tot[0], nt = (int) tot[1], npl = NPLIC, nfl = NTHIN;
    memcpy (h, &istep, sizeof(int));
    memcpy (h + sizeof(int), &tt, sizeof(double));
    memcpy (h + sizeof(int) + sizeof(double), &np, sizeof(int));
    memcpy (h + 2*sizeof(int) + sizeof(double), &nt, sizeof(int));
    memcpy (h + 3*sizeof(int) + sizeof(double), &npl, sizeof(int));
    memcpy (h + 4*sizeof(int) + sizeof(double), &nfl, sizeof(int));
    MPI_File_write_at (fh, 0, h, (int) head, MPI_BYTE, MPI_STATUS_IGNORE);
  }
  MPI_Offset o1 = head + before[0]*NPLIC*(long long) sizeof(float);
  MPI_Offset o2 = head + tot[0]*NPLIC*(long long) sizeof(float) + before[1]*NTHIN*(long long) sizeof(float);
  MPI_File_write_at_all (fh, o1, bp, NPLIC*kp, MPI_FLOAT, MPI_STATUS_IGNORE);
  MPI_File_write_at_all (fh, o2, bt, NTHIN*kt, MPI_FLOAT, MPI_STATUS_IGNORE);
  MPI_File_close (&fh);
}
#endif

// Writes the file `name` from the tags of countDropsBubble_app (called by it, see its last argument):
// m = gas tags (tag operators set), n = number of regions, vol/area per region (reduced; per radian in
// AXI), kappa = curvature of c. Global PLIC / thin counts of the last file in iface_n.
long long iface_n[2] = {-1, -1};
// iface_plic = 0: the file has no PLIC block (nplic = 0); the thin block is written as usual
int iface_plic = 1;

void output_iface (const char * name, int istep, scalar c, vector u, scalar p,
                   scalar m, int n, const double * vol, const double * area, scalar kappa)
{
  int kp = 0, kt = 0;
  float * bp = iface_plic ? iface_plic_buffer (c, u, &kp) : NULL;
  float * bt = thin_buffer (c, u, p, m, n, vol, area, kappa, &kt);
#ifdef _MPI
  iface_write_mpi (name, istep, t, bp, kp, bt, kt, iface_n);
#else
  iface_n[0] = kp, iface_n[1] = kt;
  FILE * fp = fopen (name, "wb");
  if (!fp)
    perror (name);
  else {
    int npl = NPLIC, nfl = NTHIN;
    fwrite (&istep, sizeof(int), 1, fp);
    fwrite (&t, sizeof(double), 1, fp);
    fwrite (&kp, sizeof(int), 1, fp);
    fwrite (&kt, sizeof(int), 1, fp);
    fwrite (&npl, sizeof(int), 1, fp);
    fwrite (&nfl, sizeof(int), 1, fp);
    if (kp > 0)
      fwrite (bp, sizeof(float), NPLIC*kp, fp);
    if (kt > 0)
      fwrite (bt, sizeof(float), NTHIN*kt, fp);
    fclose (fp);
  }
#endif
  free (bp);
  free (bt);
}
// ============================================================
// 2. tagging: countDropsBubble_app
// ============================================================
static void restriction_tag_max (Point point, scalar s) {
  double m = 0.;
  foreach_child()
    if (s[] > m) m = s[];
  s[] = m;
}
//
// Returns the (0-based) index of the tag of m carried by the closest
// tagged cell in the 3x3(x3) neighbourhood, or -1 if there is none.
static int nearest_tag (Point point, scalar m, int n)
{
  coord o = {x, y, z};
  double dmin = HUGE;
  int tag = 0;
  foreach_neighbor(1)
    if (m[] > 0 && (int)m[] <= n) {
      double d2 = sq(x - o.x) + sq(y - o.y) + sq(z - o.z);
      if (d2 < dmin) {
        dmin = d2;
        tag = (int)m[];
      }
    }
  return tag - 1;
}
//
// ============================================================
// Per-DPS interface curvature statistics (height-function kappa of
// curvature.h), accumulated over the interfacial cells owned by each DPS.
// Sign: positive for a convex DPS (sphere of radius R: kappa = 2/R for both
// droplets and bubbles; bubble values are -kappa(c) since c is the liquid).
// Output, 8 columns per DPS:
//   kmax, x, y, z of the cell with kmax  (thin neck: kmax ~ 1/r_neck),
//   kmin, area-weighted mean kappa, area-weighted rms kappa,
//   fraction of the interface area with |kappa| Delta > KAPPA_HI
//   (only cells where kappa is defined enter the means; kmax = kmin = 0
//    and the means are 0 if no cell of the DPS has a defined kappa).
// ============================================================
#ifndef KAPPA_HI
# define KAPPA_HI 0.3
#endif
typedef struct {
  double *kmax, *kmin, *ks, *kq, *akap, *ahi, *px, *py, *pz;
} KStats;

static int kstats_alloc (KStats *s, int n)
{
  s->kmax = s->kmin = s->ks = s->kq = s->akap = s->ahi = s->px = s->py = s->pz = NULL;
  if (n <= 0)
    return 1;
  s->kmax = malloc(n*sizeof(double)); s->kmin = malloc(n*sizeof(double));
  s->ks   = calloc(n, sizeof(double)); s->kq   = calloc(n, sizeof(double));
  s->akap = calloc(n, sizeof(double)); s->ahi  = calloc(n, sizeof(double));
  s->px   = calloc(n, sizeof(double)); s->py   = calloc(n, sizeof(double));
  s->pz   = calloc(n, sizeof(double));
  if (!s->kmax || !s->kmin || !s->ks || !s->kq || !s->akap || !s->ahi ||
      !s->px || !s->py || !s->pz)
    return 0;
  for (int j = 0; j < n; j++) {
    s->kmax[j] = -HUGE;
    s->kmin[j] =  HUGE;
  }
  return 1;
}

static void kstats_free (KStats *s)
{
  free(s->kmax); free(s->kmin); free(s->ks); free(s->kq);
  free(s->akap); free(s->ahi); free(s->px); free(s->py); free(s->pz);
}

static void kstats_add (KStats *s, int q, double k, double Ac, double Delta_, coord oi)
{
  if (k > s->kmax[q]) {
    s->kmax[q] = k;
    s->px[q] = oi.x; s->py[q] = oi.y; s->pz[q] = oi.z;
  }
  if (k < s->kmin[q])
    s->kmin[q] = k;
  s->ks[q]   += Ac*k;
  s->kq[q]   += Ac*k*k;
  s->akap[q] += Ac;
  if (fabs(k)*Delta_ > KAPPA_HI)
    s->ahi[q] += Ac;
}

static void kstats_reduce (KStats *s, int n)
{
#ifdef _MPI
  if (n <= 0)
    return;
  // location of the maximum: the owning rank keeps it, the others zero it
  struct { double v; int r; } *loc = malloc(n*sizeof(*loc));
  for (int j = 0; j < n; j++) {
    loc[j].v = s->kmax[j];
    loc[j].r = pid();
  }
  MPI_Allreduce(MPI_IN_PLACE, loc, n, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
  for (int j = 0; j < n; j++) {
    s->kmax[j] = loc[j].v;
    if (loc[j].r != pid())
      s->px[j] = s->py[j] = s->pz[j] = 0.;
  }
  free(loc);
  MPI_Allreduce(MPI_IN_PLACE, s->px,   n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, s->py,   n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, s->pz,   n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, s->kmin, n, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, s->ks,   n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, s->kq,   n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, s->akap, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, s->ahi,  n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
}

// writes the 8 columns (leading space, no newline); area = total DPS area
static void kstats_fprint (FILE *fp, KStats *s, int j, double area)
{
  int ok = s->akap[j] > 0.;
  fprintf(fp, " %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e",
          ok ? s->kmax[j] : 0., s->px[j], s->py[j], s->pz[j],
          ok ? s->kmin[j] : 0.,
          ok ? s->ks[j]/s->akap[j] : 0.,
          ok ? sqrt(s->kq[j]/s->akap[j]) : 0.,
          area > 0. ? s->ahi[j]/area : 0.);
}
//
//
// ============================================================
// countDropsBubble_app
// Formulation:
//  - sub-threshold interfacial volume attributed with nearest_tag
//  - first-order and blended (curvature-based) volume error estimates
//  - centroid error estimate: first-moment bound
// All error estimates are written WITHOUT calibration constants, i.e.
// they are uncalibrated estimates: multiply by C_V (volume)
// or C_X (position) in post-processing.
// Local interface error:
//   |delta_c| = Delta*min(|kappa_c| Delta, D - 1),
//   with |kappa_c| Delta replaced by D - 1 where kappa is nodata.
// Output columns (0-based) in name_2 / name_3 (only what the tracking uses):
//   0 t, 1 istep, 2 j, 3 V, 4 A, 5-7 centroid, 8-10 velocity,
//   11 dx max, 12 dV_err (first order), 13 dV_err (blended),
//   14 dX_err = (1/V) sum A_c |delta_c| |x_c - x_i|,
//   15 extent = max over the interfacial cells of |x_c - x_i| + sqrt(D)/2 Delta,
//      i.e. the radius of the smallest sphere centred at the centroid
//      that contains the DPS (contact test of the tracking)
//   16-21 central second moments per unit volume, (1/V) sum vol (x_i - xc_i)(x_j - xc_j):
//      xx, yy, zz, xy, xz, yz (sphere of radius R: xx = yy = zz = R^2/5)
//   22-29 curvature statistics (see KStats above): kmax, x, y, z of kmax,
//      kmin, mean kappa, rms kappa, area fraction with |kappa| Delta > KAPPA_HI
//   Centroid, moments, dX_err and extent are periodic-aware: track with --centroids periodic.
// ============================================================
//
// iface_name != NULL: also writes the interface file iface_name (output_iface, section 5) from the
// gas tags, volumes, areas and curvature computed here; p is sampled there. NULL: tagging only.
// Periodic-aware geometry: each region gets a reference point r (circular mean of its cells along
// periodic directions); centroid = r + sum vol pmi(x - r) / V, exact if the region spans < L0/2 around r.
// All distances to the centroid are minimum images (pmi).
static inline double pmi (double d, bool per) { return per ? d - L0*round(d/L0) : d; }
static inline double pwrap (double x, double x0, bool per) { return per ? x - L0*floor((x - x0)/L0) : x; }

void countDropsBubble_app (char *name_1, char *name_2, char *name_3,
                           int istep, scalar c, vector u, scalar p, const char * iface_name) {

  iface_n[0] = iface_n[1] = -1;

  scalar m1 = new scalar; // droplets
  scalar m2 = new scalar; // bubbles

  foreach() {
    m1[] = (c[] >= 0.5);
    m2[] = (c[] <  0.5);
  }

  int n1 = tag(m1);
  int n2 = tag(m2);

  for (scalar s in {m1, m2}) {
    s.restriction  = restriction_tag_max; // parent takes a (nonzero) child tag
    s.prolongation = refine_injection;    // halo children inherit the coarse leaf's tag
  }
  boundary ({m1, m2}); // redo restriction + halos with the new operators (also fills MPI ghosts)

  // Volume information
  double *v1 = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *v2 = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // centroid information
  double *c1x = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *c1y = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *c1z = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;

  double *c2x = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *c2y = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *c2z = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // Velocity information
  double *u1x = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *u1y = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *u1z = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;

  double *u2x = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *u2y = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *u2z = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // circular sums q (cos, sin per direction), reference r, first moments f about r
  bool per[3] = {Period.x, Period.y, Period.z};
  double org[3] = {X0, Y0, Z0};
  double *q1 = (n1 > 0) ? calloc(6*n1, sizeof(double)) : NULL, *q2 = (n2 > 0) ? calloc(6*n2, sizeof(double)) : NULL;
  double *r1 = (n1 > 0) ? calloc(3*n1, sizeof(double)) : NULL, *r2 = (n2 > 0) ? calloc(3*n2, sizeof(double)) : NULL;
  double *f1 = (n1 > 0) ? calloc(3*n1, sizeof(double)) : NULL, *f2 = (n2 > 0) ? calloc(3*n2, sizeof(double)) : NULL;

  // Interfacial area
  double *area1 = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *area2 = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  
  // Volume errors - first order
  double *dA1_1 = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *dA2_1 = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // Volume errors - blended
  double *dA1_2 = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *dA2_2 = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // Centroid position error: sum A_c |delta_c| |x_c - x_i|
  double *xe1 = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *xe2 = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // Extent: max |x_c - x_i| + sqrt(D)/2 Delta over the interfacial cells
  double *ext1 = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *ext2 = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // AMR/grid information
  double *dx1_max = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;

  double *dx2_max = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // Central second moments (volume weighted): sum vol (x_i - xc_i)(x_j - xc_j)
  double *s1xx = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *s1yy = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *s1zz = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *s1xy = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *s1xz = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;
  double *s1yz = (n1 > 0) ? calloc(n1, sizeof(double)) : NULL;

  double *s2xx = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *s2yy = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *s2zz = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *s2xy = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *s2xz = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;
  double *s2yz = (n2 > 0) ? calloc(n2, sizeof(double)) : NULL;

  // Interface curvature statistics
  KStats k1s, k2s;
  int kok = kstats_alloc(&k1s, n1) & kstats_alloc(&k2s, n2);

  // Allocation check: decided collectively so all ranks leave together (no MPI deadlock)
  int alloc_ok = kok && !((n1 > 0 && (!q1 || !r1 || !f1 || !v1 || !c1x || !c1y || !c1z || !u1x || !u1y || !u1z || !area1 ||
                  !dA1_1 || !dA1_2 || !dx1_max || !xe1 || !ext1 ||
                  !s1xx || !s1yy || !s1zz || !s1xy || !s1xz || !s1yz)) ||
      (n2 > 0 && (!q2 || !r2 || !f2 || !v2 || !c2x || !c2y || !c2z || !u2x || !u2y || !u2z || !area2 ||
                  !dA2_1 || !dA2_2 || !dx2_max || !xe2 || !ext2 ||
                  !s2xx || !s2yy || !s2zz || !s2xy || !s2xz || !s2yz)));

  if (!alloc_ok) {
    fprintf(stderr, "countDropsBubble_app: allocation failed on pid %d\n", pid());
    fflush(stderr);
  }
#ifdef _MPI
  MPI_Allreduce(MPI_IN_PLACE, &alloc_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif

  if (!alloc_ok) {

    free(v1); free(v2);
    free(q1); free(q2); free(r1); free(r2); free(f1); free(f2);

    free(c1x); free(c1y); free(c1z);
    free(c2x); free(c2y); free(c2z);

    free(u1x); free(u1y); free(u1z);
    free(u2x); free(u2y); free(u2z);
    
    free(area1); free(area2);
    free(dA1_1); free(dA2_1);
    free(dA1_2); free(dA2_2);

    free(dx1_max);

    free(dx2_max);

    free(xe1); free(xe2);
    free(ext1); free(ext2);

    free(s1xx); free(s1yy); free(s1zz); free(s1xy); free(s1xz); free(s1yz);
    free(s2xx); free(s2yy); free(s2zz); free(s2xy); free(s2xz); free(s2yz);
    kstats_free(&k1s); kstats_free(&k2s);

    delete({m1, m2});
    return;
  }

  // Loops to compute volumetric quantities.
  // The tags are built with the c = 0.5 threshold (robust topology), but
  // interfacial cells on the "wrong" side of 0.5 still hold VOF volume of
  // the other phase. Their contribution is given to the closest tagged
  // neighbour so that the full VOF volume is accounted for. Without this,
  // the missing volume scales like A*Delta, i.e. a first-order error.
  double orphan1 = 0., orphan2 = 0.; // volume with no tagged neighbour
  foreach(serial) {
    coord o = {x, y, z};

    // droplets: every cell with c > 0
    if (c[] > 0.) {
      int j = (m1[] > 0) ? (int)m1[] - 1 : nearest_tag (point, m1, n1);
      double vol = dv()*c[];
      if (j >= 0 && j < n1) {
        v1[j]  += vol;

        c1x[j] += vol*o.x;
        c1y[j] += vol*o.y;
        c1z[j] += vol*o.z;
        {
          double oo[3] = {o.x, o.y, o.z};
          for (int k = 0; k < 3; k++)
            if (per[k]) {
              double th = 2.*pi*(oo[k] - org[k])/L0;
              q1[6*j + 2*k] += vol*cos(th); q1[6*j + 2*k + 1] += vol*sin(th);
            }
        }

        u1x[j] += vol*u.x[];
        u1y[j] += vol*u.y[];
        u1z[j] += vol*u.z[];

        if (m1[] > 0) // largest cell size over the tagged cells
          dx1_max[j] = max(dx1_max[j], Delta);
      }
      else
        orphan1 += vol;
    }

    // bubbles: every cell with c < 1
    if (c[] < 1.) {
      int j = (m2[] > 0) ? (int)m2[] - 1 : nearest_tag (point, m2, n2);
      double vol = dv()*(1. - c[]);
      if (j >= 0 && j < n2) {
        v2[j]  += vol;

        c2x[j] += vol*o.x;
        c2y[j] += vol*o.y;
        c2z[j] += vol*o.z;
        {
          double oo[3] = {o.x, o.y, o.z};
          for (int k = 0; k < 3; k++)
            if (per[k]) {
              double th = 2.*pi*(oo[k] - org[k])/L0;
              q2[6*j + 2*k] += vol*cos(th); q2[6*j + 2*k + 1] += vol*sin(th);
            }
        }

        u2x[j] += vol*u.x[];
        u2y[j] += vol*u.y[];
        u2z[j] += vol*u.z[];

        if (m2[] > 0) // largest cell size over the tagged cells
          dx2_max[j] = max(dx2_max[j], Delta);
      }
      else
        orphan2 += vol;
    }
  }
#ifdef _MPI
  MPI_Allreduce(MPI_IN_PLACE, &orphan1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &orphan2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

  // The centroid error estimates need each droplet's centroid inside the
  // interface loop, so volume and centroid moments are reduced here.
#ifdef _MPI
  if (n1 > 0) {
    MPI_Allreduce(MPI_IN_PLACE, v1,  n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, c1x, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, c1y, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, c1z, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, q1, 6*n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }
  if (n2 > 0) {
    MPI_Allreduce(MPI_IN_PLACE, v2,  n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, c2x, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, c2y, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, c2z, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, q2, 6*n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }
#endif

#if AXI
  // the centroid of an axisymmetric DPS is on the axis
  for (int j = 0; j < n1; j++) c1y[j] = 0.;
  for (int j = 0; j < n2; j++) c2y[j] = 0.;
#endif

  // reference point: circular mean along periodic directions, raw centroid otherwise
  for (int ph = 1; ph <= 2; ph++) {
    int n = ph == 1 ? n1 : n2;
    double *v = ph == 1 ? v1 : v2, *q = ph == 1 ? q1 : q2, *r = ph == 1 ? r1 : r2;
    double *cc[3] = {ph == 1 ? c1x : c2x, ph == 1 ? c1y : c2y, ph == 1 ? c1z : c2z};
    for (int j = 0; j < n; j++)
      for (int k = 0; k < 3; k++) {
        double cs = q[6*j + 2*k], sn = q[6*j + 2*k + 1];
        r[3*j + k] = (per[k] && (cs != 0. || sn != 0.)) ?
          pwrap (org[k] + L0*atan2(sn, cs)/(2.*pi), org[k], true) :
          (v[j] > 0. ? cc[k][j]/v[j] : 0.);
      }
  }

  // Central second moments about the (now global) centroid, with the same
  // cell-to-tag assignment (nearest_tag for sub-threshold interfacial cells)
  // and weights as the volume loop above, about the reference point (shifted to the
  // centroid after the reduction). In AXI runs only the axial component (xx) is meaningful.
  foreach(serial) {
    coord o = {x, y, z};

    if (c[] > 0.) {
      int j = (m1[] > 0) ? (int)m1[] - 1 : nearest_tag (point, m1, n1);
      if (j >= 0 && j < n1 && v1[j] > 0.) {
        double vol = dv()*c[];
        double dx_ = pmi (o.x - r1[3*j], per[0]), dy_ = pmi (o.y - r1[3*j + 1], per[1]),
          dz_ = pmi (o.z - r1[3*j + 2], per[2]);
        f1[3*j] += vol*dx_; f1[3*j + 1] += vol*dy_; f1[3*j + 2] += vol*dz_;
        s1xx[j] += vol*dx_*dx_; s1yy[j] += vol*dy_*dy_; s1zz[j] += vol*dz_*dz_;
        s1xy[j] += vol*dx_*dy_; s1xz[j] += vol*dx_*dz_; s1yz[j] += vol*dy_*dz_;
      }
    }

    if (c[] < 1.) {
      int j = (m2[] > 0) ? (int)m2[] - 1 : nearest_tag (point, m2, n2);
      if (j >= 0 && j < n2 && v2[j] > 0.) {
        double vol = dv()*(1. - c[]);
        double dx_ = pmi (o.x - r2[3*j], per[0]), dy_ = pmi (o.y - r2[3*j + 1], per[1]),
          dz_ = pmi (o.z - r2[3*j + 2], per[2]);
        f2[3*j] += vol*dx_; f2[3*j + 1] += vol*dy_; f2[3*j + 2] += vol*dz_;
        s2xx[j] += vol*dx_*dx_; s2yy[j] += vol*dy_*dy_; s2zz[j] += vol*dz_*dz_;
        s2xy[j] += vol*dx_*dy_; s2xz[j] += vol*dx_*dz_; s2yz[j] += vol*dy_*dz_;
      }
    }
  }

  // centroid = reference + first moment about it
#ifdef _MPI
  if (n1 > 0) MPI_Allreduce(MPI_IN_PLACE, f1, 3*n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  if (n2 > 0) MPI_Allreduce(MPI_IN_PLACE, f2, 3*n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
  for (int ph = 1; ph <= 2; ph++) {
    int n = ph == 1 ? n1 : n2;
    double *v = ph == 1 ? v1 : v2, *r = ph == 1 ? r1 : r2, *f = ph == 1 ? f1 : f2;
    double *cc[3] = {ph == 1 ? c1x : c2x, ph == 1 ? c1y : c2y, ph == 1 ? c1z : c2z};
    for (int j = 0; j < n; j++)
      if (v[j] > 0.)
        for (int k = 0; k < 3; k++)
          cc[k][j] = v[j]*pwrap (r[3*j + k] + f[3*j + k]/v[j], org[k], per[k]);
  }
#if AXI
  for (int j = 0; j < n1; j++) c1y[j] = 0.;
  for (int j = 0; j < n2; j++) c2y[j] = 0.;
#endif

  // Volume conservation check: orphan/(tagged + orphan) is the fraction of
  // the VOF volume that could not be assigned to any tag (debris and
  // droplets/bubbles too small to be tagged with the 0.5 threshold).
  {
    double tot1 = 0., tot2 = 0.;
    for (int j = 0; j < n1; j++) tot1 += v1[j];
    for (int j = 0; j < n2; j++) tot2 += v2[j];
    double frac1 = (tot1 + orphan1 > 0.) ? orphan1/(tot1 + orphan1) : 0.;
    double frac2 = (tot2 + orphan2 > 0.) ? orphan2/(tot2 + orphan2) : 0.;
    if (pid() == 0 && (frac1 > ORPHAN_TOL || frac2 > ORPHAN_TOL))
      fprintf(stderr, "countDropsBubble_app: t = %g, untagged volume "
              "%g (fraction %g) drops, %g (fraction %g) bubbles\n",
              t, orphan1, frac1, orphan2, frac2);
  }

  // Interface quantities for bubbles/droplets using existing m1, m2 tags
  scalar kappa[];
  curvature (c, kappa);
  double orphanA1 = 0., orphanA2 = 0.; // interfacial area with no tagged neighbour
  foreach(serial) {
    if (c[] > 1e-6 && c[] < 1. - 1e-6) {
 
      // Calculation of interfacial quantities 
      coord n = interface_normal(point, c), p;
      double alpha = plane_alpha(c[], n);
      double Ac = pow(Delta, dimension - 1)*plane_area_center(n, alpha, &p);
      // cell centre and half diagonal: bound of the distance of any point
      // of the cell (and of its interface) from that centre
      coord oc0 = {x, y, z};
      double half_diag = 0.5*sqrt((double)dimension)*Delta;
      // First-order error contribution (without C_V)
      double dVc_1 = Ac*Delta;

      // Blended error contribution (without C_V):
      //   |delta_c| = Delta*min(|kappa| Delta, D - 1).
      // Where kappa is undefined, |kappa| Delta is replaced by D - 1, i.e.
      // the saturated value of the clipped branch, so the estimate is
      // continuous between the two branches.
      double kD = (kappa[] != nodata) ?
        min(fabs(kappa[])*Delta, D_PHYS - 1.) : D_PHYS - 1.;
      double delta_c = Delta*kD;
      double dVc_2 = Ac*delta_c;
      
      // Define PLIC coordinates in the interfacial cells 
      coord oi = {x,y,z};
      foreach_dimension() {
	oi.x += p.x*Delta;
      }
#if AXI
      // per radian, as dv() = y Delta^2
      Ac *= oi.y;
      dVc_1 *= oi.y;
      dVc_2 *= oi.y;
#endif
  
      // Define the points not at the PLIC interface where 0<=c<=1  
      int tag1 = 0;
      int tag2 = 0;
      double d1min = HUGE;
      double d2min = HUGE;
      foreach_neighbor(1) { // we use the 3x3x3 stencil to avoid ownership issue
        double dist2 = 0.;
        coord oc = {x,y,z};
	foreach_dimension() {
	  dist2 += sq(oc.x - oi.x);
	}
        if (m1[] > 0. && dist2 < d1min) {
          int candidate = (int)m1[];
          if (candidate >= 1 && candidate <= n1) {
            d1min = dist2;
            tag1 = candidate;
          }
        }
        if (m2[] > 0. && dist2 < d2min) {
          int candidate = (int)m2[];
          if (candidate >= 1 && candidate <= n2) {
            d2min = dist2;
            tag2 = candidate;
          }
        }
      }
  
      // Droplet owners 
      if (tag1 >= 1 && tag1 <= n1) {
        int q = tag1 - 1;
        area1[q]  += Ac;
        dA1_1[q]  += dVc_1;
        if (kappa[] != nodata)
          kstats_add(&k1s, q, kappa[], Ac, Delta, oi);
        dA1_2[q]  += dVc_2;
        if (v1[q] > 0.) { // A_c |delta_c| |x_c - x_i|
          coord xc = {c1x[q]/v1[q], c1y[q]/v1[q], c1z[q]/v1[q]};
          double r = sqrt(sq(pmi (oi.x - xc.x, per[0])) + sq(pmi (oi.y - xc.y, per[1])) + sq(pmi (oi.z - xc.z, per[2])));
          xe1[q] += dVc_2*r;
          double re = sqrt(sq(pmi (oc0.x - xc.x, per[0])) + sq(pmi (oc0.y - xc.y, per[1]))
                           + sq(pmi (oc0.z - xc.z, per[2]))) + half_diag;
          ext1[q] = max(ext1[q], re);
        }
      }
      else
        orphanA1 += Ac;
  
      // Bubble owners 
      if (tag2 >= 1 && tag2 <= n2) {
        int q = tag2 - 1;
        area2[q]  += Ac;
        dA2_1[q]  += dVc_1;
        if (kappa[] != nodata)
          kstats_add(&k2s, q, - kappa[], Ac, Delta, oi);
        dA2_2[q]  += dVc_2;
        if (v2[q] > 0.) { // A_c |delta_c| |x_c - x_i|
          coord xc = {c2x[q]/v2[q], c2y[q]/v2[q], c2z[q]/v2[q]};
          double r = sqrt(sq(pmi (oi.x - xc.x, per[0])) + sq(pmi (oi.y - xc.y, per[1])) + sq(pmi (oi.z - xc.z, per[2])));
          xe2[q] += dVc_2*r;
          double re = sqrt(sq(pmi (oc0.x - xc.x, per[0])) + sq(pmi (oc0.y - xc.y, per[1]))
                           + sq(pmi (oc0.z - xc.z, per[2]))) + half_diag;
          ext2[q] = max(ext2[q], re);
        }
      }
      else
        orphanA2 += Ac;

    }
  }

  kstats_reduce(&k1s, n1);
  kstats_reduce(&k2s, n2);

#ifdef _MPI
  if (n1 > 0) {
    MPI_Allreduce(MPI_IN_PLACE, u1x, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, u1y, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, u1z, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    MPI_Allreduce(MPI_IN_PLACE, dx1_max, n1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    MPI_Allreduce(MPI_IN_PLACE, area1, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, dA1_1, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, dA1_2, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, xe1, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, ext1, n1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    MPI_Allreduce(MPI_IN_PLACE, s1xx, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s1yy, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s1zz, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s1xy, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s1xz, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s1yz, n1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }

  if (n2 > 0) {
    MPI_Allreduce(MPI_IN_PLACE, u2x, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, u2y, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, u2z, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    MPI_Allreduce(MPI_IN_PLACE, dx2_max, n2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    MPI_Allreduce(MPI_IN_PLACE, area2, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, dA2_1, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, dA2_2, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, xe2, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, ext2, n2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    MPI_Allreduce(MPI_IN_PLACE, s2xx, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s2yy, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s2zz, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s2xy, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s2xz, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, s2yz, n2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }
#endif

  // second moments about the reference -> about the centroid: S -= f f^T / V
  for (int ph = 1; ph <= 2; ph++) {
    int n = ph == 1 ? n1 : n2;
    double *v = ph == 1 ? v1 : v2, *f = ph == 1 ? f1 : f2;
    double *sxx = ph == 1 ? s1xx : s2xx, *syy = ph == 1 ? s1yy : s2yy, *szz = ph == 1 ? s1zz : s2zz;
    double *sxy = ph == 1 ? s1xy : s2xy, *sxz = ph == 1 ? s1xz : s2xz, *syz = ph == 1 ? s1yz : s2yz;
    for (int j = 0; j < n; j++)
      if (v[j] > 0.) {
        double a = f[3*j], b = f[3*j + 1], e = f[3*j + 2];
        sxx[j] -= a*a/v[j]; syy[j] -= b*b/v[j]; szz[j] -= e*e/v[j];
        sxy[j] -= a*b/v[j]; sxz[j] -= a*e/v[j]; syz[j] -= b*e/v[j];
      }
  }

  // interface file from the gas tags, volumes, areas and curvature of this call
  if (iface_name)
    output_iface (iface_name, istep, c, u, p, m2, n2, v2, area2, kappa);
  delete({m1, m2});

  // Area conservation check, same idea as for the volume
#ifdef _MPI
  MPI_Allreduce(MPI_IN_PLACE, &orphanA1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &orphanA2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
  {
    double totA1 = 0., totA2 = 0.;
    for (int j = 0; j < n1; j++) totA1 += area1[j];
    for (int j = 0; j < n2; j++) totA2 += area2[j];
    double fracA1 = (totA1 + orphanA1 > 0.) ? orphanA1/(totA1 + orphanA1) : 0.;
    double fracA2 = (totA2 + orphanA2 > 0.) ? orphanA2/(totA2 + orphanA2) : 0.;
    if (pid() == 0 && (fracA1 > ORPHAN_TOL || fracA2 > ORPHAN_TOL))
      fprintf(stderr, "countDropsBubble_app: t = %g, untagged area "
              "%g (fraction %g) drops, %g (fraction %g) bubbles\n",
              t, orphanA1, fracA1, orphanA2, fracA2);
  }
  

#if AXI
  for (int j = 0; j < n1; j++) u1y[j] = 0.;
  for (int j = 0; j < n2; j++) u2y[j] = 0.;
#endif

  if (pid() == 0) {
    FILE *ftot = fopen(name_1, "a");
    if (!ftot) {
      perror(name_1);
    } else {
      fprintf(ftot, "%.10e %d %d %d\n",
              t, istep, (int)(n1 - 1), (int)(n2 - 1));
      fclose(ftot);
    }

    FILE *fdrop = fopen(name_2, "a");
    if (!fdrop) {
      perror(name_2);
    } else {
      for (int j = 0; j < n1; j++) {
        if (v1[j] > 0.) {
          fprintf(fdrop,
                  "%.10e %d %d %.10e %.10e "
                  "%.10e %.10e %.10e "
                  "%.10e %.10e %.10e "
                  "%.10e %.10e %.10e "
                  "%.10e %.10e "
                  "%.10e %.10e %.10e %.10e %.10e %.10e",
                  t, istep, j, AXI_FACTOR*v1[j], AXI_FACTOR*area1[j],
                  c1x[j]/v1[j], c1y[j]/v1[j], c1z[j]/v1[j],
                  u1x[j]/v1[j], u1y[j]/v1[j], u1z[j]/v1[j],
                  dx1_max[j],
                  AXI_FACTOR*dA1_1[j], AXI_FACTOR*dA1_2[j],
                  xe1[j]/v1[j], ext1[j],
                  s1xx[j]/v1[j], s1yy[j]/v1[j], s1zz[j]/v1[j],
                  s1xy[j]/v1[j], s1xz[j]/v1[j], s1yz[j]/v1[j]);
          kstats_fprint(fdrop, &k1s, j, AXI_FACTOR*area1[j]);
          fputc('\n', fdrop);
        }
      }
      fclose(fdrop);
    }

    FILE *fbubb = fopen(name_3, "a");
    if (!fbubb) {
      perror(name_3);
    } else {
      for (int j = 0; j < n2; j++) {
        if (v2[j] > 0.) {
          fprintf(fbubb,
                  "%.10e %d %d %.10e %.10e "
                  "%.10e %.10e %.10e "
                  "%.10e %.10e %.10e "
                  "%.10e %.10e %.10e "
                  "%.10e %.10e "
                  "%.10e %.10e %.10e %.10e %.10e %.10e",
                  t, istep, j, AXI_FACTOR*v2[j], AXI_FACTOR*area2[j],
                  c2x[j]/v2[j], c2y[j]/v2[j], c2z[j]/v2[j],
                  u2x[j]/v2[j], u2y[j]/v2[j], u2z[j]/v2[j],
                  dx2_max[j],
                  AXI_FACTOR*dA2_1[j], AXI_FACTOR*dA2_2[j],
                  xe2[j]/v2[j], ext2[j],
                  s2xx[j]/v2[j], s2yy[j]/v2[j], s2zz[j]/v2[j],
                  s2xy[j]/v2[j], s2xz[j]/v2[j], s2yz[j]/v2[j]);
          kstats_fprint(fbubb, &k2s, j, AXI_FACTOR*area2[j]);
          fputc('\n', fbubb);
        }
      }
      fclose(fbubb);
    }
  }

  /*
  for (int j = 0; j < n2; j++) {
    if (v2[j] > 0.) {
      fprintf(stderr, "Area %.10e\n", area2[j]);
    }
  }
  */

  free(v1); free(v2);
  free(q1); free(q2); free(r1); free(r2); free(f1); free(f2);
  free(area1); free(area2);

  free(c1x); free(c1y); free(c1z);
  free(c2x); free(c2y); free(c2z);

  free(u1x); free(u1y); free(u1z);
  free(u2x); free(u2y); free(u2z);

  free(dx1_max);
  free(dA1_1); free(dA1_2);

  free(dx2_max);
  free(dA2_1); free(dA2_2);
  free(xe1); free(xe2);
  free(ext1); free(ext2);

  free(s1xx); free(s1yy); free(s1zz); free(s1xy); free(s1xz); free(s1yz);
  free(s2xx); free(s2yy); free(s2zz); free(s2xy); free(s2xz); free(s2yz);
  kstats_free(&k1s); kstats_free(&k2s);
}

