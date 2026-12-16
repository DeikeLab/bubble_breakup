#!/bin/bash
# Set up and submit the two-phase ensemble of one (Re_lambda, We) case.
# Run it in an EMPTY directory for that case, e.g. .../multiphase/ReL_077_WeD06/ :
#   bash do_setup_and_submit_ReL077.sh
# For each realization sNN it creates sNN/ with the executable, the sources, restart_sp.bin (link to the
# single-phase ensemble dump) and run.sh, and submits ONE 24 h job. Continue a run by hand: cd sNN; sbatch run.sh
# (run.sh restarts from restart.bin when it exists).
set -euo pipefail
shopt -s nullglob    # a glob that matches nothing gives an empty list, not the pattern itself

# -------------------------------------------------------------------
# Cluster / Re_lambda settings
# -------------------------------------------------------------------
RE_TAG="077"
RESTART_DIR="/scratch/cimes/ns8802/bubbles/single_phase/ReL_077/restart_ens"   # stellar: check this path
CODE_DIR="/home/ns8802/code/bubble_case"                  # turbulent_bubble.c, sandbox/, compile.sh
SRC_EXE="${CODE_DIR}/turbulent_bubble/turbulent_bubble"   # built by compile.sh
MPI_MODULE="intel-mpi/gcc/2021.3.1"
MU1_IN="4.6640796787e-01"  # MUST match the Re 77 precursor: read_case.py has 0.46640796787, run_stellar.sh 0.456407967868879
T_ED=3.30           # used only by do_ens = 1 (ensemble generation); kept for the argument list
IOUT_GEO=5          # interface file (thin block) every IOUT_GEO steps
IOUT_PLIC=50        # full PLIC block every IOUT_PLIC steps
END_SIM=10000.      # absolute end time (t_end)

# -------------------------------------------------------------------
# User inputs
# -------------------------------------------------------------------
read -rp "Enter We label (e.g. 06, 15, 30, 45; job names only): " WE
read -rp "Enter R0: " R0
read -rp "Enter SIGMA: " SIGMA
read -rp "Enter number of ensembles: " N_ENSEMBLES
read -rp "Enter MAX_LEVEL: " MAX_LEVEL

# -------------------------------------------------------------------
# Input validation
# -------------------------------------------------------------------
[[ -n "${MU1_IN}" ]] || { echo "FATAL ERROR: set MU1_IN at the top of this script (viscosity of the precursor)." >&2; exit 1; }
num='^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$'
for v in R0 SIGMA; do
  [[ "${!v}" =~ $num ]] || { echo "FATAL ERROR: ${v} must be a positive number." >&2; exit 1; }
done
for v in N_ENSEMBLES MAX_LEVEL; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL ERROR: ${v} must be a positive integer." >&2; exit 1; }
done
(( MAX_LEVEL > 5 )) || { echo "FATAL ERROR: MAX_LEVEL must be larger than MIN_LEVEL = 5." >&2; exit 1; }
[[ "${WE}" =~ ^[0-9]+$ ]] || { echo "FATAL ERROR: We label must be digits." >&2; exit 1; }
[[ -d "${RESTART_DIR}" ]] || { echo "FATAL ERROR: restart directory not found: ${RESTART_DIR}" >&2; exit 1; }
[[ -f "${CODE_DIR}/turbulent_bubble.c" && -d "${CODE_DIR}/sandbox" ]] || {
  echo "FATAL ERROR: ${CODE_DIR} must contain turbulent_bubble.c and sandbox/" >&2; exit 1; }
[[ -x "${SRC_EXE}" ]] || { echo "FATAL ERROR: executable not found: ${SRC_EXE} (run compile.sh in ${CODE_DIR})" >&2; exit 1; }
# the executable must come from the current code (16 arguments incl. iout_geo, iout_plic) and be newer than it
grep -aq "iout_geo iout_plic" "${SRC_EXE}" || {
  echo "FATAL ERROR: ${SRC_EXE} is built from an old turbulent_bubble.c (no iout_plic); recompile." >&2; exit 1; }
for s in "${CODE_DIR}/turbulent_bubble.c" "${CODE_DIR}"/sandbox/*.h; do
  [[ "${SRC_EXE}" -nt "${s}" ]] || { echo "FATAL ERROR: ${s} is newer than the executable; recompile." >&2; exit 1; }
done

# -------------------------------------------------------------------
# Check every restart file and target directory before doing anything
# -------------------------------------------------------------------
declare -a DUMPS
for ((n = 0; n < N_ENSEMBLES; n++)); do
  ens=$(printf "s%02d" "${n}")
  dump_id=$(printf "%02d" "$((n + 1))")
  files=( "${RESTART_DIR}"/dump_s${dump_id}_A1.000000E-01_t*.bin )
  if (( ${#files[@]} != 1 )); then
    echo "FATAL ERROR: ${#files[@]} restart files for ${ens} (need exactly 1):" >&2
    echo "  ${RESTART_DIR}/dump_s${dump_id}_A1.000000E-01_t*.bin" >&2
    printf '  %s\n' "${files[@]}" >&2
    exit 1
  fi
  [[ ! -e "${ens}" ]] || { echo "FATAL ERROR: ${ens}/ already exists here; use an empty case directory." >&2; exit 1; }
  DUMPS[n]="${files[0]}"
done

echo
echo "Re_lambda = ${RE_TAG}, We label = ${WE}"
echo "R0 = ${R0}, SIGMA = ${SIGMA}, mu1_in = ${MU1_IN}"
echo "realizations = ${N_ENSEMBLES}, end_sim = ${END_SIM}, MAX_LEVEL = ${MAX_LEVEL}"
echo "iout_geo = ${IOUT_GEO}, iout_plic = ${IOUT_PLIC}"
echo "executable = ${SRC_EXE}"
read -rp "Submit ${N_ENSEMBLES} jobs? [y/N] " ok
[[ "${ok}" == "y" ]] || { echo "Nothing submitted."; exit 0; }

# -------------------------------------------------------------------
# Create and submit
# -------------------------------------------------------------------
for ((n = 0; n < N_ENSEMBLES; n++)); do
  ens=$(printf "s%02d" "${n}")
  echo "Creating ${ens} from $(basename "${DUMPS[n]}")"

  mkdir "${ens}"
  cp "${SRC_EXE}" "${ens}/"
  cp "${CODE_DIR}/turbulent_bubble.c" "${ens}/"
  cp -r "${CODE_DIR}/sandbox" "${ens}/"        # sources of this build, for the record
  ln -s "${DUMPS[n]}" "${ens}/restart_sp.bin"

  cat > "${ens}/run.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=${RE_TAG}_We${WE}_${ens}
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=23:59:00

set -euo pipefail
module purge
module load ${MPI_MODULE}
ulimit -s unlimited

# run finished in an earlier job: nothing to do (restoring past t_end would run until the time limit)
if [[ -e end.bin ]]; then
  echo "end.bin exists: run already finished" >> jobs.log
  exit 0
fi

# first job: start from the single-phase dump; later jobs: restart from the two-phase restart.bin
if [[ -e restart.bin ]]; then
  do_restart_tw=1
else
  do_restart_tw=0
  [[ -e restart_sp.bin ]] || { echo "FATAL ERROR: restart_sp.bin missing or dangling" >&2; exit 1; }
fi
echo "\$(date) job \${SLURM_JOB_ID} do_restart_tw=\${do_restart_tw}" >> jobs.log

SBATCH_TIME=\$(grep -oP '(?<=#SBATCH --time=)[0-9:]+' "\$0")

# arguments: R0 SIGMA amp_force mu1_in FORCED MAX_LEVEL MIN_LEVEL t_end t_phy single_ph do_restart_tw
#            do_ens t_ed input_ens iout_geo iout_plic
srun ./turbulent_bubble -m "\${SBATCH_TIME}" \\
    ${R0} ${SIGMA} 0.10 ${MU1_IN} 1 ${MAX_LEVEL} 5 ${END_SIM} 1. 0 "\${do_restart_tw}" \\
    0 ${T_ED} 0 ${IOUT_GEO} ${IOUT_PLIC} >> out.log 2>> err.log
EOF
  chmod +x "${ens}/run.sh"

  ( cd "${ens}" && sbatch run.sh )
done
