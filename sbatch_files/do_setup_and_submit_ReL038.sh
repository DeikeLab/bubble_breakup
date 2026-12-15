#!/bin/bash
set -euo pipefail

RESTART_DIR="/scratch/gpfs/DEIKE/ns8802/bubbles/single_phase/ReL_038/restart_ens"
SRC_C="/home/ns8802/code/bubble_case/turbulent_bubble.c"
SRC_EXE="/home/ns8802/code/bubble_case/turb_bub/turbulent_bubble"

# -------------------------------------------------------------------
# User inputs
# -------------------------------------------------------------------
read -rp "Enter R0: " R0
read -rp "Enter SIGMA: " SIGMA
read -rp "Enter number of ensembles: " N_ENSEMBLES

# -------------------------------------------------------------------
# Input validation
# -------------------------------------------------------------------
if ! [[ "${R0}" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]]; then
    echo "FATAL ERROR: R0 must be a positive numerical value." >&2
    exit 1
fi

if ! [[ "${SIGMA}" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]]; then
    echo "FATAL ERROR: SIGMA must be a positive numerical value." >&2
    exit 1
fi

if ! [[ "${N_ENSEMBLES}" =~ ^[1-9][0-9]*$ ]]; then
    echo "FATAL ERROR: number of ensembles must be a positive integer." >&2
    exit 1
fi

if [[ ! -d "${RESTART_DIR}" ]]; then
    echo "FATAL ERROR: restart directory not found:" >&2
    echo "  ${RESTART_DIR}" >&2
    exit 1
fi

if [[ ! -f "${SRC_C}" ]]; then
    echo "FATAL ERROR: source file not found:" >&2
    echo "  ${SRC_C}" >&2
    exit 1
fi

if [[ ! -f "${SRC_EXE}" ]]; then
    echo "FATAL ERROR: executable not found:" >&2
    echo "  ${SRC_EXE}" >&2
    exit 1
fi

echo
echo "R0                  = ${R0}"
echo "SIGMA               = ${SIGMA}"
echo "Number of ensembles = ${N_ENSEMBLES}"
echo

# -------------------------------------------------------------------
# Check that every required restart file exists before doing anything
# -------------------------------------------------------------------
for ((n = 0; n < N_ENSEMBLES; n++)); do
    ensemble_id=$(printf "%02d" "${n}")
    dump_id=$(printf "%02d" "$((n + 1))")

    restart_files=(
        "${RESTART_DIR}"/dump_s${dump_id}_A1.000000E-01_t*.bin
    )

    if [[ ${#restart_files[@]} -eq 0 ]]; then
        echo "FATAL ERROR: no restart file found for ensemble s${ensemble_id}." >&2
        echo "Expected pattern:" >&2
        echo "  ${RESTART_DIR}/dump_s${dump_id}_A1.000000E-01_t*.bin" >&2
        exit 1
    fi

    if [[ ${#restart_files[@]} -gt 1 ]]; then
        echo "FATAL ERROR: multiple restart files found for ensemble s${ensemble_id}." >&2
        printf '  %s\n' "${restart_files[@]}" >&2
        exit 1
    fi
done

# -------------------------------------------------------------------
# Create and submit ensemble cases
# -------------------------------------------------------------------
for ((n = 0; n < N_ENSEMBLES; n++)); do
    ensemble_id=$(printf "%02d" "${n}")
    dump_id=$(printf "%02d" "$((n + 1))")

    ensemble_name="s${ensemble_id}"
    restart_file=(
        "${RESTART_DIR}"/dump_s${dump_id}_A1.000000E-01_t*.bin
    )

    echo "Creating ${ensemble_name} from $(basename "${restart_file[0]}")..."

    mkdir -p "${ensemble_name}"
    cd "${ensemble_name}"

    cp "${SRC_C}" .
    cp "${SRC_EXE}" .

    ln -sfn "${restart_file[0]}" restart_sp.bin

    cat > run_tiger3.sh <<EOF
#!/bin/bash
#SBATCH --job-name=038_s${ensemble_id}
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=23:59:00
#SBATCH --account=cimes3            # account

set -euo pipefail

module load openmpi/gcc/4.1.6

ulimit -s unlimited

R0=${R0}
SIGMA=${SIGMA}
amp_force=0.10
mu1_in=1.84
FORCED=1
MAX_LEVEL=10
MIN_LEVEL=5
end_sim=10000.
t_phy=1.
single_ph=0
do_restart_tw=0
do_ens=0
t_ie=3.2
input_ens=0

if [[ ! -e restart_sp.bin ]]; then
    echo "FATAL ERROR: restart_sp.bin is missing or points to a missing file." >&2
    exit 1
fi

if [[ ! -x ./turbulent_bubble ]]; then
    echo "FATAL ERROR: turbulent_bubble executable is missing or not executable." >&2
    exit 1
fi

SBATCH_TIME=\$(grep -oP '(?<=#SBATCH --time=)[0-9:]+' "\$0")

srun ./turbulent_bubble \
    -m "\$SBATCH_TIME" \
    "\$R0" \
    "\$SIGMA" \
    "\$amp_force" \
    "\$mu1_in" \
    "\$FORCED" \
    "\$MAX_LEVEL" \
    "\$MIN_LEVEL" \
    "\$end_sim" \
    "\$t_phy" \
    "\$single_ph" \
    "\$do_restart_tw" \
    "\$do_ens" \
    "\$t_ie" \
    "\$input_ens" \
    > out.log 2>&1
EOF

    chmod +x run_tiger3.sh
    sbatch run_tiger3.sh

    cd ..
done
