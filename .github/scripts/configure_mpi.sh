#!/usr/bin/env bash
# Sets the environment of the MPI implementation for the later steps of a GitHub Actions
# job, by appending to $GITHUB_ENV:
#
#   bash .github/scripts/configure_mpi.sh mpich|openmpi
#
# Mostly as in the CI of mpi4py: the processes yield when idle (the runners have few
# cores), and Open MPI's one-sided communication doesn't use UCX. The communication
# within the runner uses shared memory, not TCP: the tests hung at 3 and 4 processes
# over TCP. The single copy (CMA) of Open MPI's vader needs ptrace permission, which
# the runners don't give.
#
# Without RDMA, Open MPI 4.1 uses its osc/pt2pt component, which doesn't support
# MPI_THREAD_MULTIPLE, the default thread level of mpi4py. Win.Create would fail with
# MPI_ERR_WIN, so mpi4py requests the serialized level instead.
set -euo pipefail

case "${1:-}" in
    openmpi)
        cat >> "$GITHUB_ENV" <<'EOF'
OMPI_MCA_plm_ssh_agent=false
OMPI_MCA_pml=ob1
OMPI_MCA_btl=self,vader
OMPI_MCA_btl_vader_single_copy_mechanism=none
OMPI_MCA_osc=^ucx
OMPI_MCA_rmaps_base_oversubscribe=true
OMPI_MCA_mpi_yield_when_idle=true
OMPI_MCA_btl_base_warn_component_unused=false
PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
MPI4PY_RC_THREAD_LEVEL=serialized
EOF
        ;;
    mpich)
        cat >> "$GITHUB_ENV" <<'EOF'
MPIR_CVAR_POLLS_BEFORE_YIELD=1
MPIR_CVAR_CH4_PROGRESS_THROTTLE=true
MPIR_CVAR_CH4_PROGRESS_THROTTLE_NO_PROGRESS_COUNT=1
MPIR_CVAR_CH3_INTERFACE_HOSTNAME=127.0.0.1
UCX_TLS=sm,self
FI_PROVIDER=tcp
HYDRA_LAUNCHER=fork
EOF
        ;;
    *)
        echo "usage: $0 mpich|openmpi" >&2
        exit 2
        ;;
esac
