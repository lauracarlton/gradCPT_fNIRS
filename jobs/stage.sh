#!/bin/bash -l
# One SGE job: qsub jobs/stage.sh <script> [args]   (edit project, environment and paths for your cluster)
#$ -P nphfnirs
#$ -j y
module load miniconda
conda activate ${GRADCPT_ENV:-cedalion_v25.1}
# one BLAS thread per fit: cedalion already fits parcels in parallel threads, and multithreaded BLAS inside them
# made the fMRI AR-IRLS fit fail at random ("SVD did not converge")
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$GRADCPT_REPO" && python -u "$@"
