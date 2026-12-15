#!/bin/bash
# Submit every stage as SGE jobs, each waiting for the ones it needs.   bash jobs/submit_all.sh
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOGS=$(python -c "import sys; sys.path.insert(0, '$REPO'); from gradcpt import config, paths; print(paths.logs(config.load_config()))")
PRE=gp$$
sub() {   # name  hold  slots  hours  script  args...
  local name=$1 hold=$2 slots=$3 hours=$4; shift 4
  qsub -v GRADCPT_REPO=$REPO,GRADCPT_CONFIG=$GRADCPT_CONFIG -N ${PRE}_$name ${hold:+-hold_jid $hold} -pe omp $slots \
       -l h_rt=$hours:00:00 ${MEM:+-l $MEM} -o $LOGS $REPO/jobs/stage.sh "$@"
}
cd $REPO
NS=$(python scripts/01_fnirs_preprocess.py --list | grep ^sub-)
A1=""
for s in $NS; do
  sub a1_$s ""             4 12 scripts/01_fnirs_preprocess.py --subject $s
  A1="$A1${A1:+,}${PRE}_a1_$s"
done
sub a2 "$A1"               4  4 scripts/02_fnirs_noise_model.py              # group step (rule group); quick otherwise
for s in $NS; do
  sub a3_$s ${PRE}_a2      8 12 scripts/03_fnirs_image_recon.py --subject $s
  sub b4_$s ${PRE}_a3_$s   8 24 scripts/04_fnirs_event_glm.py --subject $s
  sub b5_$s ${PRE}_a3_$s   4 12 scripts/05_fnirs_vtc.py --subject $s
done
for s in $(python scripts/07_fmri_vtc.py --list | grep ^sub-); do
  MEM=mem_per_core=8G sub b6_$s "" 16 48 scripts/06_fmri_event_glm.py --subject $s   # up to ~130 GB
  sub b7_$s ""             4 12 scripts/07_fmri_vtc.py --subject $s
done
sub c8 "${PRE}_b*"         8 4 scripts/08_group.py
for f in fig1 fig2 fig3 fig4 fig5 fig7 figS_hbo_hbr figS_zone_timecourses; do
  sub d_$f ${PRE}_c8       4 12 figures/$f.py
done
