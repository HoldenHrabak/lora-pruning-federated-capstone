#!/bin/bash
# Submits tonight's three jobs. Run it on the login node AFTER the download has finished:
#     bash submit_tonight.sh
# If the unzip job is still running, the three jobs wait for it automatically.
D=/scratch/$USER/domainnet
ID=$(squeue -u "$USER" -h -n unzip_dn -o %i | head -1)
if [ -n "$ID" ]; then
  DEP="--dependency=afterok:$ID"
  echo "Unzip job $ID is still in the queue. The new jobs will wait for it."
elif grep -qs UNZIPPED $D/unzip_*.out; then
  DEP=""
  echo "The unzip already finished."
else
  echo "Not ready: no unzip job found, so the download has not finished yet."
  echo "Check with:  cat $D/download.log"
  exit 1
fi
cd ~/lora_from_scratch || exit 1
sbatch $DEP fed.sbatch --method fedlora --rounds 3 --eval-every 1 --out pilot.csv   # 3-round pilot
sbatch $DEP compare_domainnet.sbatch                                               # one-machine comparison
sbatch $DEP fed.sbatch --method fedlora                                            # full 50-round baseline
squeue -u "$USER"
