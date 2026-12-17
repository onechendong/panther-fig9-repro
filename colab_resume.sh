# Start or resume all Colab jobs on an L4 runtime after drive.mount (cell: from google.colab import drive; drive.mount('/content/drive')).
# Run: !git clone -q https://github.com/onechendong/panther-repro /content/panther-repro; bash /content/panther-repro/colab_resume.sh
# Returns at once; jobs run detached (setsid, stdin /dev/null), so a cell interrupt or a closed tab does not kill them. Safe to rerun: a live job is not started twice.
# Fig. 9 batch 3: colab_batch restores each run from Drive (checkpoint every 5000 steps) and skips runs already done.
# Fig. 11 sims are complete; to rerun missing ones: setsid nohup bash $R/fig11/sim_layers.sh (skips sims already saved in Drive).
set -e
cd /content
D=/content/drive/MyDrive/panther_runs
R=/content/panther-repro
[ -d $D ] || { echo "Drive not mounted: run drive.mount first"; exit 1; }
nvidia-smi --query-gpu=name --format=csv,noheader || echo "no GPU: training needs the L4 runtime"
[ -d $R ] || git clone -q https://github.com/onechendong/panther-repro $R
git -C $R log --oneline -1
[ -d data/cifar-100-python ] || { mkdir -p data && cp $D/data/cifar-100-python.tar.gz data/ && tar -xzf data/cifar-100-python.tar.gz -C data; }
if pgrep -f "fig9_pilot/colab_batch.py" >/dev/null; then echo "batch already running"; else
  setsid nohup python3 $R/fig9_pilot/colab_batch.py $R /content/data /content/runs $D --ckpt-every 5000 \
    b4_crs50048_s1 b4_crs50048_s2 b5_crs1024_writes >>/content/batch3.out 2>&1 </dev/null &
  echo "batch launched pid $!"
fi
sleep 20; tail -3 $D/status.txt
