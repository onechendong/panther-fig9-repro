# PANTHER Fig. 11 extra layers: paper Table 4 layers the authors' convA-G do not cover, plus batch > 1 (conv layers do one MVM/MTVM/OPA
# per output position, E x F per image) to test energy linearity in batch before extrapolating to E x F. Toolchain: toolchain.sh.
# Each net = convAPanther.cpp with model name, in_size, out_size, batch_size replaced; include/<net>/ = copy of include/convAPanther/.
# Configs panther, digital, cmosOP (digital104 = digital access counts x digital104 energy, counts are identical: checked on convA/F, mlp).
# Output: Drive panther_runs/fig11/<net>-<config>/ via save_one.sh right after each sim, for recompute.py.
# Resumable on a fresh VM: builds the toolchain if missing, skips (net, config) whose Drive dir already has energy.json.
set -e
cd /content
step() { echo "=== $1 ($(date -u +%H:%M:%S))"; }
bash "$(dirname "$0")/toolchain.sh"
OUT=/content/drive/MyDrive/panther_runs/fig11
export SAVE_ONE="$(cd "$(dirname "$0")" && pwd)/save_one.sh"
# name in out batch (override with env NETS); largest first so the longest sim starts first. vD16w 4096x128 brackets Dense16 4096x100 with convF 4096x10 (same 32 crossbars)
NETS="${NETS:-vD15:4096:4096:1 vAb2:4608:512:2 vD16:4096:100:1 vBb2:2304:256:2 vGb2:1152:256:2 mL1:1024:256:1 vL4b2:1152:128:2 vL4b1:1152:128:1
mL3:512:512:1 mL2:256:512:1 vL3b4:576:128:4 vL3b2:576:128:2 vL3b1:576:128:1 vL2b2:576:64:2 vL2b1:576:64:1 vL2cb2:288:64:2 vL2cb1:288:64:1
mL4:512:10:1 vL1b16:27:64:16 vL1b4:27:64:4 vL1b2:27:64:2 vL1b1:27:64:1 vD16w:4096:128:1}"
B=/content/ps1906/benchmarks/panther_benchmarks
step compile+convert
cd /content/pc/test
cp /content/ps1906/test/input.py .
sed -e 's#^SIMULATOR_PATH=.*#SIMULATOR_PATH="/content/ps1906"#' -e 's#^PYTHON=.*#PYTHON=/content/py27/bin/python#' /content/ps1906/test/generate-py.sh > generate-py.sh
ORDER=""
for spec in $NETS; do
  IFS=: read n in out b <<< "$spec"
  sed -e "s/convAPanther/$n/g" -e "s/in_size = 4608;/in_size = $in;/" -e "s/out_size = 512;/out_size = $out;/" -e "s/batch_size = 1;/batch_size = $b;/" $B/convAPanther.cpp > $B/$n.cpp
  grep -q "in_size = $in;" $B/$n.cpp && grep -q "out_size = $out;" $B/$n.cpp && grep -q "batch_size = $b;" $B/$n.cpp && grep -q "\"$n\"" $B/$n.cpp || { echo "template sed failed for $n"; exit 1; }
  rm -rf /content/ps1906/include/$n; cp -r /content/ps1906/include/convAPanther /content/ps1906/include/$n
  rm -rf $n *.puma; cp $B/$n.cpp .
  make $n.test >/content/make_$n.log 2>&1 || { tail -20 /content/make_$n.log; exit 1; }
  LD_LIBRARY_PATH=../src ./$n.test >/content/run_$n.log 2>&1 || { tail -20 /content/run_$n.log; exit 1; }
  bash generate-py.sh >/content/convert_$n.log 2>&1 || { tail -20 /content/convert_$n.log; exit 1; }
  tiles=$(ls -d $n/tile* | wc -l)
  echo "$n ${in}x${out} batch $b: $(ls *.puma | wc -l) .puma, $tiles tiles"
  for s in panther digital cmosOP; do
    R=/content/sims2/$n-$s; rm -rf $R; mkdir -p $R/test/testasm $R/test/traces
    cp -r /content/ps1906/src /content/ps1906/include $R/
    cp -r $n $R/test/testasm/
    cp $R/include/$n/config.py $R/include/config.py
    sed -i -E "s/^num_tile_compute *=.*/num_tile_compute = $((tiles - 2))/" $R/include/config.py
    cp $R/include/$n/constants_$s.py $R/include/constants.py
    if [ -f $OUT/$n-$s/energy.json ]; then echo "skip $n-$s (saved)"; else ORDER="$ORDER $R"; fi
  done
done
step simulate
export MPLBACKEND=Agg
P=$(( $(nproc) / 3 )); [ $P -lt 1 ] && P=1; [ $P -gt 4 ] && P=4
echo "nproc $(nproc), parallel jobs $P"
echo $ORDER | tr ' ' '\n' | xargs -P $P -I{} bash -c 'R={}; j=$(basename $R); n=${j%-*}; cd $R/src && PYTHONPATH=$R:$R/include:$R/src timeout 21600 nice -n 19 /content/py27/bin/python dpe.py -n $n >$R/sim.log 2>&1 && bash $SAVE_ONE $R && echo "OK $j $(date -u +%H:%M:%S)" || echo "FAIL $j: $(tail -2 $R/sim.log | tr "\n" " ")"'
echo "saved $(ls $OUT/*/energy.json | wc -l) results in Drive fig11"
echo "LAYERS DONE"
