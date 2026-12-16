# PANTHER Fig. 11 per-layer: convA-G (one training layer each: MVM + MTVM + OPA on one in x out matrix) on the toolchain
# toolchain.sh builds (/content/pc, /content/ps1906 @ 244e5c7, /content/py27). Configs: panther, digital (shipped 4.17x MVM
# energy), digital104 (Fig. 1's 10.4x), cmosOP. Each (net, config) runs in its own copy of the simulator root, because
# dpe.py reads include/config.py + include/constants.py, so jobs can run in parallel. CPU only, nice 19.
set -e
bash "$(dirname "$0")/toolchain.sh"
cd /content
step() { echo "=== $1 ($(date -u +%H:%M:%S))"; }
NETS="convAPanther convBPanther convCPanther convDPanther convEPanther convFPanther convGPanther"
step compile+convert
cd /content/pc/test
cp /content/ps1906/test/input.py .
sed -e 's#^SIMULATOR_PATH=.*#SIMULATOR_PATH="/content/ps1906"#' -e 's#^PYTHON=.*#PYTHON=/content/py27/bin/python#' /content/ps1906/test/generate-py.sh > generate-py.sh
for n in $NETS; do
  rm -rf $n *.puma
  cp /content/ps1906/benchmarks/panther_benchmarks/$n.cpp .
  make $n.test >/content/make_$n.log 2>&1 || { tail -20 /content/make_$n.log; exit 1; }
  LD_LIBRARY_PATH=../src ./$n.test >/content/run_$n.log 2>&1 || { tail -20 /content/run_$n.log; exit 1; }
  bash generate-py.sh >/content/convert_$n.log 2>&1 || { tail -20 /content/convert_$n.log; exit 1; }
  tiles=$(ls -d $n/tile* | wc -l)
  cfg=$(grep -E '^num_tile_compute' /content/ps1906/include/$n/config.py | sed -E 's/^num_tile_compute *= *([0-9]+).*/\1/')
  echo "$n: $(ls *.puma | wc -l) .puma, $tiles tiles, config num_tile_compute $cfg (tiles-2 = $((tiles - 2)))"
  for s in panther digital digital104 cmosOP; do
    R=/content/sims/$n-$s; rm -rf $R; mkdir -p $R/test/testasm $R/test/traces
    cp -r /content/ps1906/src /content/ps1906/include $R/
    cp -r $n $R/test/testasm/
    cp $R/include/$n/config.py $R/include/config.py
    sed -i -E "s/^num_tile_compute *=.*/num_tile_compute = $((tiles - 2))/" $R/include/config.py
    if [ $s = digital104 ]; then
      sed 's#^xbar_ip_pow = ((1.37\*2.0)\*4.17) / (8.97)#xbar_ip_pow = ((1.37*2.0)*10.4) / (8.97)#' $R/include/$n/constants_digital.py > $R/include/constants.py
      grep -q '10.4) / (8.97)' $R/include/constants.py || { echo "sed did not apply for $n"; exit 1; }
    else
      cp $R/include/$n/constants_$s.py $R/include/constants.py
    fi
  done
done
step simulate
export MPLBACKEND=Agg
P=$(( $(nproc) / 4 )); [ $P -lt 1 ] && P=1; [ $P -gt 4 ] && P=4
echo "nproc $(nproc), parallel jobs $P"
ls -d /content/sims/* | xargs -P $P -I{} bash -c 'R={}; j=$(basename $R); n=${j%-*}; cd $R/src && PYTHONPATH=$R:$R/include:$R/src timeout 7200 nice -n 19 /content/py27/bin/python dpe.py -n $n >$R/sim.log 2>&1 && echo "OK $j $(date -u +%H:%M:%S)" || echo "FAIL $j: $(tail -2 $R/sim.log | tr "\n" " ")"'
step results
printf "%-14s %-10s %10s %12s %12s %12s\n" net config cycles dynamic leakage total
for R in /content/sims/*; do
  j=$(basename $R); n=${j%-*}; s=${j##*-}; f=$R/test/traces/$n/harwdare_stats.txt
  [ -f $f ] || { echo "$j missing"; continue; }
  printf "%-14s %-10s %10s %12s %12s %12s\n" $n $s "$(grep -E 'Halted' $R/sim.log | tail -1 | grep -oE '[0-9]+' | head -1)" \
    "$(grep dynamic_energy $f | awk '{print $2}')" "$(grep leakage_energy $f | awk '{print $2}')" "$(grep total_energy $f | awk '{print $2}')"
done
echo "CONV DONE"
