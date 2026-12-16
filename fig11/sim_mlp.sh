# PANTHER Fig. 11 check: simulates mlpPanther (paper Table 4 MLP, 1024-256-512-512-10, one SGD step) with the authors' three constants sets
# (panther, digital, cmosOP) plus digital104 = digital with Fig. 1's CMOS/ReRAM MVM energy ratio (10.4x instead of shipped 4.17x). CPU, ~15 min.
set -e
bash "$(dirname "$0")/toolchain.sh"
cd /content
step() { echo "=== $1 ($(date -u +%H:%M:%S))"; }
export PYTHONPATH=/content/ps1906:/content/ps1906/include:/content/ps1906/src MPLBACKEND=Agg
step compile+convert
cd /content/pc/test && rm -rf mlpPanther *.puma
cp /content/ps1906/benchmarks/panther_benchmarks/mlpPanther.cpp .
make mlpPanther.test >/content/mlp_make.log 2>&1 || { tail -20 /content/mlp_make.log; exit 1; }
LD_LIBRARY_PATH=../src ./mlpPanther.test >/content/mlp_run.log 2>&1 || { tail -20 /content/mlp_run.log; exit 1; }
cp /content/ps1906/test/input.py .
sed -e 's#^SIMULATOR_PATH=.*#SIMULATOR_PATH="/content/ps1906"#' -e 's#^PYTHON=.*#PYTHON=/content/py27/bin/python#' /content/ps1906/test/generate-py.sh > generate-py.sh
bash generate-py.sh >/content/convert.log 2>&1 || { tail -20 /content/convert.log; exit 1; }
rm -rf /content/ps1906/test/testasm/mlpPanther && cp -r mlpPanther /content/ps1906/test/testasm/
echo "OK $(ls *.puma | wc -l) .puma -> $(find /content/ps1906/test/testasm/mlpPanther -name '*.npy' | wc -l) .npy, $(ls -d mlpPanther/tile* | wc -l) tiles"
cd /content/ps1906
cp include/mlpPanther/config.py include/config.py
grep -E '^num_tile_compute' include/config.py
T=test/traces; mkdir -p $T
for s in panther digital cmosOP digital104; do
  step simulate-$s
  if [ $s = digital104 ]; then
    sed 's#^xbar_ip_pow = ((1.37\*2.0)\*4.17) / (8.97)#xbar_ip_pow = ((1.37*2.0)*10.4) / (8.97)#' include/mlpPanther/constants_digital.py > include/constants.py
    grep -q '10.4) / (8.97)' include/constants.py || { echo "sed did not apply"; exit 1; }
  else
    cp include/mlpPanther/constants_$s.py include/constants.py
  fi
  (cd src && timeout 1800 nice -n 19 /content/py27/bin/python dpe.py -n mlpPanther >/content/sim_$s.log 2>&1) || { tail -20 /content/sim_$s.log; exit 1; }
  rm -rf $T/mlpPanther-$s && mv $T/mlpPanther $T/mlpPanther-$s
done
cp include/mlpPanther/constants_panther.py include/constants.py
step results
for s in panther digital cmosOP digital104; do
  echo "--- $s $(grep -E 'Halted' /content/sim_$s.log | tail -1)"
  grep -E "dynamic_energy|leakage_energy|total_energy" $T/mlpPanther-$s/harwdare_stats.txt
done
echo "FIG11 DONE"
