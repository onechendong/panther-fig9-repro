# Collect Fig. 11 simulator outputs to Drive for Mac-side recompute: per (net, config) harwdare_stats.txt (access counts, leakage, cycles)
# + energy.json = hw_stats.hw_comp_energy (pJ per access, from that run's own include/constants.py) evaluated by the py27 env.
# Runs after sim_conv.sh ("CONV DONE"); mlpPanther configs get their own constants-only root under /content/sims_mlp.
set -e
OUT=/content/drive/MyDrive/panther_runs/fig11; mkdir -p $OUT
dump() {  # $1 = simulator root with src/ + include/{config,constants}.py, $2 = destination dir
  mkdir -p $2
  (cd $1/src && PYTHONPATH=$1:$1/include:$1/src MPLBACKEND=Agg /content/py27/bin/python -c "import json, hw_stats; json.dump(hw_stats.hw_comp_energy, open('$2/energy.json', 'w'), indent=1, sort_keys=True)")
}
for R in /content/sims/*; do
  j=$(basename $R); n=${j%-*}
  dump $R $OUT/$j
  cp $R/test/traces/$n/harwdare_stats.txt $OUT/$j/
  grep -E 'Halted' $R/sim.log | tail -1 > $OUT/$j/halted.txt || true
done
for s in panther digital digital104 cmosOP; do
  R=/content/sims_mlp/$s; rm -rf $R; mkdir -p $R; cp -r /content/ps1906/src /content/ps1906/include $R/
  cp $R/include/mlpPanther/config.py $R/include/config.py
  if [ $s = digital104 ]; then
    sed 's#^xbar_ip_pow = ((1.37\*2.0)\*4.17) / (8.97)#xbar_ip_pow = ((1.37*2.0)*10.4) / (8.97)#' $R/include/mlpPanther/constants_digital.py > $R/include/constants.py
    grep -q '10.4) / (8.97)' $R/include/constants.py || { echo "sed did not apply"; exit 1; }
  else
    cp $R/include/mlpPanther/constants_$s.py $R/include/constants.py
  fi
  dump $R $OUT/mlpPanther-$s
  cp /content/ps1906/test/traces/mlpPanther-$s/harwdare_stats.txt $OUT/mlpPanther-$s/
done
ls $OUT | wc -l
echo "COLLECT DONE"
