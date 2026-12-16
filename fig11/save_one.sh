# Save one finished Fig. 11 sim root (/content/sims2/<net>-<config>) to Drive panther_runs/fig11/<net>-<config>/:
# harwdare_stats.txt (access counts, leakage, cycles) + energy.json (hw_stats.hw_comp_energy, pJ/access, from that root's constants) + halted.txt.
# Written to a .tmp dir then renamed, so a Drive dir with energy.json = complete result; sim_layers.sh skips those on resume.
set -e
R=$1; j=$(basename $R); n=${j%-*}; OUT=/content/drive/MyDrive/panther_runs/fig11/$j; f=$R/test/traces/$n/harwdare_stats.txt
[ -f $f ] || { echo "$j: no harwdare_stats.txt"; exit 1; }
rm -rf $OUT.tmp; mkdir -p $OUT.tmp; cp $f $OUT.tmp/
(cd $R/src && PYTHONPATH=$R:$R/include:$R/src MPLBACKEND=Agg /content/py27/bin/python -c "import json, hw_stats; json.dump(hw_stats.hw_comp_energy, open('$OUT.tmp/energy.json', 'w'), indent=1, sort_keys=True)")
grep -E 'Halted' $R/sim.log | tail -1 > $OUT.tmp/halted.txt || true
rm -rf $OUT; mv $OUT.tmp $OUT
