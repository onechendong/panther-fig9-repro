#!/bin/bash
# usage: run.sh <puma-simulator dir> <puma-compiler dir>
set -e
SIM=$(cd $1 && pwd); C=$(cd $2 && pwd); KIT=$(cd $(dirname $0) && pwd); NET=mlpPanther
export MPLBACKEND=Agg
cd $SIM && git checkout -q include/config.py include/constants.py
python $KIT/make_config.py $SIM
make -s -C $C/src
cp $SIM/benchmarks/panther_benchmarks/$NET.cpp $C/test/
cd $C/test; export LD_LIBRARY_PATH=$C/src
rm -rf $NET $NET-*
make -s $NET.test && ./$NET.test > compile.log 2>&1
cp $SIM/test/utils/{generate-py.sh,input.py,populate.py} .
sed -i "s#^SIMULATOR_PATH *=.*#SIMULATOR_PATH=\"$SIM\"#" generate-py.sh populate.py
bash generate-py.sh > gen.log 2>&1
if grep -q Traceback gen.log; then grep -m1 -A12 Traceback gen.log; echo "instruction generation failed"; exit 1; fi
mkdir -p $SIM/test/testasm; rm -rf $SIM/test/testasm/$NET; cp -R $NET $SIM/test/testasm/
cd $SIM; rm -rf test/traces/$NET
if ! timeout ${SIM_TIMEOUT:-900} python src/dpe.py -n $NET > sim.log 2>&1; then echo "simulator failed"; tail -25 sim.log | cut -c1-300; exit 1; fi
tail -3 sim.log | cut -c1-300; ls test/traces/$NET | head
