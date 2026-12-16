# PUMA toolchain on a Colab VM (CPU, ~10 min first time, idempotent): compiler /content/pc, simulator /content/ps1906, Python 2.7 env /content/py27.
# Simulator: training @ 244e5c7 (2019-06-27, last before adc_res_new, which the public compiler output cannot drive); compiler: only public snapshot (2019-04).
# py27: numpy 1.16.2 (>=1.16.3 refuses the converter's pickled .npy inputs; matplotlib 2.2.5 needs numpy C-API 0xc).
set -e
cd /content
[ -d pc ] || git clone -q https://github.com/illinois-impact/puma-compiler pc
[ -d ps1906 ] || { git clone -q -b training https://github.com/Aayush-Ankit/puma-simulator ps1906 && git -C ps1906 checkout -q 244e5c7; }
if [ ! -x py27/bin/python ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
  ./bin/micromamba create -y -q -p /content/py27 -c conda-forge python=2.7 numpy matplotlib >/content/py27.log 2>&1
  /content/py27/bin/pip install -q "numpy==1.16.2" >>/content/py27.log 2>&1
fi
PYTHONPATH=/content/ps1906:/content/ps1906/include:/content/ps1906/src MPLBACKEND=Agg /content/py27/bin/python -c "import numpy, matplotlib.pyplot; print('OK py27 numpy', numpy.__version__)"
(cd pc/src && make -j4 >/content/build.log 2>&1) || { tail -20 /content/build.log; exit 1; }
echo "OK libpuma; compiler $(git -C pc log --oneline -1 | cut -c1-7), simulator $(git -C ps1906 log -1 --format='%h %ad' --date=short)"
