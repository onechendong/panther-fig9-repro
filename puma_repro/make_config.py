"""Build include/config.py and include/constants.py for PANTHER MLP (training, analog OPA)
from the current root files, overriding only what differs. Run with Python 2.7."""
import io, os, re, sys

sim = sys.argv[1]

def read(p):
    return io.open(os.path.join(sim, p), encoding='utf-8').read()

def sub(text, name, value):
    # only the first definition: constants.py later re-assigns some names to themselves
    new, n = re.subn(r'(?m)^%s\s*=.*$' % name, '%s = %s' % (name, value), text, count=1)
    assert n == 1, '%s not found' % name
    return new

cfg = read('include/config.py')
cfg = sub(cfg, 'inference', '0')          # training mode: 3 MVMUs (f, b, d) per matrix
cfg = sub(cfg, 'num_tile_compute', '3')   # as in include/mlpPanther/config.py
# same ADC resolution everywhere (old mlpPanther config has only adc_res = 8)
cfg, n = re.subn(r'(?s)adc_res_new = \{.*?\}', 'adc_res_new = {}', cfg)
assert n == 1
io.open(os.path.join(sim, 'include/config.py'), 'w', encoding='utf-8').write(cfg)

con = read('include/constants.py')
# root constants.py carries the scaled (CMOS outer product) numbers;
# restore the analog OPA values found in include/mlpPanther/constants_panther.py
con = sub(con, 'xbar_op_lat', '20.0')
con = sub(con, 'xbar_op_pow', '4.44')
io.open(os.path.join(sim, 'include/constants.py'), 'w', encoding='utf-8').write(con)
