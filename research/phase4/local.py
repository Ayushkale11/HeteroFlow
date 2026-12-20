"""Use a local Release build and the prepared Phase 3 images."""
import sys
sys.dont_write_bytecode = True
from run import ROOT, check_source, experiment, hardware, os, json, shutil
os.chdir(ROOT)
os.environ["OMP_DYNAMIC"] = "FALSE"
check_source()
base = ROOT/"build/phase4"
out = base/"results"
out.mkdir()
(out/"hardware.json").write_text(json.dumps(hardware(), indent=2))
for arm in ("gpu", "cpu"):
    log = base/(arm+"-tests.txt")
    if "100% tests passed" not in log.read_text() or "Skipped" in log.read_text():
        raise RuntimeError(log)
    shutil.copyfile(log, out/log.name)
experiment(ROOT/"build/gpu/heteroflow", out)
