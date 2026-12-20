"""Build a private, standalone Colab notebook from the current source tree."""
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
files = ["CMakeLists.txt", "src", "tests", "samples", "research/validation/inputs.csv",
         "research/validation/prepare.py", "research/congestion/inputs.csv",
         "research/phase2/monitor.py", "research/phase2/replay.py", "research/phase2/summary.py",
         "research/week10/check.py", "research/week11/compare.py"]
files += [f"research/{d}/analyze.py" for d in ("congestion", "operation", "pressure", "pixels")]
data = io.BytesIO()
with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as z:
    checks = []
    for rel in files:
        p = root / rel
        for file in sorted(p.glob("*")) if p.is_dir() else [p]:
            if not file.is_file() or file.suffix not in (".py",".hpp",".cpp",".cu",".cmake",".csv",".png",".txt"):
                continue
            key = file.relative_to(root).as_posix()
            raw = file.read_bytes()
            if file.suffix != ".png":
                raw = raw.replace(b"\r\n", b"\n")
            if key.startswith(("src/", "tests/")) or key == "CMakeLists.txt":
                checks.append(hashlib.sha256(raw).hexdigest()+"  "+key)
            z.writestr(key, raw)
    (here / "checksums.txt").write_text("\n".join(checks)+"\n")
    for file in ("run.py", "checksums.txt"):
        z.writestr("research/phase4/" + file, (here/file).read_bytes())
blob = data.getvalue()
cells = []


def cell(kind, body, hidden=False):
    entry = dict(cell_type=kind, source=body.strip().splitlines(True), metadata={})
    if kind == "code":
        entry.update(execution_count=None, outputs=[])
    if hidden:
        entry["metadata"]["cellView"] = "form"
    cells.append(entry)


cell("markdown", """# HeteroFlow | Phase 4 cross-machine validation
Keep this notebook private. It contains project source and tests for hardware-aware CPU selection. No credentials or Drive mount are required.

Select **Runtime → Change runtime type → GPU** in a free Colab session. If a GPU is unavailable, stop and try later. Run the cells in order. The first cell checks the assigned CPU and GPU. The next cells install dependencies in the temporary runtime, run 216 matched Sobel batches and download a ZIP with the results. Keep the session open until you have the ZIP. No results are published.""")
cell("code", """import os, shutil, subprocess, sys
from pathlib import Path
if not shutil.which('nvidia-smi'):
    raise RuntimeError('No GPU assigned. Select a GPU runtime and reconnect.')
subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap,driver_version', '--format=csv'], check=True)
print(next(x for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')))
print('Available CPU affinity count', len(os.sched_getaffinity(0)))""")
cell("code", """#@title Unpack the pinned HeteroFlow source and check its integrity
import base64, hashlib, io, tempfile, zipfile
source = base64.b64decode('PAYLOAD')
if hashlib.sha256(source).hexdigest() != 'DIGEST':
    raise RuntimeError('Notebook payload was modified.')
project = Path(tempfile.mkdtemp(prefix='heteroflow-'))
with zipfile.ZipFile(io.BytesIO(source)) as archive:
    archive.extractall(project)
runner = project / 'research/phase4/run.py'
subprocess.run([sys.executable, '-B', runner, '--check'], check=True)
print('Preflight passed. Project folder', project)""".replace("PAYLOAD",base64.b64encode(blob).decode()).replace("DIGEST",hashlib.sha256(blob).hexdigest()),True)
cell("code", """# Install build dependencies only inside the hosted runtime.
subprocess.run(['apt-get', 'update', '-qq'], check=True)
subprocess.run(['apt-get', 'install', '-y', '-qq', 'build-essential', 'cmake', 'libopencv-imgcodecs-dev'], check=True)
import cv2, numpy
print('OpenCV', cv2.__version__, 'NumPy', numpy.__version__)
job = subprocess.run([sys.executable, '-B', runner], cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(job.stdout[-3200:])
job.check_returncode()""")
cell("code", """from google.colab import files
archives = sorted((project / 'build').glob('phase4-*/phase4-results.zip'), key=lambda f: f.stat().st_mtime)
if not archives:
    raise RuntimeError('No completed experiment. Check the previous cell.')
print((archives[-1].parent / 'results/comparison.txt').read_text())
files.download(str(archives[-1]))""")
notebook = dict(nbformat=4, nbformat_minor=0, metadata=dict(accelerator="GPU",
                kernelspec=dict(name="python3",display_name="Python 3")), cells=cells)
(here/"HeteroFlow-Phase4.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n",encoding="utf-8")

# A separate notebook for hosts with no GPU allocation.
with zipfile.ZipFile(data, "a", compression=zipfile.ZIP_DEFLATED) as z:
    for name in ("cpu_pair.cpp", "cpu_pair.py"):
        z.write(here/name, "research/phase4/"+name)
control = data.getvalue()
unpack = "".join(cells[2]["source"]).split("subprocess.run(")[0]
unpack = unpack.replace(base64.b64encode(blob).decode(),base64.b64encode(control).decode())
unpack = unpack.replace(hashlib.sha256(blob).hexdigest(),hashlib.sha256(control).hexdigest())
install = "".join(cells[3]["source"]).split("job =")[0]
cells.clear()
del notebook["metadata"]["accelerator"]
cell("markdown", "# HeteroFlow CPU control experiment\nCPU-only Release tests and matched grayscale + Sobel trials on Seneca and Aukerman. No CUDA or Drive mount.")
cell("code", "import os, shutil, subprocess, sys\nfrom pathlib import Path\n"+unpack, True)
cell("code", install + """os.chdir(project)
os.environ['OMP_DYNAMIC']='FALSE'
def run(*args):
    subprocess.run(args,check=True)
run('cmake','-S','.','-B','build/cpu','-DCMAKE_BUILD_TYPE=Release','-DHETEROFLOW_CUDA=OFF')
run('cmake','--build','build/cpu','-j','2')
run('ctest','--test-dir','build/cpu','--output-on-failure','--no-tests=error','-O',project/'cpu-tests.txt')
run(sys.executable,'research/validation/prepare.py')
run(sys.executable,'-B','research/phase4/cpu_pair.py','build/control')
shutil.copyfile('cpu-tests.txt','build/control/cpu-tests.txt')
from google.colab import files
files.download(shutil.make_archive('phase4-cpu','zip','build/control'))""")
(here/"HeteroFlow-CPU.ipynb").write_text(json.dumps(notebook, indent=1)+"\n")
