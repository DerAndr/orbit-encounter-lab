"""Build the same FP64 orbit step for MSVC CPU and NVIDIA CUDA on Windows."""
import argparse
import os
from pathlib import Path
import subprocess
import numpy as np
from scipy.integrate._ivp import dop853_coefficients as rk

BASE = Path(__file__).resolve().parent
build = BASE / "build"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--roundoff", choices=["legacy", "strict", "compensated"], default="compensated",
                    help="Compensated by default; legacy uses the original compiler arithmetic in build/")
parser.add_argument("--arch", default="sm_75", help="CUDA architecture for your GPU")
parser.add_argument("--legacy-encounters", action="store_true",
                    help="Reproduce the original endpoint-sign locator in build/legacy_encounters/")
options = parser.parse_args()
mode = options.roundoff
if options.legacy_encounters:
    build = build / "legacy_encounters"
if mode != "legacy":
    build = build / f"roundoff_{mode}"
build.mkdir(parents=True, exist_ok=True)
assert rk.N_STAGES == 12
lines = []


def compensated_stage(terms, final=False):
    instructions = ["for(int k=0;k<6;++k) {", "    Sum increment{};"]
    instructions.extend(f"    increment.add({term});" for term in terms)
    instructions.append("    double delta = h * increment.value() + remainder.x[k];")
    if final:
        instructions += ["    Sum state{y.x[k],0.0};", "    state.add(delta);",
                         "    y.x[k] = state.hi;", "    remainder.x[k] = state.lo;"]
    else:
        instructions.append("    stage.x[k] = y.x[k] + delta;")
    return instructions + ["}"]


for i in range(12):
    terms = [f"({a:.17g})*deriv[{j}].x[k]" for j,a in enumerate(rk.A[i,:i]) if a]
    if terms:
        if mode == "compensated":
            lines.extend(compensated_stage(terms))
        else:
            lines.append("for(int k=0;k<6;++k) stage.x[k]=y.x[k]+h*("+"+".join(terms)+");")
    lines.append(f"derivative({'stage' if terms else 'y'},stages+{i}*FIELDS,mu,deriv[{i}]);")
terms = [f"({a:.17g})*deriv[{j}].x[k]" for j,a in enumerate(rk.B) if a]
if mode == "compensated":
    lines.extend(compensated_stage(terms, final=True))
else:
    lines.append("for(int k=0;k<6;++k) y.x[k]+=h*("+"+".join(terms)+");")
(build/"rk_steps.h").write_text("\n".join(lines))
(build/"rk_coeffs.h").write_text("// DOP853 coefficients are expanded in rk_steps.h.\n")
vsroot = Path(os.environ["ProgramFiles(x86)"])/"Microsoft Visual Studio"
vswhere = vsroot/"Installer/vswhere.exe"
vs = subprocess.check_output([str(vswhere),"-latest","-products","*","-requires",
    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"],text=True).strip()
if not vs:
    raise RuntimeError("Visual Studio C++ BuildTools not found")
cuda_root = os.environ.get("CUDA_PATH_V12_8") or os.environ.get("CUDA_PATH")
if not cuda_root:
    raise RuntimeError("CUDA Toolkit is required. Set CUDA_PATH to the Toolkit installation.")
cuda = Path(cuda_root)
flags = ""
if mode != "legacy":
    flags = "--fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=/fp:strict "
if mode == "compensated":
    flags += "-DORBIT_COMPENSATED "
if options.legacy_encounters:
    flags += "-DORBIT_LEGACY_ENCOUNTERS "
command = f'call "{vs}/VC/Auxiliary/Build/vcvars64.bat" && "{cuda}/bin/nvcc.exe" -O3 -std=c++17 -arch={options.arch} --cudart static -Xcompiler=/openmp {flags}-I . --shared "{BASE}/orbit.cu" -o orbit.dll'
(build/"compile.cmd").write_text("@echo off\n"+command+"\n")
subprocess.run(["cmd","/d","/c","compile.cmd"],cwd=build,check=True)
