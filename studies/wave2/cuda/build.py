"""Build the W2-D5 benchmark with CUDA and the MSVC OpenMP runtime."""

import argparse
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).with_name("w2_d5_cuda_s5.cu")


def msvc_environment():
    vswhere = (
        Path(os.environ["ProgramFiles(x86)"])
        / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    )
    if not vswhere.is_file():
        raise FileNotFoundError("Install Visual Studio Build Tools with C++ support.")
    installation = subprocess.check_output(
        [str(vswhere), "-latest", "-version", "[17.0,18.0)", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath"],
        text=True,
    ).strip()
    if not installation:
        raise RuntimeError("Visual Studio 2022 x64 C++ Build Tools were not found.")
    vcvars = Path(installation) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    with TemporaryDirectory() as workdir:
        setup = Path(workdir) / "load-msvc.cmd"
        setup.write_text(f'@echo off\ncall "{vcvars}" >nul && set\n')
        output = subprocess.check_output(
            ["cmd.exe", "/d", "/u", "/c", setup.name],
            cwd=workdir, encoding="utf-16-le",
        )
    return dict(line.split("=", 1) for line in output.splitlines()
                if line and not line.startswith("=") and "=" in line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="sm_75", help="CUDA architecture (default: sm_75)")
    parser.add_argument("--output", required=True, type=Path, help="Destination DLL")
    args = parser.parse_args()
    if not re.fullmatch(r"sm_[0-9]+[af]?", args.arch):
        parser.error("--arch must be a CUDA architecture such as sm_75")
    if os.name != "nt":
        parser.error("this build requires Windows and the MSVC x64 compiler")

    cuda = os.environ.get("CUDA_PATH_V12_8") or os.environ.get("CUDA_PATH")
    if not cuda:
        parser.error("set CUDA_PATH to the CUDA Toolkit installation")
    nvcc = Path(cuda) / "bin" / "nvcc.exe"
    if not nvcc.is_file():
        parser.error(f"CUDA compiler not found: {nvcc}")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(nvcc), "-O3", "-std=c++17", f"-arch={args.arch}", "--cudart", "static",
         "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false",
         "-Xcompiler=/openmp,/fp:strict", "--shared", str(SOURCE.resolve()),
         "-o", str(output)],
        cwd=output.parent, env=msvc_environment(), check=True,
    )


if __name__ == "__main__":
    main()
