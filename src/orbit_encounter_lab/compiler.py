"""Compile the native stage kernel and Earth J2 force gate."""
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile


def compile_shared(source, output, first_include, second_include, *flags):
    command = shlex.split(os.environ.get("CC", "cc"))
    if not command or shutil.which(command[0]) is None:
        raise RuntimeError("A C compiler is required. Install build-essential or set CC.")
    with NamedTemporaryFile(dir=output.parent, suffix=".so", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        subprocess.run(
            command + [
                "-O3", "-shared", "-fPIC", "-nostdlib", *flags,
                "-I", str(first_include), "-I", str(second_include),
                str(source), "-o", str(temporary),
            ],
            check=True,
        )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
