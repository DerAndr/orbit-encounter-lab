"""Install the native one-AU Earth J2 gate on a single-particle ASSIST model in WSL."""
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path

import assist
import rebound


BASE = Path(__file__).resolve().parent
from .model_paths import CACHE
from .compiler import compile_shared


@lru_cache(maxsize=1)
def native():
    source = BASE / "apophis_forces_gate.c"
    rheaders = Path(rebound.__file__).parent
    aheaders = CACHE / "assist-headers"
    key = hashlib.sha256()
    for path in (source, aheaders/"assist.h", aheaders/"forces.h", rheaders/"rebound.h"):
        key.update(path.read_bytes())
    directory = CACHE / "native"
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / ("gate-"+key.hexdigest()[:16]+".so")
    if not binary.exists():
        compile_shared(source, binary, aheaders, rheaders)
    lib=ct.CDLL(str(binary))
    pointer=ct.c_void_p
    lib.bind_gate.argtypes=[pointer,pointer]
    lib.bind_gate.restype=None
    lib.bind_gate(assist.clibassist.assist_additional_forces,assist.clibassist.assist_all_ephem)
    lib.install_gate.argtypes=[ct.POINTER(rebound.Simulation),ct.c_int]
    lib.install_gate.restype=ct.c_int
    sizes=(ct.c_size_t*12)()
    lib.gate_layout.argtypes=[ct.POINTER(ct.c_size_t)]
    lib.gate_layout.restype=None
    lib.gate_layout(sizes)
    expected=[getattr(rebound.Simulation,s).offset for s in ("t","_particles","extras","_additional_forces")]
    expected += [rebound.Particle.x.offset]
    expected += [getattr(assist.Extras,s).offset for s in ("ephem","_ephem_cache","_forces")]
    expected += [getattr(assist.Ephem,s).offset for s in ("jd_ref","J2E","Re_eq")]
    expected += [rebound.Particle.ax.offset]
    if list(sizes)!=expected:
        raise RuntimeError(f"Native gate ABI mismatch: {list(sizes)} versus {expected}")
    return lib


def apply_gate(model, pole_of_date=False):
    """Keep model and clone parameters. Earth J2 inside 1 AU: fixed or IAU_EARTH pole."""
    if getattr(model,"_one_au_j2_gate",False):
        if model._earth_pole_of_date != pole_of_date:
            raise ValueError("Create a fresh reference to select a different Earth pole")
        return model
    lib=native()
    setup=model.setup
    model.ephem.J3E=model.ephem.J4E=0.
    def gated_setup(t,y):
        sim,extra=setup(t,y)
        if lib.install_gate(ct.byref(sim),int(pole_of_date)):
            raise RuntimeError("The Earth gate requires one barycentric particle and original ASSIST forces")
        return sim,extra
    model.setup=gated_setup
    model._one_au_j2_gate=True
    model._earth_pole_of_date=pole_of_date
    return model
