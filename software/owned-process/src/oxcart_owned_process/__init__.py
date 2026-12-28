"""Independent bounded Windows ownership primitives. Importing starts no process."""
__version__ = "0.3.1"
API_VERSION = 1
MESH_API_VERSION = 1
CAPACITY_API_VERSION = 1
OPENMP_API_VERSION = 1


def require_compatible():
    """Known API-1 releases only; future versions need explicit review."""
    if type(API_VERSION) is not int or API_VERSION != 1 or __version__ not in ("0.1.0", "0.2.0", "0.3.0", "0.3.1"):
        raise RuntimeError("Owned execution requires reviewed oxcart-owned-process 0.1.0, 0.2.0 or 0.3.0 or 0.3.1 / API 1")


def require_mesh_compatible():
    require_compatible()
    if __version__ not in ("0.2.0", "0.3.0", "0.3.1") or type(MESH_API_VERSION) is not int or MESH_API_VERSION != 1:
        raise RuntimeError("Owned meshing requires oxcart-owned-process 0.2.0 or 0.3.0 or 0.3.1 / mesh API 1")


def require_high_capacity():
    require_compatible()
    if __version__ not in ("0.3.0", "0.3.1") or type(CAPACITY_API_VERSION) is not int or CAPACITY_API_VERSION != 1:
        raise RuntimeError("High-capacity CFD requires oxcart-owned-process 0.3.0 or 0.3.1 / capacity API 1")


def require_openmp_compatible():
    """Refuse older owners before any OpenMP probe or launch."""
    require_high_capacity()
    if __version__ != "0.3.1" or type(OPENMP_API_VERSION) is not int or OPENMP_API_VERSION != 1:
        raise RuntimeError("Windows OpenMP requires oxcart-owned-process 0.3.1 / OpenMP API 1")
