"""High-capacity CFD ceilings, not target resolutions or hardware guarantees.

Metadata, executable, token and log bounds remain separate from mesh payloads.
Keep process ceilings paired with oxcart_owned_process.capacity.
"""
MAX_NODES = 50_000_000
MAX_CELLS = 250_000_000
MAX_MESH_BYTES = 16 * 1024**3
MAX_OUTPUT_BYTES = 128 * 1024**3
MAX_SECONDS = 7 * 24 * 60 * 60
MAX_THREADS = 256
# Six faces per supported volume cell, points, volume rows and framing.
MAX_BOUNDARY_ELEMENTS = 6 * MAX_CELLS
MAX_LINES = MAX_NODES + MAX_CELLS + MAX_BOUNDARY_ELEMENTS + 4096
