"""Pure validation of OpenMP runtime diagnostics, not a CPU utilization claim."""
import re
from .capacity import MAX_THREADS


def verify_openmp_environment(stderr: bytes, threads: int) -> None:
    """Require the loaded runtime to acknowledge the requested team limits.

    SU2's --help advertises --threads even in non-OpenMP builds. The OpenMP
    runtime's OMP_DISPLAY_ENV output distinguishes those builds. This proves
    runtime configuration, not that every region used N busy worker threads.
    """
    if type(threads) is not int or not 1 <= threads <= MAX_THREADS:
        raise ValueError('Invalid requested OpenMP thread count.')
    text = stderr.decode('utf-8', errors='replace')
    blocks = re.findall(r'OPENMP DISPLAY ENVIRONMENT BEGIN(.*?)OPENMP DISPLAY ENVIRONMENT END',
                        text, re.DOTALL)
    if not blocks:
        raise ValueError('OpenMP runtime was not confirmed. Select an OpenMP-enabled SU2 8.5.0 build '
                         'with OMP_DISPLAY_ENV support, or turn off Enable OpenMP. Logs are retained.')
    for block in blocks:
        values = {}
        for line in block.splitlines():
            match = re.fullmatch(r"\s*(?:\[(?:host|all)\]\s*)?(_OPENMP|OMP_NUM_THREADS|OMP_THREAD_LIMIT|OMP_DYNAMIC)\s*=\s*['\"]?([A-Za-z0-9]+)['\"]?\s*", line)
            if match:
                key, value = match.groups()
                if key in values:
                    raise ValueError('Ambiguous OpenMP runtime diagnostics; logs are retained.')
                values[key] = value.upper()
        if (not values.get('_OPENMP', '').isdigit()
                or values.get('OMP_NUM_THREADS') != str(threads)
                or values.get('OMP_THREAD_LIMIT') != str(threads)
                or values.get('OMP_DYNAMIC') != 'FALSE'):
            raise ValueError('OpenMP runtime settings differ from the requested thread count; logs are retained.')
