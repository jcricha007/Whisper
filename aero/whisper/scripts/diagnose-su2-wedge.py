"""Bounded SU2 startup diagnosis. This does not run or qualify a CFD solution."""
import argparse
import hashlib
import json
from pathlib import Path
from whisper.execution import run_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    if not executable.is_file(): parser.error('Choose the installed SU2_CFD executable.')
    root = args.output.absolute()
    root.mkdir(parents=False, exist_ok=False)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    before = digest(executable)
    cases = [('empty', ''), ('su2-missing', 'SOLVER= EULER\nMESH_FORMAT= SU2\nMESH_FILENAME= missing.su2\n'),
             ('cgns-missing', 'SOLVER= EULER\nMESH_FORMAT= CGNS\nMESH_FILENAME= missing.cgns\n')]
    results = []
    for name, config in cases:
        folder = root/name; folder.mkdir()
        (folder/'probe.cfg').write_bytes(config.encode('ascii'))
        run = run_process(command=[str(executable), 'probe.cfg', '-t', '1'],
                          working_directory=folder, stdout_path=folder/'stdout.txt',
                          stderr_path=folder/'stderr.txt', timeout_seconds=20)
        code = run.return_code
        results.append({'case': name, 'return_code': code,
                        'return_code_hex': None if code is None else f'0x{code & 0xffffffff:08x}',
                        'timed_out': run.timed_out, 'seconds': run.elapsed_seconds,
                        'files_sha256': {p.name: digest(p) for p in folder.iterdir()}})
    report = {'scope': 'startup diagnosis only; no native CFD fields or numerical acceptance',
              'executable_sha256_before': before, 'executable_sha256_after': digest(executable),
              'cases': results}
    (root/'diagnostic.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
