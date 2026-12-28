"""Verify saved native SALOME results without reinstalling or remeshing."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


PROFILES = {"sphere": "test_native_salome_external_sphere", "vulcan": "test_native_salome_vulcan"}


def verify_native_run(directory, case="sphere"):
    if case not in PROFILES:
        raise ValueError(f"Unknown native case: {case}")
    root = Path(directory)
    cases = ET.parse(root / "native.xml").getroot().findall(".//testcase")
    if len(cases) != 1 or cases[0].get("name") != PROFILES[case]:
        raise ValueError(f"Expected exactly the native {case} test in the report.")
    if any(cases[0].find(tag) is not None for tag in ("skipped", "failure", "error")):
        raise ValueError(f"Native {case} test did not pass; see native.log and native.xml.")
    # pytest also creates a *current directory link pointing to the numbered
    # test directory. Count its receipt only once, using the resolved path.
    receipts = {path.resolve(strict=True) for path in
                (root / "pytest-work").glob("*/native/roundtrip.json")}
    if len(receipts) != 1:
        raise ValueError(f"Expected exactly one native read-back receipt; found {len(receipts)} distinct files.")
    receipt = json.loads(next(iter(receipts)).read_text(encoding="utf-8"))
    if receipt.get("status") != f"native_{case}_roundtrip_pass":
        raise ValueError("Native read-back receipt did not pass.")
    mesh = receipt["reports"]["MED"]
    return (f"WHISPER NATIVE {case.upper()} PASS: {mesh['nodes']} nodes, {mesh['cells']} tetrahedra; "
            "metre scale, named boundaries and MED/UNV connectivity verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Saved native results directory")
    parser.add_argument("--case", choices=sorted(PROFILES), default="sphere")
    args = parser.parse_args()
    try:
        message = verify_native_run(args.directory, args.case)
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
        parser.exit(1, f"Native result verification failed: {exc}\n")
    (args.directory / "PASS.txt").write_text(message + "\n", encoding="utf-8")
    print(message)
    print("Results:", args.directory)


if __name__ == "__main__":
    main()
