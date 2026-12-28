"""Run a bounded native M6 2x2 stack/termination mesh screening experiment.

Serial Linux/WSL acquisition only. This does not solve flow, locate a shock,
adapt to a solution, or establish numerical/physical qualification.
"""
import argparse
import json
from pathlib import Path

from whisper.qualification.capture import fresh
from whisper.qualification.native_wing import WingPlan, acquire_wing, inspect_wing
from whisper.qualification.wing_case import LAYER_PROFILES
from whisper.qualification.wing_mesh_study import mesh_summary
from whisper.qualification.wing_layer_profiles import finalize_layer_profiles, inspect_layer_profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, help='Offline mirror of pinned STEP/reference assets.')
    parser.add_argument('output', type=Path)
    parser.add_argument('--runtime', default='/usr/lib/openfoam/openfoam2606')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.sources.resolve()):
        parser.error('Output must be outside the read-only source mirror.')
    root = fresh(args.output)
    for profile in LAYER_PROFILES:
        plan = WingPlan(
            runtime={'root': args.runtime}, mode='mesh', surface_level=5,
            wall_treatment='wall_resolved', layer_shrinker='displacement_laplacian',
            layer_profile=profile, stage_timeout_seconds=900,
        )
        capture = root/profile
        report = acquire_wing(capture, plan, sources=args.sources,
                              progress=lambda stage: print(profile, stage, flush=True))
        reproduced = inspect_wing(capture)
        if report != reproduced:
            raise ValueError('Native profile did not reproduce exactly.')
        summary = mesh_summary(report)
        summary["profile"] = profile
        print(json.dumps({'profile': profile, 'mesh_screening': summary['mesh_screening'],
                          'gates': summary['gates']}), flush=True)
    finalize_layer_profiles(root)
    inspect_layer_profiles(root)


if __name__ == '__main__':
    main()
