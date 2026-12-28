"""Progress follows observed work and reserves completion for validated output."""
from whisper.workbench.mesh_progress import MeshProgress


def test_partial_phases_and_repeated_native_tails_do_not_regress():
    progress = MeshProgress(3)
    progress.stage('Importing STEP solids (declared units converted to metres)')
    assert progress.value == 5
    progress.feed('Info : [ 50%] Meshing surface 12 (Plane)\n')
    assert progress.value == 42.5
    progress.feed('Info : [ 10%] Meshing curve 1\nInfo : [ 30%] Meshing surface 8\n')
    assert progress.value == 42.5
    progress.stage('Generating tetrahedral fluid volume')
    progress.feed('Info : [ 50%] Meshing volume 1\n')
    assert progress.value == 72.5
    progress.stage('Writing Gmsh SU2 mesh and checking file integrity')
    assert progress.value == 94
    progress.stage('Checking completed mesh')
    assert progress.value == 98 and not progress.finished
    progress.complete()
    assert progress.value == 100 and progress.finished
    progress.feed('Info : Meshing 1D...')
    assert progress.value == 100
    progress.reset()
    assert progress.value == 0 and not progress.finished


def test_2d_mesh_generation_log_does_not_claim_validated_completion():
    progress = MeshProgress(2)
    progress.feed('WHISPER_STAGE: Generating surface and boundary-layer cells\n')
    assert progress.value == 25
    progress.feed('Info : [100%] Meshing surface 1 (Plane)\nInfo : Done meshing 2D\n')
    assert progress.value == 90
    progress.stage('Mesh generation complete')
    assert progress.value == 98 and not progress.finished
    progress.feed('Error: output cannot be written\n')
    assert progress.value < 100


def test_unknown_and_invalid_progress_leave_observed_work_unchanged():
    progress = MeshProgress()
    progress.stage('Generating tetrahedral fluid volume')
    progress.feed('Info : [ 999%] Meshing volume 1\nnot a progress message\n')
    progress.stage(None)
    assert progress.value == 60
