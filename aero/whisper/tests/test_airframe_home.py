"""Rendered viewport regressions; the illustrative preview is not CFD evidence."""
import gc
from types import SimpleNamespace

import numpy as np
import pytest
from mpl_toolkits.mplot3d import proj3d
from whisper.airframe_sample import sample_preview, validate_sample_step


@pytest.fixture
def home():
    import tkinter as tk

    from whisper.workbench.workflow_ui import AirframeHome

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display is required.")
    frame = AirframeHome(root, SimpleNamespace(ui_font="DejaVu Sans"))
    frame.pack(fill="both", expand=True)
    try:
        yield root, frame
    finally:
        frame.destroy()
        root.destroy()
        del frame, root
        gc.collect()


def projected_points(frame):
    points = np.array([p for c in frame.preview["curves"] for p in c["points_m"]])
    x, y, _ = proj3d.proj_transform(*points.T, frame.axes.get_proj())
    return frame.axes.transData.transform(np.column_stack((x, y)))


def cube_target_event(cube, label):
    """Click a rendered polygon, rather than calling the camera method directly."""
    item = cube.find_withtag('target:' + label)[0]
    xy = cube.coords(item)
    return SimpleNamespace(x=sum(xy[::2]) / (len(xy) / 2),
                           y=sum(xy[1::2]) / (len(xy) / 2))


def test_cube_snaps_all_faces_edges_corners_and_opposites(home):
    from whisper.workbench.view_cube import TARGETS, camera_angles

    root, frame = home
    root.geometry('1100x740'); root.update()
    assert len(TARGETS) == 26
    for label, normal, _ in TARGETS:
        expected = camera_angles(normal)
        frame.view(*expected)
        frame.canvas.draw()
        event = cube_target_event(frame.view_cube, label)
        assert frame.view_cube.target_at(event) == label
        frame.view_cube.select_face(event)
        assert (frame.axes.elev, frame.axes.azim, frame.axes.roll) == (*expected, 0)
        frame.canvas.draw()
        frame.view_cube.select_face(cube_target_event(frame.view_cube, label), opposite=True)
        assert (frame.axes.elev, frame.axes.azim) == camera_angles(tuple(-n for n in normal))


def test_cube_tracks_camera_and_stays_in_upper_right_without_footer(home):
    root, frame = home
    assert frame.canvas.toolbar is None
    for size in ('1100x740', '1680x720', '800x600'):
        root.geometry(size); root.update()
        cube = frame.view_cube
        assert cube.winfo_ismapped()
        assert cube.winfo_y() == 10
        assert cube.winfo_x() + cube.winfo_width() == frame.viewport.winfo_width() - 10
        widget = frame.canvas.get_tk_widget()
        assert widget.winfo_height() == frame.viewport.winfo_height()
        assert frame.viewport.winfo_children() == [widget, cube]
    frame.axes.view_init(elev=0, azim=180, roll=0)
    frame.canvas.draw()
    assert frame.view_cube.find_withtag('face:front')
    assert not frame.view_cube.find_withtag('face:rear')
    before = frame.view_cube.coords(frame.view_cube.find_withtag('face:front')[0])
    frame.axes.view_init(elev=0, azim=180, roll=35)
    frame.canvas.draw()
    assert frame.view_cube.coords(frame.view_cube.find_withtag('face:front')[0]) != before
    frame.axes.view_init(elev=0, azim=0)
    frame.canvas.draw()
    assert frame.view_cube.find_withtag('face:rear')
    assert not frame.view_cube.find_withtag('face:front')


def test_wheel_zoom_and_cube_fit_reset_without_toolbar(home):
    root, frame = home
    root.geometry('1100x740'); root.update()
    original = frame.axes.get_xlim()
    frame.zoom_view(SimpleNamespace(inaxes=frame.axes, step=1))
    zoomed = frame.axes.get_xlim()
    assert zoomed[1] - zoomed[0] < original[1] - original[0]
    frame.zoom_view(SimpleNamespace(inaxes=None, step=1))
    assert frame.axes.get_xlim() == zoomed
    frame.view_cube.fit_view()
    assert frame.axes.get_xlim() == original
    frame.view(0, 180)
    frame.view_cube.reset_view()
    assert (frame.axes.elev, frame.axes.azim, frame.axes.roll) == (22, -125, 0)
    frame.canvas.draw()
    assert all(frame.figure.bbox.contains(*p) for p in projected_points(frame))


def test_cube_disconnects_on_destroy(home):
    root, frame = home
    root.geometry('1100x740'); root.update()
    canvas, cube = frame.canvas, frame.view_cube
    draw_id, scroll_id = frame._cube_draw_id, frame._scroll_id
    frame.destroy()
    root.update()
    assert cube.preview is None
    assert draw_id not in canvas.callbacks.callbacks.get('draw_event', {})
    assert scroll_id not in canvas.callbacks.callbacks.get('scroll_event', {})


@pytest.mark.parametrize("size", ["1100x740", "1440x940", "1680x720"])
def test_presets_and_fit_recover_complete_airframe_after_zoom_pan(home, size):
    root, frame = home
    root.geometry(size)
    root.update()
    for elevation, azimuth in [(22, -125), (90, -90), (0, -90), (0, 180)]:
        # Reproduce a previous pan/zoom before switching view.
        frame.axes.set_xlim(1.3, 1.4)
        frame.axes.set_ylim(-0.1, 0.1)
        frame.view(elevation, azimuth)
        frame.canvas.draw()
        projected = projected_points(frame)
        width, height = frame.figure.bbox.size
        assert np.all(projected > 5)
        assert np.all(projected < np.array([width - 5, height - 5]))

    frame.axes.view_init(elev=31, azim=48, roll=12)
    frame.axes.set_zlim(4, 5)
    frame.fit_view()
    frame.canvas.draw()
    assert (frame.axes.elev, frame.axes.azim, frame.axes.roll) == (31, 48, 12)
    assert all(frame.figure.bbox.contains(*p) for p in projected_points(frame))


@pytest.mark.parametrize("pixel_ratio", [1, 2])
def test_zoomed_airframe_renders_and_accepts_input_outside_inner_square(home, pixel_ratio):
    root, frame = home
    root.geometry("1440x740")
    root.update()
    frame.canvas._set_device_pixel_ratio(pixel_ratio)
    frame.view(0, -90)
    frame.axes.set_box_aspect(frame.axes.get_box_aspect(), zoom=2)
    frame.canvas.draw()
    width, height = frame.canvas.get_width_height(physical=True)
    assert width > 1.5 * height
    assert frame.axes.bbox.x0 > 20
    assert frame.canvas.inaxes((10, height / 2)) is frame.axes
    assert frame.canvas.inaxes((width - 10, height / 2)) is frame.axes

    # Check actual pixels, not just the configured clip rectangle. The enlarged
    # model crosses the old square boundary but is still inside the canvas.
    pixels = np.asarray(frame.canvas.buffer_rgba())[:, :, :3].astype(int)
    background = np.array([238, 243, 248])
    outside = np.ones((height, width), dtype=bool)
    outside[:, int(frame.axes.bbox.x0):int(frame.axes.bbox.x1) + 1] = False
    colored = np.max(np.abs(pixels - background), axis=2) > 20
    assert np.count_nonzero(colored & outside) > 1000
    assert all(c.get_clip_box().bounds == frame.figure.bbox.bounds
               for c in frame.axes.collections)

    root.geometry("1200x850")
    root.update()
    frame.canvas.draw()
    assert all(c.get_clip_box().bounds == frame.figure.bbox.bounds
               for c in frame.axes.collections)
    assert frame.canvas.inaxes((10, frame.figure.bbox.height / 2)) is frame.axes


def test_pointer_guidance_targets_actual_worktree_and_quotes_powershell(tmp_path):
    preview = sample_preview()
    checkout = tmp_path / "Engineer's review checkout"
    source = checkout / preview["step_path"]
    source.parent.mkdir(parents=True)
    source.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError) as caught:
        validate_sample_step(source)
    message = str(caught.value)
    assert "git -C '" + str(checkout).replace("'", "''") + "' lfs pull" in message
    assert "--exclude= origin" in message
    assert preview["step_path"] in message


def test_external_pointer_guidance_does_not_invent_a_checkout(tmp_path):
    source = tmp_path / "selected.step"
    source.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError) as caught:
        validate_sample_step(source)
    assert "from your OXCART checkout" in str(caught.value)
    assert "git -C" not in str(caught.value)
