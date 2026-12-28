# Field comparison and reusable views

This increment builds on PR #993's embedded renderer. Select a field, enable
**Fixed color range**, enter its minimum/maximum in the field's solver units,
and Apply. The worker applies the same limits to the color and opacity transfer
functions, including subsequent time selections. Vector fields explicitly use
magnitude. Automatic per-frame scaling remains available when Fixed is unchecked.

**Save view** / **Load view** round-trip a small JSON parameter preset: field
association/name, representation, slice/clip percentage, yaw/pitch/zoom, color
limits, and selected dataset time. These files are parameter data, not executable
ParaView Python or state. Missing fields/times are rejected without substitution.
A rejected deferred preset keeps the last completed frame. Changing datasets
resets the color lock and slice position; comparison deliberately reapplies the
selected preset after loading each dataset.

**Clip X/Y/Z** selects one half-space at a percentage of the dataset bounds.
**Compare** opens two WHISPER panels, both using the selected field, color range,
time and viewing parameters. A fixed range and field are required. Each dataset
is fitted independently and slice/clip percentages are bounds-relative: they are
not necessarily identical physical planes or camera scales for different domains.
Verify common units, reference frames and time definitions before comparison.

Controls are disabled during an outstanding render to prevent silently dropped
field/time changes. Stop remains available. This is still rendered-frame
interaction, not continuous native widget interaction.

Validation: 30 focused tests pass with native ParaView 5.13.2, actual PNG
rendering and actual Linux Tk widgets. These include preset validation, readers,
clipping, field associations, probes, streamlines and a saved SU2 channel result.
See `PARAVIEW_NATIVE_RESULT_ACCEPTANCE.md` for evidence and reproduction. Windows
interaction, full-host and transient/multifile acceptance remain required. Passing
viewer tests does not establish numerical CFD accuracy.

## Probes and streamlines

Enter a coordinate in **Probe / streamline seed X Y Z**, select a field and click
**Probe field**. Point-associated arrays are interpolated; cell-associated arrays
are sampled from the containing cell. The result reports native components and
an explicit outside-dataset validity failure instead of fabricated zeros.

For **Streamlines**, select a point-associated three-component velocity vector,
enter a seed center, positive point-cloud radius and maximum integration length.
Coordinates and lengths use the mesh's units. The initial implementation uses
48 seeds, both directions and at most 2,000 steps. These are instantaneous
streamlines at the selected time, not transient particle pathlines. Empty
traces and incompatible fields report errors instead of displaying a false flow.
Seed position/radius/length are included in view presets and comparisons.

The native pipeline regression additionally exercises actual point probing and
streamline filters; helper tests verify same-name point/cell separation,
outside-domain masks and filter cleanup. The native render run also creates
actual PNGs. Windows interaction has not been tested.
