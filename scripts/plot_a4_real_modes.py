"""Compare phase-aligned leading SPOD modes on a portrait A4 page."""
import argparse
import json

import h5py
import hdf5plugin  # Register compressed HDF5 filters.
import matplotlib
import numpy as np
import torch
from dotenv import load_dotenv

from convert_surface import ROOT, configured_path
from mode_similarity_study import POLARS, prefix_basis, read_case
from plot_full_chord_mode_energy import CASES
from plot_band_mode_magnitude import chord_limits, replace_masked_values, separation_markers
from plot_style import STYLE, export
from reference_scales import halfspan

TARGETS = np.array([.10, .15, .20, .25, .40, .60])
SPEED_SUFFIX = '_no_sign_filter_no_amplitude_filter_slope_only_segments48_stmax0.7_minslope4'


def mean_along_shock_speed(output, key, frequencies):
    path = (output/'psp/working/displacement_directional' /
            f'polar_{key}_surface_band_speed{SPEED_SUFFIX}.npz')
    estimates = []
    with np.load(path) as data:
        edges = data['span_edges']
        # Use the outer half, as in the existing mean-speed comparison.
        span = edges[:-1] >= .5-1e-12
        widths = np.diff(edges)[span]
        for frequency in frequencies:
            index = int(np.argmin(abs(data['St'] - frequency)))
            speed = data['speed'][span, index]
            valid = np.isfinite(speed)
            assert valid.any(), (key, frequency)
            mean = float(np.average(speed[valid], weights=widths[valid]))
            outboard = float(np.average(speed[valid] > 0, weights=widths[valid]))
            direction = 'mixed'
            if abs(mean) >= .5:
                if mean > 0 and outboard >= .60:
                    direction = 'outboard'
                elif mean < 0 and outboard <= .40:
                    direction = 'inboard'
            estimates.append(dict(velocity_bin_St=float(data['St'][index]),
                                  mean_m_per_s=mean, outboard_fraction=outboard,
                                  direction=direction))
    return estimates


def aligned_real(modes, weights):
    moment = weights @ (modes**2)
    phase = .5*np.angle(moment)
    real = (modes*np.exp(-1j*phase)).real
    peak = np.argmax(np.abs(real), axis=0)
    sign = np.where(real[peak, np.arange(real.shape[1])] < 0, -1, 1)
    expected = .5*(weights @ np.abs(modes)**2 + np.abs(moment))
    np.testing.assert_allclose(weights @ real**2, expected, rtol=1e-12)
    limit = np.quantile(np.abs(modes), .95, axis=0)
    return real*sign/limit, phase + np.where(sign < 0, np.pi, 0), limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--animate', action='store_true')
    parser.add_argument('--inpaint-masked', action='store_true',
                        help='Replace masked PSP pixels by interpolation from retained pixels')
    parser.add_argument('--st-targets', type=lambda s: [float(v) for v in s.split(',')],
                        default=None, metavar='ST1,ST2,...',
                        help='Custom Strouhal targets, comma separated')
    parser.add_argument('--inverse', action='store_true',
                        help='Swap the layout: St along the columns and cases along the rows, '
                             'or the reverse of the automatic choice')
    parser.add_argument('--isolines', action='store_true',
                        help='Draw 25/50/75 percent chord and span isolines as in the mean Cp figure')
    args = parser.parse_args()
    targets = np.array(args.st_targets) if args.st_targets else TARGETS
    if len(targets) < 1:
        parser.error('--st-targets must contain at least one value')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import Normalize

    load_dotenv(ROOT/'.env')
    torch.set_num_threads(4)
    output = configured_path('OUTPUT_DIR')
    destination = output/'psp/exploratory/figures/a4_real_modes'
    paper_destination = output/'psp/paper/figures/a4_real_modes'
    working = output/'psp/working/a4_real_modes'
    for folder in (destination, paper_destination, working):
        folder.mkdir(parents=True, exist_ok=True)
    with np.load(output/'psp/working/polar_0258/fields.npz') as data:
        reference_span = -data['coordinates'][..., 1]/1000
    upper = reference_span.max()
    norm = Normalize(-1, 1)
    frames = 48
    if args.animate:
        from animate_psp_modes import reconstruct
        from matplotlib.animation import FFMpegWriter
    markers = separation_markers(output)
    prepared = {}
    for key in CASES:
        case = read_case(output, key)
        prefix_basis(case, working)
        bins = np.abs(case['St'][:, None] - targets).argmin(axis=0)
        speeds = mean_along_shock_speed(output, key, case['St'][bins])
        modes = (case['basis'].to(torch.complex128) @ case['coeff'][:, bins]).numpy()
        if key == 'azdes':
            with h5py.File(output/'surface/geometry.h5') as geometry:
                zone = geometry['zones/z000000']
                xy = zone['points'][:, :2]
                faces = zone['topology'][:]
            edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
            edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
            outline = xy[edges[counts == 1]]
            title = 'AZDES\n$\\alpha=4.0^\\circ$'
            grid = None
        else:
            with np.load(output/'psp/working'/f'polar_{key}'/'fields.npz') as data:
                grid = data['coordinates']
            np.testing.assert_array_equal(grid.reshape(-1, 3)[case['indices']], case['coordinates'])
            xy = case['coordinates'][:, :2]*[.001, -.001]
            perimeter = np.concatenate((grid[0], grid[1:, -1], grid[-1, -2::-1], grid[-2:0:-1, 0]))
            perimeter = perimeter[:, :2]*[.001, -.001]
            outline = np.stack((perimeter, np.roll(perimeter, -1, axis=0)), axis=1)
            faces = None
            title = 'uPSP\n' + rf'$\alpha={POLARS[key]:.1f}^\circ$'
        prepared[key] = dict(case=case, bins=bins, speeds=speeds, modes=modes, xy=xy,
                             faces=faces, grid=grid, outline=outline, title=title)
    iso = {}
    if args.isolines:
        from matplotlib.tri import Triangulation
        for key in CASES:
            data = prepared[key]
            if key == 'azdes':
                xy = data['xy']
                samples = np.linspace(xy[:, 1].min()+1e-9, xy[:, 1].max()-1e-9, 241)
                low = np.array([chord_limits(data['outline'], span)[0] for span in samples])
                high = np.array([chord_limits(data['outline'], span)[1] for span in samples])
                chord = (xy[:, 0]-np.interp(xy[:, 1], samples, low)) \
                        /(np.interp(xy[:, 1], samples, high)-np.interp(xy[:, 1], samples, low))
                faces = data['faces']
                if faces.shape[1] == 4:
                    triangles = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]], axis=0)
                else:
                    triangles = faces
                iso[key] = (Triangulation(xy[:, 0], xy[:, 1], triangles), xy[:, 1]/halfspan(), chord)
            else:
                grid = data['grid']
                gx, gy = grid[..., 0]/1000, -grid[..., 1]/1000
                iso[key] = (gx, gy, gy/halfspan(),
                            (grid[..., 0]-grid[:, :1, 0])/(grid[:, -1:, 0]-grid[:, :1, 0]))
    for paper in ([False] if args.animate else (False, True)):
        lower = reference_span.min() if paper else reference_span.min() + .4*np.ptp(reference_span)
        x_left = .94 if not paper else min(data['xy'][:,0].min() for data in prepared.values())-.015
        targets_as_rows = (len(targets) >= len(CASES)) != args.inverse
        if targets_as_rows:
            n_rows, n_cols = len(targets), len(CASES)
        else:
            n_rows, n_cols = len(CASES), len(targets)
        records = {}
        aligned_cases = {}
        for key in CASES:
            data = prepared[key]
            case, modes = data['case'], data['modes']
            keep = (data['xy'][:, 1] >= lower) & (data['xy'][:, 1] <= upper)
            real, phase, limit = aligned_real(modes[keep], case['weight'].numpy()[keep])
            # Apply the visible-region alignment to all nodes before clipping the view.
            aligned = modes*np.exp(-1j*phase)/limit
            field = aligned.real
            np.testing.assert_allclose(field[keep], real, atol=1e-13)
            inpainted = args.inpaint_masked and key != 'azdes'
            if inpainted:
                grid = data['grid']
                full = np.full((*grid.shape[:2], aligned.shape[1]), np.nan, dtype=np.complex128)
                full.reshape(-1, aligned.shape[1])[case['indices']] = aligned
                retained = torch.zeros(grid.shape[:2], dtype=torch.bool)
                retained.view(-1)[torch.from_numpy(case['indices'])] = True
                xg = torch.from_numpy(grid[..., 0]/1000)
                yg = torch.from_numpy(-grid[..., 1]/1000)
                for channel in range(aligned.shape[1]):
                    re = replace_masked_values(torch.from_numpy(np.nan_to_num(full[:,:,channel].real,nan=0.)), retained, xg, yg).numpy()
                    im = replace_masked_values(torch.from_numpy(np.nan_to_num(full[:,:,channel].imag,nan=0.)), retained, xg, yg).numpy()
                    full[:,:,channel] = re + 1j*im
                aligned = full.reshape(-1, aligned.shape[1])
            aligned_cases[key] = (aligned, field, inpainted)
            records[key] = dict(actual_St=data['case']['St'][data['bins']].tolist(), phase_rad=phase.tolist(),
                                propagation=data['speeds'], display_limits=limit.tolist(), source=case['source'])
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(210/25.4, 297/25.4))
            fig.subplots_adjust(left=.085, right=.97, top=.93, bottom=.12, wspace=-.03, hspace=.10)
            direction_artists = []; animated_panels = []
            for i in range(n_rows):
                for j in range(n_cols):
                    if targets_as_rows:
                        key, ti = CASES[j], i
                    else:
                        key, ti = CASES[i], j
                    data = prepared[key]
                    aligned, field, inpainted = aligned_cases[key]
                    case = data['case']; grid = data['grid']; xy = data['xy']; outline = data['outline']
                    bins = data['bins']
                    if key == 'azdes':
                        faces = data['faces'][np.any(xy[data['faces'], 1] >= lower, axis=1)]
                    direction = data['speeds'][ti]['direction']
                    sep_pos = (markers[key][0], -markers[key][1])
                    arrow_span = lower + np.array([.43, .65])*(upper-lower)
                    arrow_points = [(chord_limits(outline, span)[0]-.06, span) for span in arrow_span]
                    caps = [[(x, span) for x in chord_limits(outline, span)]
                            for span in (lower+1e-9, upper-1e-9)]
                    ax = axes[i, j]
                    if key == 'azdes':
                        mesh = PolyCollection(xy[faces], array=field[faces, ti].mean(axis=1),
                                              edgecolors='none', antialiased=False, snap=False,
                                              cmap='RdBu_r', norm=norm, rasterized=True)
                        ax.add_collection(mesh)
                    else:
                        if inpainted:
                            raster = aligned[:, ti].real.reshape(grid.shape[:2])
                        else:
                            raster = np.full(grid.shape[:2], np.nan)
                            raster.flat[case['indices']] = field[:, ti]
                        mesh = ax.pcolormesh(grid[..., 0]/1000, -grid[..., 1]/1000, raster,
                                             shading='nearest', cmap='RdBu_r', norm=norm, rasterized=True)
                    ax.set(xlim=(x_left, 1.31), ylim=(lower, upper), aspect='equal')
                    ax.set_axis_off()
                    if args.isolines:
                        style = dict(colors='0.2', linestyles='--', linewidths=.6, alpha=.8, zorder=3)
                        if key == 'azdes':
                            for values in iso[key][1:]:
                                ax.tricontour(iso[key][0], values, levels=[.25, .5, .75], **style)
                        else:
                            for values in iso[key][2:]:
                                ax.contour(iso[key][0], iso[key][1], values, levels=[.25, .5, .75], **style)
                    if args.animate:
                        # Unit frequency represents cycle phase, independently of physical period.
                        sequence = reconstruct(torch.from_numpy(aligned[:, ti]), 1., frames).numpy()
                        if key == 'azdes':
                            sequence = sequence[faces].mean(axis=1)
                        elif inpainted:
                            sequence = sequence.reshape(*grid.shape[:2], frames)
                        else:
                            full = np.full((grid.shape[0]*grid.shape[1], frames), np.nan)
                            full[case['indices']] = sequence
                            sequence = full.reshape(*grid.shape[:2], frames)
                        animated_panels.append((mesh, sequence))
                    ax.add_collection(LineCollection(np.concatenate((outline, caps)),
                                                     colors='black', linewidths=.45, zorder=3))
                    start, end = arrow_points if direction != 'inboard' else arrow_points[::-1]
                    artist = ax.annotate('', xy=end, xytext=start,
                                         arrowprops=dict(arrowstyle='<|-|>' if direction == 'mixed' else '-|>',
                                                         color='.2', lw=1))
                    direction_artists.append(artist)
                    ax.plot(*sep_pos, marker='x', color='black', ms=4.5, mew=1.2, zorder=6)
                    if i == 0:
                        ax.set_title(data['title'] if targets_as_rows else rf'${targets[j]:.2f}$', pad=5)
                    if j == 0:
                        ax.text(-.08, .5, (rf'${targets[i]:.2f}$' if targets_as_rows else data['title']),
                                transform=ax.transAxes, ha='right', va='center')
            if targets_as_rows:
                fig.text(.042, .943, r'$St$', ha='center')
            else:
                fig.text(.5, .975, r'$St$', ha='center')
            color_axis = fig.add_axes((.30, .079, .40, .012))
            fig.colorbar(mesh, cax=color_axis, orientation='horizontal', extend='both',
                         label=r'$\mathrm{Re}(\phi_1 e^{-i\theta})/Q_{95}(|\phi_1|)$')
            folder = paper_destination if paper else destination
            stem = folder/'psp_azdes_leading_real_modes_a4_direction'
            if args.animate:
                writer = FFMpegWriter(fps=16, codec='h264',
                                      extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
                with writer.saving(fig, str(stem.with_suffix('.mp4')), dpi=165):
                    for frame in range(frames):
                        for panel, sequence in animated_panels:
                            panel.set_array(sequence[..., frame])
                        writer.grab_frame()
                plt.close(fig)
                return
            export(fig, stem)
            for artist in direction_artists:
                artist.set_visible(False)
            export(fig, folder/'psp_azdes_leading_real_modes_a4')
            plt.close(fig)
        stem.with_suffix('.json').write_text(json.dumps({
            'target_St': targets.tolist(), 'mode': 1, 'reference_span_limits_m': [lower, upper],
            'layout': 'targets as rows' if targets_as_rows else 'targets as columns',
            'alignment': 'Maximize area-weighted squared real part over displayed span. '
                         'Choose the sign so the strongest absolute real value is positive.',
            'display': 'Each mode divided by its displayed-span 95th percentile magnitude.',
            'inpaint_masked': bool(args.inpaint_masked),
            'isolines': bool(args.isolines),
            'cases': records,
        }, indent=2)+'\n')


if __name__ == '__main__':
    main()
