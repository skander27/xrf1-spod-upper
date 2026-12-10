"""Interactively sample the leading-mode self-similarity matrix.

Move the pointer to probe rho(St1, St2) with a crosshair; click to print
and pin the sampled value. --save renders a static preview with a few
sampled points instead of opening the interactive window.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
from dotenv import load_dotenv

from convert_surface import ROOT, configured_path

CASES = ['0257', '0258', 'azdes', '0259', '0260', '0261']


def load(output, key):
    path = output/'analysis/working/mode_similarity'/f'self_{key}.npz'
    with np.load(path) as data:
        st = data['first_St'].copy()
        matrix = data['similarity'].copy()
    return st, matrix


def sample(st, matrix, s1, s2):
    i = int(np.argmin(np.abs(st - s2)))
    j = int(np.argmin(np.abs(st - s1)))
    return float(st[i]), float(st[j]), float(matrix[i, j])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--polar', default='0258', choices=CASES)
    parser.add_argument('--st-min', type=float, default=None,
                        help='Lower Strouhal limit of the displayed window')
    parser.add_argument('--st-max', type=float, default=None,
                        help='Upper Strouhal limit of the displayed window')
    parser.add_argument('--save', type=Path,
                        help='Render a static preview to this path instead of the interactive window')
    args = parser.parse_args()
    load_dotenv(ROOT/'.env')
    output = configured_path('OUTPUT_DIR')
    st, matrix = load(output, args.polar)
    keep = np.ones(len(st), dtype=bool)
    if args.st_min is not None:
        keep &= st >= args.st_min
    if args.st_max is not None:
        keep &= st <= args.st_max
    st, matrix = st[keep], matrix[np.ix_(keep, keep)]
    if args.save:
        matplotlib.use('Agg')
    elif matplotlib.get_backend().lower() == 'agg':
        # Headless host without a GUI toolkit: serve the figure over WebAgg.
        # The backend must be set before the figures are created.
        matplotlib.use('webagg')
        print('Headless host: serving the figure over WebAgg. Forward the port with '
              '"ssh -L 8988:localhost:8988 <user>@<host>" and open http://127.0.0.1:8988', flush=True)
    import matplotlib.pyplot as plt

    if args.save:
        fig, ax = plt.subplots(figsize=(7.5, 6))
        mesh = ax.pcolormesh(st, st, matrix, cmap='viridis', vmin=0, vmax=1, shading='nearest')
        fig.colorbar(mesh, ax=ax, label=r'$\rho$ [-]')
        for s1, s2 in [(st[0], st[-1]), (st[len(st)//4], st[-2]), (st[-3], st[len(st)//2])]:
            st1, st2, rho = sample(st, matrix, s1, s2)
            print(f'{args.polar}: St1={st1:.4f} St2={st2:.4f} rho={rho:.4f}', flush=True)
            ax.plot(st1, st2, marker='x', color='w', ms=6, mew=1.2)
            ax.text(st1, st2, f' {rho:.3f}', color='w', fontsize=8, va='center')
        ax.set_xlabel(r'$St_1$ [-]')
        ax.set_ylabel(r'$St_2$ [-]')
        ax.set_title(f'Self-similarity preview ({args.polar})')
        fig.savefig(args.save, dpi=200)
        plt.close(fig)
        return

    fig, ax = plt.subplots(figsize=(7.5, 6))
    mesh = ax.pcolormesh(st, st, np.ma.array(matrix, mask=np.tril(np.ones_like(matrix, dtype=bool), k=-1)),
                         cmap='viridis', vmin=0, vmax=1, shading='nearest')
    fig.colorbar(mesh, ax=ax, label=r'$\rho$ [-]')
    ax.grid(alpha=.4, linestyle=':', linewidth=.8)
    vline = ax.axvline(st[0], color='white', lw=.8)
    hline = ax.axhline(st[0], color='white', lw=.8)
    readout = ax.text(.02, .98, '', transform=ax.transAxes, va='top', ha='left',
                      color='white', fontsize=9, bbox=dict(facecolor='.1', alpha=.75, pad=3))
    ax.set_xlabel(r'$St_1$ [-]')
    ax.set_ylabel(r'$St_2$ [-]')
    ax.set_title(f'Self-similarity ({args.polar}): move to probe, click to sample and pin')

    def update(event):
        if event.inaxes is not ax:
            return
        s1, s2 = event.xdata, event.ydata
        vline.set_xdata([s1, s1])
        hline.set_ydata([s2, s2])
        st1, st2, rho = sample(st, matrix, s1, s2)
        readout.set_text(f'St1 = {st1:.4f}\nSt2 = {st2:.4f}\nrho = {rho:.4f}')
        fig.canvas.draw_idle()

    def click(event):
        if event.inaxes is not ax:
            return
        st1, st2, rho = sample(st, matrix, event.xdata, event.ydata)
        print(f'{args.polar}: St1={st1:.4f} St2={st2:.4f} rho={rho:.4f}', flush=True)
        ax.plot(st1, st2, marker='x', color='white', ms=6, mew=1.2)
        ax.text(st1, st2, f' {rho:.3f}', color='white', fontsize=8, va='center')
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('motion_notify_event', update)
    fig.canvas.mpl_connect('button_press_event', click)
    plt.show()


if __name__ == '__main__':
    main()
