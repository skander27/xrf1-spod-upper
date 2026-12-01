"""Shared exploratory/paper figure dimensions and typography."""
STYLE = {
    'font.family': 'serif', 'font.size': 12, 'axes.labelsize': 12,
    'legend.fontsize': 11, 'axes.titlesize': 12, 'axes.linewidth': 0.8,
    'lines.linewidth': 1.4, 'savefig.dpi': 600, 'text.usetex': True,
}
WIDTH_MM = {'single': 89, 'double': 180}


def export(fig, stem):
    for suffix in ('.pdf', '.png'):
        # Append instead of with_suffix: stems may contain dots (e.g. span 45.25).
        fig.savefig(f'{stem}{suffix}', dpi=600)
