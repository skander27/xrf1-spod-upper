"""Plot mean signed along-shock speed over a configurable span window."""
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from dotenv import load_dotenv
from convert_surface import ROOT, configured_path
from mode_similarity_study import POLARS
from plot_style import STYLE, export
from reference_scales import halfspan, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normalize',action='store_true')
    parser.add_argument('--smooth-trends',action='store_true')
    parser.add_argument('--linear-fits',action='store_true')
    parser.add_argument('--window-means',nargs='?',const=.05,type=float,default=None,
                        metavar='WIDTH',help='Average in St windows of the given width')
    parser.add_argument('--wavelength',action='store_true',
                        help='Plot the phase wavelength from the window means (a second panel with --normalize)')
    parser.add_argument('--fits-only',action='store_true')
    parser.add_argument('--wavelength-comparison',action='store_true',
                        help='CSV of St, u_c and wavelength for uPSP alpha=4 vs AZDES, with the AZDES-uPSP wavelength difference')
    parser.add_argument('--angle-summary',action='store_true')
    parser.add_argument('--segments',type=int,default=48,
                        help='Number of spanwise segments in the saved band speeds')
    parser.add_argument('--minimum-slope',type=float,default=4.,
                        help='Minimum shock-normal phase slope in rad/m')
    parser.add_argument('--span-range',type=float,nargs=2,default=[.5,1.],
                        metavar=('LOW','HIGH'),help='Span window for the average')
    parser.add_argument('--st-range',type=float,nargs=2,default=[.25,.7],
                        metavar=('LOW','HIGH'),help='Strouhal range considered')
    args = parser.parse_args()
    if args.segments < 1:
        parser.error('--segments must be at least 1')
    if args.minimum_slope <= 0:
        parser.error('--minimum-slope must be positive')
    if not args.span_range[0] < args.span_range[1]:
        parser.error('--span-range must satisfy LOW < HIGH')
    if args.wavelength_comparison and args.window_means is None:
        parser.error('--wavelength-comparison requires --window-means')
    if args.window_means is not None and args.window_means <= 0:
        parser.error('--window-means width must be positive')
    if not args.st_range[0] < args.st_range[1]:
        parser.error('--st-range must satisfy LOW < HIGH')
    if args.wavelength and args.window_means is None:
        args.window_means = .05
    st_mid = sum(args.st_range)/2
    if args.angle_summary and not (args.normalize and args.linear_fits and not any((args.window_means,args.smooth_trends,args.fits_only))):
        parser.error('--angle-summary requires --normalize --linear-fits without other plot variants')
    tag = '_uinf' if args.normalize else ''
    if args.smooth_trends:
        tag += '_smoothed_trends'
    if args.fits_only:
        tag += '_fits_only'
    elif args.linear_fits:
        tag += '_linear_fits'
    if args.window_means:
        tag += '_windows005' if args.window_means == .05 else f'_windows{100*args.window_means:g}'
    if args.angle_summary:
        tag += '_angle_summary_bands'
    load_dotenv(ROOT/'.env')
    base = configured_path('OUTPUT_DIR')/'psp'
    working = base/'working/displacement_directional'
    segments_tag = '' if args.segments == 12 else f'_segments{args.segments}'
    threshold_tag = f'_minslope{args.minimum_slope:g}' if args.minimum_slope != 1 else ''
    suffix = f'_no_sign_filter_no_amplitude_filter_slope_only{segments_tag}_stmax0.7{threshold_tag}'
    span_tag = '_span50' if args.span_range == [.5,1.] else f'_span{100*args.span_range[0]:g}-{100*args.span_range[1]:g}'
    st_tag = '_st025_070' if args.st_range == [.25,.7] else f'_st{args.st_range[0]*100:g}_{args.st_range[1]*100:g}'
    segments_name_tag = '' if args.segments == 48 else f'_segments{args.segments}'
    name_tag = f'{span_tag}{st_tag}{segments_name_tag}_minslope{args.minimum_slope:g}'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with plt.rc_context(STYLE):
        summaries, comparison = [], {}
        both = args.wavelength and args.normalize
        if args.angle_summary:
            fig, (ax, summary) = plt.subplots(1,2,figsize=(240/25.4,105/25.4),
                                              width_ratios=[1.55,1],layout='constrained')
        elif both:
            fig, (ax, ax2) = plt.subplots(2,1,sharex=True,figsize=(180/25.4,180/25.4),layout='constrained')
            fig.get_layout_engine().set(h_pad=0,hspace=0)
        else:
            fig, ax = plt.subplots(figsize=(180/25.4,95/25.4),layout='constrained')
        for index, polar in enumerate(['0257','0258','0259','0260','0261','azdes']):
            with np.load(working/f'polar_{polar}_surface_band_speed{suffix}.npz') as data:
                edges = data['span_edges']
                freq = (data['St'] > args.st_range[0]) & (data['St'] <= args.st_range[1])
                lo = int(np.searchsorted(edges,args.span_range[0]-1e-12))
                hi = min(int(np.searchsorted(edges,args.span_range[1]-1e-12)),len(edges)-1)
                span = np.zeros(len(edges)-1,dtype=bool)
                span[lo:hi] = True
                st = data['St'][freq]
                speed = data['speed'][np.ix_(span,freq)]
            if span.sum() < 1:
                parser.error('--span-range selects no segments')
            span_length = edges[hi]-edges[lo]
            width = np.diff(edges)[span,None]
            valid = np.isfinite(speed)
            resolved_width = (width*valid).sum(axis=0)
            mean = np.divide((width*np.where(valid,speed,0)).sum(axis=0),resolved_width,
                             out=np.full(len(st),np.nan),where=resolved_width>0)
            label = r'AZDES $\alpha=4.0^\circ$' if polar=='azdes' else rf'uPSP $\alpha={POLARS[polar]:.1f}^\circ$'
            chord,inflow = reference("numerical") if polar=="azdes" else reference("psp",polar)
            plotted = mean/inflow if args.normalize else mean
            color = 'C1' if polar=='azdes' else f'C{index}'
            linestyle = '--' if polar=='azdes' else '-'
            diagnostics = {}
            if args.window_means:
                window_count = round((args.st_range[1]-args.st_range[0])/args.window_means)
                edges = np.linspace(args.st_range[0],args.st_range[1],window_count+1)
                means = np.full(len(edges)-1,np.nan)
                counts = np.zeros(len(means),dtype=int)
                for j,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
                    keep = (st>=left)&(st<=right if j==len(means)-1 else st<right)&np.isfinite(plotted)
                    counts[j] = keep.sum()
                    if counts[j]:
                        means[j] = plotted[keep].mean()
                assert counts.sum()==np.isfinite(plotted).sum()
                centers = (edges[:-1]+edges[1:])/2
                wavelength = means/centers if args.normalize else means/(centers*inflow/chord)
                if both:
                    ax.plot(st,plotted,color=color,ls=linestyle,lw=.65,alpha=.25)
                    ax.plot(centers,means,label=label,color=color,ls=linestyle,lw=1.5,marker='o',ms=2.5)
                    ax2.plot(centers,wavelength,color=color,ls=linestyle,lw=1.5,marker='o',ms=2.5)
                else:
                    ax.plot(centers,wavelength,label=label,color=color,ls=linestyle,lw=1.5,marker='o',ms=2.5)
                diagnostics = dict(window_edges_St=edges,window_centers_St=centers,
                                   window_means=means,window_counts=counts)
                if args.wavelength_comparison and polar in ('0258','azdes'):
                    lam_half = wavelength*(chord/halfspan()) if args.normalize else wavelength/halfspan()
                    comparison[polar]=(centers,means,wavelength,lam_half)
            elif args.smooth_trends:
                valid_mean = np.isfinite(plotted)
                sigma = .008 / np.median(np.diff(st))
                weights = gaussian_filter1d(valid_mean.astype(float),sigma,mode='nearest')
                filtered = gaussian_filter1d(np.where(valid_mean,plotted,0),sigma,mode='nearest')
                smoothed = np.divide(filtered,weights,out=np.full_like(filtered,np.nan),where=valid_mean)
                slope, intercept = np.polyfit(st[valid_mean],plotted[valid_mean],1)
                trend = slope*st+intercept
                ax.plot(st,plotted,color=color,ls=linestyle,lw=.65,alpha=.28)
                ax.plot(st,smoothed,label=label,color=color,ls=linestyle,lw=1.4)
                ax.plot(st,trend,color=color,ls=':',lw=1.15,alpha=.8)
                diagnostics = dict(smoothed=smoothed,linear_trend=trend,
                                   trend_slope_per_St=slope,smoothing_sigma_St=.008)
                print(polar,'trend slope',slope)
            elif args.linear_fits or args.fits_only:
                valid_mean = np.isfinite(plotted)
                slope, intercept = np.polyfit(st[valid_mean],plotted[valid_mean],1)
                trend = slope*st+intercept
                if not args.fits_only:
                    ax.plot(st,plotted,color=color,ls='-',lw=.75,alpha=.35)
                ax.plot(st,trend,label=label,color=color,ls='--' if args.linear_fits else linestyle,lw=1.6,
                        marker='s' if args.linear_fits and polar=='azdes' else None,markevery=8,ms=2.8)
                midpoint_speed = slope*st_mid+intercept
                diagnostics = dict(linear_trend=trend,trend_slope_per_St=slope,
                                   fitted_speed_at_St0475=midpoint_speed)
                if args.angle_summary:
                    angle = 4.0 if polar=='azdes' else POLARS[polar]
                    segment_fits = []
                    for segment in speed:
                        available = np.isfinite(segment)
                        if available.mean() >= .75:
                            gradient, offset = np.polyfit(st[available]-st_mid,segment[available]/inflow,1)
                            segment_fits.append((offset,gradient))
                    bounds = np.quantile(segment_fits,[.1,.9],axis=0)
                    summaries.append((angle,midpoint_speed,slope,*bounds.ravel()))
                    diagnostics.update(segment_fit_bounds_p10_p90=bounds,
                                       segment_fit_count=len(segment_fits),
                                       segment_fit_minimum_bin_fraction=.75)
                    print(polar,f'fit at St=0.475: {midpoint_speed:.3f}, slope: {slope:+.3f}')
            else:
                ax.plot(st,plotted,label=label,color=color,ls=linestyle,lw=1.4)
            np.savez_compressed(working/f'polar_{polar}_mean_band_speed{name_tag}{tag}.npz',
                                St=st,mean_signed_speed_m_per_s=mean,mean_speed_over_uinf=mean/inflow,resolved_span_fraction=resolved_width/span_length,**diagnostics)
            print(polar,len(st),np.nanmin(mean),np.nanmax(mean),np.min(resolved_width/span_length))
        ax.set(xlim=tuple(args.st_range))
        if args.wavelength and not args.normalize:
            ax.set_ylabel(r'$\lambda$ [m]')
        elif args.normalize:
            ax.set_ylabel(r'$\langle u_c\rangle/U_\infty$ [-]')
        else:
            ax.set_ylabel('Mean along-shock phase speed [m/s]')
        if not (args.wavelength and not args.normalize):
            ax.set_ylim(0,None)
            ax.axhline(0,color='.5',ls=':',lw=.7)
        ax.grid(ls=':',alpha=.4)
        ax.legend(ncol=2)
        if both:
            ax2.set_xlabel(r'$St$ [-]')
            ax2.set_ylabel(r'$\lambda/c_{ref}$ [-]')
            ax2.set_ylim(0,None)
            ax2.grid(ls=':',alpha=.4)
            ax2.axhline(0,color='.5',ls=':',lw=.7)
        if args.angle_summary:
            angle,speed,slope,speed_lo,slope_lo,speed_hi,slope_hi = np.array(summaries).T
            right = summary.twinx()
            speed_color, slope_color = 'C0','C3'
            for axis,lower,upper,color in [(summary,speed_lo,speed_hi,speed_color),
                                           (right,slope_lo,slope_hi,slope_color)]:
                axis.fill_between(angle[:-1],lower[:-1],upper[:-1],color=color,alpha=.15)
                axis.vlines(angle[-1],lower[-1],upper[-1],color=color,lw=1.2,alpha=.7)
            handles = [
                summary.plot(angle[:-1],speed[:-1],'o-',color=speed_color,label='PSP speed')[0],
                right.plot(angle[:-1],slope[:-1],'^-',color=slope_color,label='PSP slope')[0],
                summary.plot(angle[-1],speed[-1],'o',color=speed_color,mfc='white',mew=1.3,label='AZDES speed')[0],
                right.plot(angle[-1],slope[-1],'^',color=slope_color,mfc='white',mew=1.3,label='AZDES slope')[0],
            ]
            summary.set(xlabel=r'Angle of attack $\alpha$ [deg]',xticks=angle[:-1],
                        ylabel=rf'Fitted $\langle u_c\rangle/U_\infty$ at $St={st_mid:g}$',
                        title='Speed and slope with spanwise spread')
            right.set_ylabel(r'Fit slope $\mathrm{d}(\langle u_c\rangle/U_\infty)/\mathrm{d}St$',color=slope_color)
            right.tick_params(axis='y',labelcolor=slope_color)
            summary.yaxis.label.set_color(speed_color)
            summary.tick_params(axis='y',labelcolor=speed_color)
            summary.grid(ls=':',alpha=.4)
            summary.legend(handles=handles,ncol=2,loc='upper center')
            summary.margins(y=.28)
            right.margins(y=.28)
            ax.set_title('Native bins and linear fits')
        if args.smooth_trends:
            fig.supxlabel(r'Faint: native bins. Thick: Gaussian smoothing. Dotted: linear fit.')
        if args.linear_fits:
            caption = 'Faint lines show native bins. Dashed lines show linear fits.'
            if args.angle_summary:
                caption += ' Bands and vertical bars show segment percentiles (10th–90th).'
            fig.supxlabel(caption)
        if args.window_means:
            if both:
                fig.supxlabel(rf'Faint lines show native bins. Markers show means in $\Delta St={args.window_means:g}$ windows.')
        if args.fits_only:
            fig.suptitle(r'Linear fits of mean along-shock phase speed')
        else:
            fig.suptitle(rf'Along-shock phase speed averaged over ${args.span_range[0]:.2f}\leq\eta\leq{args.span_range[1]:.2f}$')
        exploratory = base/'exploratory/figures/displacement_directional'
        export(fig,exploratory/f'psp_azdes_mean_band_speed{name_tag}{tag}')
        if both:
            ax.set_ylim(.15,.8)
            ax2.set_ylim(.25,None)
            ax.tick_params(axis='x',which='both',bottom=False,labelbottom=False)
            for text in fig.texts:
                text.set_visible(False)
            paper = base/'paper/figures/displacement_directional'
            paper.mkdir(parents=True,exist_ok=True)
            export(fig,paper/f'psp_azdes_mean_band_speed{name_tag}{tag}')
        if args.wavelength_comparison:
            centers,uc_up,lam_up,lam_up_half = comparison['0258']
            centers_az,uc_az,lam_az,lam_az_half = comparison['azdes']
            np.testing.assert_array_equal(centers,centers_az)
            np.savetxt(exploratory/f'psp_azdes_mean_band_speed{name_tag}{tag}_wavelength_comparison.csv',
                       np.column_stack([centers,uc_up,lam_up,lam_up_half,uc_az,lam_az,lam_az_half,lam_az_half-lam_up_half]),
                       delimiter=',',comments='',fmt='%.6g',
                       header='St,u_c_over_Uinf_uPSP_a4,lambda_over_c_uPSP_a4,lambda_over_halfspan_uPSP_a4,u_c_over_Uinf_AZDES,lambda_over_c_AZDES,lambda_over_halfspan_AZDES,delta_lambda_over_halfspan_AZDES_minus_uPSP_a4')
        plt.close(fig)


if __name__=='__main__':
    main()
