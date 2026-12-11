"""Walk through the along-shock speed pipeline for one polar and Strouhal number.

Step 1: reconstructed mode phase on the surface.
Step 2: phase gradient sampled across the mean-shock band (the local slopes
        that later become segment-averaged speeds).
"""
import argparse
import json
import numpy as np
import torch
from dotenv import load_dotenv
from convert_surface import ROOT, configured_path
from dense_displacement_directional import shock_band
from mode_similarity_study import prefix_basis, read_case
from plot_band_speed_maps import segment_speed
from plot_style import STYLE
from reference_scales import halfspan,reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--polar',default='0258')
    parser.add_argument('--st',type=float,default=.3,help='St of the requested bin (nearest used)')
    parser.add_argument('--segments',type=int,default=48)
    parser.add_argument('--minimum-slope',type=float,default=4.)
    args = parser.parse_args()
    load_dotenv(ROOT/'.env')
    output = configured_path('OUTPUT_DIR')
    working = output/'psp/working/displacement_directional'
    settings = json.loads((ROOT/'config/psp_shock_displacement.json').read_text())
    with np.load(output/'psp/paper/mean_shocks'/f'polar_{args.polar}.npz') as data:
        xyz = data['coordinates_m']
        span, band, triangulation = shock_band(xyz, data['front_xyz_m'], data['found'], settings)
    case = read_case(output, args.polar)
    prefix_basis(case, working)
    st_all = case['St']
    keep = (st_all>=.1)&(st_all<=.7)
    st, coeff = st_all[keep], case['coeff'][:,keep]
    j = int(np.argmin(abs(st-args.st)))
    chord, inflow = reference('psp',args.polar)
    omega = float(2*np.pi*st[j]*inflow/chord)

    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import LinearNDInterpolator
    from flowtorch.data import curvilinear_gradient, replace_masked_values
    mask = np.zeros(xyz.shape[:2],dtype=bool)
    mask.flat[case['indices']] = True
    coords = tuple(torch.from_numpy(xyz[...,i].copy()) for i in range(3))
    full = np.zeros((*mask.shape,case['rank']))
    full.reshape(-1,case['rank'])[case['indices']] = case['basis'].numpy()
    repaired = torch.from_numpy(full)
    if not mask.all():
        repaired = replace_masked_values(*coords[:2],repaired,torch.from_numpy(mask))
    sigma = settings['mean_and_mode_smoothing_sigma_pixels']
    basis = torch.from_numpy(gaussian_filter(repaired.numpy(),(sigma,sigma,0),
                                             mode='reflect',truncate=settings['smoothing_truncate'])).to(torch.complex128)
    field = (basis @ coeff[:,j:j+1]).squeeze(-1)
    real = curvilinear_gradient(field.real,*coords,edge_order=2)
    imag = curvilinear_gradient(field.imag,*coords,edge_order=2)
    power = field.abs().square()
    gradient = (field.real[...,None]*imag-field.imag[...,None]*real)/power.clamp_min(1e-300)[...,None]
    channels = torch.cat([field.real[...,None],field.imag[...,None],gradient],dim=-1)
    sampled = LinearNDInterpolator(triangulation,
                                   channels.numpy().reshape(len(triangulation.points),-1))(band['target'])
    sampled = sampled.reshape(band['target'].shape[0],band['target'].shape[1],channels.shape[-1])
    tangent = np.gradient(band['coordinates'],axis=0,edge_order=2)
    tangent /= np.linalg.norm(tangent,axis=-1,keepdims=True)
    modes = sampled[...,0]+1j*sampled[...,1]
    local = np.einsum('snc,snc->sn',sampled[...,2:5],tangent)
    weight, band_power = band['weights'], abs(modes)**2
    total = (weight*band_power).sum(1)
    slope = (weight*band_power*local).sum(1)/total
    coherence = abs((weight*abs(modes)*modes).sum(1))/total
    amplitude = np.sqrt(total/weight.sum(1))
    valid = abs(slope)>args.minimum_slope
    edges = np.linspace(.4,1,args.segments+1)
    speed,coverage,agreement,mean_slope = segment_speed(span,slope[:,None],valid[:,None],np.array([omega]),edges,
                                                        minimum_agreement=0,minimum_coverage=0,
                                                        minimum_slope=args.minimum_slope)
    # Same dispersion relation segment_speed applies: speed = -omega / mean slope.
    resolved = np.isfinite(speed)
    np.testing.assert_allclose(speed[resolved],(-omega/mean_slope[:,None]).ravel()[resolved.ravel()],rtol=1e-12)
    offset_mm = np.linspace(-settings['selected_half_width_m'],settings['selected_half_width_m'],
                            settings['normal_samples'])*1000
    np.savez_compressed(working/f'polar_{args.polar}_segments_example_st{st[j]:.3f}.npz',
                        St=st[j],omega_rad_per_s=omega,span=span,span_edges=edges,offset_mm=offset_mm,
                        band_phase_gradient_rad_per_m=local,slope_rad_per_m=slope,phase_coherence=coherence,
                        amplitude=amplitude,valid=valid,segment_speed_m_per_s=speed,
                        segment_valid_span_fraction=coverage,segment_mean_slope_rad_per_m=mean_slope)
    print(f'polar {args.polar} St={st[j]:.3f} omega={omega:.1f} rad/s '
          f'resolved segments {np.isfinite(speed).mean():.0%} '
          f'median speed {np.nanmedian(speed):.0f} m/s')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    with plt.rc_context(STYLE):
        fig,phase_ax = plt.subplots(figsize=(180/25.4,130/25.4))
        fig.subplots_adjust(left=.01,bottom=.02,right=.95,top=.98)
        # The basis was repaired before smoothing, so Phi is defined at every pixel.
        eta_edge = .4*halfspan()
        phase = np.where(abs(xyz[...,1])<eta_edge,np.nan,np.angle(field.numpy()))
        center,lower,upper = (band['coordinates'][:,column,:2]
                              for column in (offset_mm.size//2,0,offset_mm.size-1))
        from matplotlib.transforms import Affine2D
        def draw(ax,values,cmap,line,rot=None):
            # rasterized: avoids vector hairline seams between adjacent quads in the PDF
            tf = ax.transData if rot is None else rot+ax.transData
            mesh = ax.pcolormesh(xyz[...,0],xyz[...,1],values,cmap=cmap,vmin=-np.pi,vmax=np.pi,rasterized=True,transform=tf)
            ax.plot(center[:,0],center[:,1],color=line,lw=1,transform=tf)
            for edge in (lower,upper):
                ax.plot(edge[:,0],edge[:,1],color=line,ls=':',lw=.7,transform=tf)
            ax.set(aspect='equal')
            ax.tick_params(bottom=False,left=False,labelbottom=False,labelleft=False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            return mesh
        mesh = draw(phase_ax,phase,'RdBu_r','w')
        from scipy.ndimage import binary_erosion
        edge = np.isfinite(phase)&~binary_erosion(np.isfinite(phase))
        phase_ax.plot(xyz[...,0][edge],xyz[...,1][edge],',',color='k',lw=.5)
        lo,hi = phase_ax.get_ylim()
        phase_ax.set_ylim(lo,min(hi,-eta_edge if hi<0 else eta_edge))
        colorbar = fig.colorbar(mesh,ax=phase_ax,shrink=.4,pad=-.05)
        colorbar.set_ticks([-np.pi,0,np.pi],labels=[r'$-\pi$',r'$0$',r'$\pi$'])
        colorbar.set_label(r'$\arg(\phi)$',labelpad=2)
        # Zoom eta 0.735-0.785: band outline, segment boundaries, station bands.
        rows = (span>=.735)&(span<=.785)
        points = np.vstack([lower[rows],upper[rows]])
        extent = [points[:,0].min()-.003,points[:,0].max()+.003,
                  points[:,1].min()-.003,points[:,1].max()+.003]
        ticks = edges[(edges>.735)&(edges<.785)]
        cx,cy,th = (extent[0]+extent[1])/2,(extent[2]+extent[3])/2,np.deg2rad(28)
        corners = [(extent[a],extent[b]) for a,b in ((0,2),(1,2),(1,3),(0,3))]
        window_box = [((x-cx)*np.cos(th)-(y-cy)*np.sin(th)+cx,(x-cx)*np.sin(th)+(y-cy)*np.cos(th)+cy)
                      for x,y in corners]
        window_patch = Polygon(window_box,fill=False,edgecolor='r',lw=1.2,zorder=4)
        phase_ax.add_patch(window_patch)
        # Fraction of the y axis where the small box center sits; both zoom boxes share that height.
        y_low,y_high = phase_ax.get_ylim()
        uv1 = ((extent[2]+extent[3])/2-y_low)/(y_high-y_low)
        # Left box: signed along-shock gradient over the whole window, scaled to the window's value spread.
        from scipy.spatial import cKDTree
        tangent=np.gradient(center,axis=0); tangent/=np.linalg.norm(tangent,axis=1)[:,None]
        _,index=cKDTree(center).query(xyz[...,:2].reshape(-1,2))
        along=(gradient.numpy().reshape(-1,3)*np.c_[tangent,np.zeros(len(tangent))][index]).sum(1).reshape(xyz.shape[:2])
        grad_box = phase_ax.inset_axes([0,uv1-.18,.24,.36])
        window=(xyz[...,0]>=extent[0])&(xyz[...,0]<=extent[1])&(xyz[...,1]>=extent[2])&(xyz[...,1]<=extent[3])
        normalized = along*chord
        grad_span=float(np.percentile(abs(normalized[window]),90))
        content_rot = Affine2D().rotate_around(cx,cy,-th)
        m_grad = grad_box.pcolormesh(xyz[...,0],xyz[...,1],normalized,
                                     cmap='PuOr_r',vmin=-grad_span,vmax=grad_span,rasterized=True,
                                     transform=content_rot+grad_box.transData)
        front_window=center[(span>=.71)&(span<=.81)]
        for pts,ls in ((front_window,'-'),(lower,':'),(upper,':')):
            grad_box.plot(pts[:,0],pts[:,1],'w',lw=1 if ls=='-' else .7,ls=ls,transform=content_rot+grad_box.transData)
        wide0 = (span>=.71)&(span<=.81)
        for o in (8,20,40,52):
            line = band['coordinates'][wide0,o,:2]
            grad_box.plot(line[:,0],line[:,1],color='orange',lw=1,zorder=5,transform=content_rot+grad_box.transData)
        for eta in ticks:
            grad_box.plot([np.interp(eta,span,lower[:,0]),np.interp(eta,span,upper[:,0])],
                          [np.interp(eta,span,lower[:,1]),np.interp(eta,span,upper[:,1])],
                          color='C3',lw=.8,zorder=5,transform=content_rot+grad_box.transData)
        grad_box.set(xlim=extent[:2],ylim=extent[2:],aspect='equal',xticks=[],yticks=[],
                     title=r'$\nabla\phi_t\cdot c_\mathrm{ref}\;[-]$')
        for spine in grad_box.spines.values():
            spine.set_visible(True); spine.set_edgecolor('r'); spine.set_linewidth(1)
        cbar2 = fig.colorbar(m_grad,cax=phase_ax.inset_axes([.245,uv1-.15,.01,.3]))
        inset = phase_ax.inset_axes([.36,uv1-.18,.24,.36])
        draw(inset,phase,'RdBu_r','w',content_rot)
        inset.set(xlim=extent[:2],ylim=extent[2:])
        for spine in inset.spines.values():
            spine.set_visible(True); spine.set_edgecolor('r'); spine.set_linewidth(1)
        # Sample lines parallel to the front, extended past the zoom window so they reach its edges.
        wide = (span>=.71)&(span<=.81)
        for o in (8,20,40,52):  # no line at the front (o=30)
            sample_line = band['coordinates'][wide,o,:2]
            inset.plot(sample_line[:,0],sample_line[:,1],color='orange',lw=1,zorder=5,transform=content_rot+inset.transData)
        for eta in ticks:
            inset.plot([np.interp(eta,span,lower[:,0]),np.interp(eta,span,upper[:,0])],
                       [np.interp(eta,span,lower[:,1]),np.interp(eta,span,upper[:,1])],
                       color='C3',lw=.8,zorder=5,transform=content_rot+inset.transData)
        # Re-place boxes with rects matching the window aspect (no aspect-shrink offset) and
        # centers on the small box center in axes fractions.
        from matplotlib.axes._base import _TransformedBoundsLocator
        fig.canvas.draw()
        W,H = phase_ax.get_window_extent().size
        hb = .29; wb = hb*(extent[1]-extent[0])/((extent[3]-extent[2])*W/H)
        xin = .06+2.4*wb
        gy = uv1-0.7*hb-hb/2-.09
        grad_box.set_axes_locator(_TransformedBoundsLocator([xin,gy,1.1*wb,1.1*hb],phase_ax.transAxes))
        print(f'gradient box [axes fractions]: x 0..{wb:.3f}, y {uv1-hb/2:.3f}..{uv1+hb/2:.3f}')
        cbar2.ax.set_axes_locator(_TransformedBoundsLocator([xin+1.1*wb+.01,gy+1.1*hb*(1-.85)/2,.012,1.1*hb*.85],phase_ax.transAxes))
        inset.set_axes_locator(_TransformedBoundsLocator([xin,uv1-hb/2+.5*hb-.1*hb,1.1*wb,1.1*hb],phase_ax.transAxes))
        from matplotlib.lines import Line2D
        rect = inset.get_axes_locator()(inset,None)
        for (ux,uy),rx,ry in [(window_box[2],rect.x1,rect.y1),(window_box[0],rect.x0,rect.y0)]:
            corner = phase_ax.transData.transform((ux,uy))/(fig.dpi*fig.get_size_inches())
            fig.add_artist(Line2D([corner[0],rx],[corner[1],ry],transform=fig.transFigure,
                                  color='r',lw=.8,zorder=6))

        stem = output/'psp/exploratory/figures/displacement_directional'/f'psp_{args.polar}_segments_example_st{st[j]:.3f}'
        for suffix in ('.pdf','.png'):
            fig.savefig(f'{stem}{suffix}',dpi=600,bbox_inches='tight',pad_inches=.02)
        plt.close(fig)


if __name__=='__main__':
    main()
