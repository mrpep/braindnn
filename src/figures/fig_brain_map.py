"""Figure 4: CNeuroMod whole-brain test R^2 surface map, coverage contours, and regional panels."""
import json
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import nibabel as nib
from nilearn import datasets, plotting, surface
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import get_results_bundle_dir

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})


def schaefer_labels_on_fsaverage5():
    """(lh, rh) arrays: Schaefer-1000 parcel id (0 = unlabeled) per fsaverage5 vertex."""
    schaefer = datasets.fetch_atlas_schaefer_2018(n_rois=1000, yeo_networks=7, resolution_mm=2)
    fsaverage = datasets.fetch_surf_fsaverage('fsaverage5')
    img = nib.load(schaefer.maps)
    tex_lh = surface.vol_to_surf(img, fsaverage.pial_left, interpolation='nearest_most_frequent')
    tex_rh = surface.vol_to_surf(img, fsaverage.pial_right, interpolation='nearest_most_frequent')
    return np.rint(tex_lh).astype(int), np.rint(tex_rh).astype(int)


NH_COLOR = '#E69F00'          # amber-gold (NH2015)
B2_COLOR = '#0072B2'          # deep blue (B2021 shared)
B2_ONLY_COLOR = '#00B4D8'     # cyan (B2021-only, matches Panel A cyan outline)

COV_COLORS = {
    'shared': '#2B5B84',      # deep slate-blue (NH2015 ∩ B2021)
    'b2_only': '#00B4D8',     # cyan (B2021 only — matches Panel A)
    'outside': '#C85A53',     # muted coral (outside coverage)
}

SYS_COLOR = {
    'Visual': '#0072B2',
    'Motor': '#E69F00',
    'Prefrontal': '#009E73',
    "Wernicke's": '#CC79A7',
}

SHORT_CLASS = {
    'Auditory Parabelt': 'Auditory Parabelt',
    'Auditory Core (A1)': 'Auditory Core (A1)',
    'Auditory Belt': 'Auditory Belt',
    "Wernicke's / Semantic": "Wernicke's / Sem.",
    'Higher Visual': 'Higher Visual',
    'Early Visual (V1/V2)': 'Early Visual (V1/V2)',
    "Broca's Area": "Broca's Area",
    'Medial/Inferior Temporal': 'Med./Inf. Temporal',
    'Association Cortices': 'Association Cortices',
    'Posterior Parietal': 'Posterior Parietal',
    'Prefrontal Cortex': 'Prefrontal Cortex',
    'Motor Cortex (M1)': 'Motor Cortex (M1)',
    'Cingulate Cortex': 'Cingulate Cortex',
    'Ventromedial / Frontoparietal': 'Ventromedial / FP',
    'Insular Cortex': 'Insular Cortex',
    'Somatosensory Cortex (S1)': 'Somatosensory (S1)',
}


def draw_region_panels(axes, bdir, panel_letters=('B', 'C', 'D')):
    """Render the three quantitative panels into `axes` (triple of Axes)."""
    csv = bdir / 'region_pattern_values.csv'
    if not csv.exists():
        print('outputs/region_pattern_values.csv missing - run '
              'scripts/region_pattern_analysis.py first')
        return
    v = pd.read_csv(csv).set_index('parcel')
    mapping = json.load(open(bdir / 'schaefer1000_anatomy_functional.json'))
    cov = json.loads((bdir / 'nh2015_b2021_parcel_coverage.json').read_text())
    inter = sorted(set(cov['intersection']))
    inter_set = set(inter)
    b2_only = sorted(set(cov['B2021']) - inter_set)
    b2_only_set = set(b2_only)
    union = set(cov['union'])
    outside = sorted(set(range(1000)) - union)

    pB, pC, pD = panel_letters

    for ax_i in axes:
        ax_i.spines['top'].set_visible(False)
        ax_i.spines['right'].set_visible(False)
        ax_i.grid(True, alpha=0.22)

    # =========================================================================
    # Panel B: Best vs. worst predicted cortical regions in CNeuroMod
    # =========================================================================
    ax = axes[0]
    rng = np.random.default_rng(7)
    classes = sorted({mapping[str(p)]['functional_class'] for p in range(1000)})
    cls_parcels = {c: [p for p in range(1000) if mapping[str(p)]['functional_class'] == c]
                   for c in classes}
    # Sort ascending so highest mean sits at the top of the horizontal plot
    classes_sorted = sorted(classes, key=lambda c: float(v.loc[cls_parcels[c], 'cneuromod_r2'].mean()))

    y_pos = np.arange(len(classes_sorted))
    means = [float(v.loc[cls_parcels[c], 'cneuromod_r2'].mean()) for c in classes_sorted]

    # Soft background bars showing regional mean R^2
    ax.barh(y_pos, means, height=0.68, color='#e6ebf2', edgecolor='#b9c4d4',
            linewidth=0.7, zorder=1)

    # Individual parcels overlaid as compact jittered dots colored by coverage
    for yi, c in enumerate(classes_sorted):
        ps = cls_parcels[c]
        xs = v.loc[ps, 'cneuromod_r2'].to_numpy()
        jit = rng.uniform(-0.24, 0.24, size=len(ps))
        tags = np.array(['shared' if p in inter_set else ('b2_only' if p in b2_only_set else 'outside')
                         for p in ps])
        for tag, zord in [('outside', 2), ('b2_only', 3), ('shared', 4)]:
            m = tags == tag
            if m.any():
                ax.scatter(xs[m], yi + jit[m], s=9, color=COV_COLORS[tag],
                           alpha=0.55 if tag == 'outside' else 0.72,
                           edgecolors='none', zorder=zord, rasterized=True)
        # Crisp mean marker on top of dots
        ax.plot([means[yi], means[yi]], [yi - 0.34, yi + 0.34],
                color='#1f2937', lw=1.8, zorder=5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([SHORT_CLASS.get(c, c) for c in classes_sorted], fontsize=10.2)
    ax.tick_params(axis='x', labelsize=10.5)
    ax.set_ylim(-0.6, len(classes_sorted) - 0.35)
    ax.set_xlim(0, 0.35)
    ax.set_xlabel('CNeuroMod $R^2$', fontsize=12)
    ax.set_title(f'{pB}. CNeuroMod $R^2$ by cortical region', loc='left',
                 fontweight='bold', fontsize=13, pad=7)
    ax.grid(axis='y', visible=False)

    cov_handles = [
        Line2D([0], [0], marker='o', ls='', markersize=6, color=COV_COLORS['shared'],
               label='NH2015 ∩ B2021'),
        Line2D([0], [0], marker='o', ls='', markersize=6, color=COV_COLORS['b2_only'],
               label='B2021 only'),
        Line2D([0], [0], marker='o', ls='', markersize=6, color=COV_COLORS['outside'],
               label='Outside'),
        Line2D([0], [0], color='#1f2937', lw=2.0, label='Region mean'),
    ]
    ax.legend(handles=cov_handles, fontsize=9.2, loc='lower right',
              frameon=True, facecolor='white', framealpha=0.90, edgecolor='none',
              handletextpad=0.4, borderpad=0.35)

    # =========================================================================
    # Panel C: Spatial agreement with NH2015 & B2021 in studied cortex
    # =========================================================================
    ax = axes[1]
    # Shared parcels (n=127): NH2015 and B2021 (listed first in legend)
    for col, color, mk, lbl in [('nh_r2', NH_COLOR, 'D', 'NH2015 shared'),
                                ('b2_r2', B2_COLOR, 's', 'B2021 shared')]:
        xs = v.loc[inter, col].to_numpy()
        ys = v.loc[inter, 'cneuromod_r2'].to_numpy()
        m = np.isfinite(xs)
        rho, _ = spearmanr(xs[m], ys[m])
        ax.scatter(xs[m], ys[m], s=22, color=color, marker=mk, alpha=0.80,
                   edgecolors='white', linewidths=0.35, zorder=3,
                   label=f'{lbl} ($r_{{\\mathrm{{S}}}}={rho:.2f}$)')
        # Subtle OLS trend line per voxel dataset
        slope, intercept = np.polyfit(xs[m], ys[m], 1)
        x_line = np.linspace(0, xs[m].max(), 50)
        ax.plot(x_line, slope * x_line + intercept, color=color, lw=1.2,
                ls='--', alpha=0.75, zorder=2)

    # B2021-only parcels (open cyan circles near origin)
    xb2o = v.loc[b2_only, 'b2_r2'].to_numpy()
    yb2o = v.loc[b2_only, 'cneuromod_r2'].to_numpy()
    mb2o = np.isfinite(xb2o)
    ax.scatter(xb2o[mb2o], yb2o[mb2o], s=18, facecolors='none',
               edgecolors=B2_ONLY_COLOR, linewidths=0.9, alpha=0.85, zorder=2,
               label=f'B2021-only (n={mb2o.sum()})')

    max_x = float(v.loc[inter, ['nh_r2', 'b2_r2']].max().max()) * 1.06
    max_y = float(v.loc[inter, 'cneuromod_r2'].max()) * 1.15
    ax.set_xlim(-0.02, max_x)
    ax.set_ylim(-0.01, max_y)
    ax.tick_params(axis='both', labelsize=10.5)
    ax.set_xlabel('Parcel-averaged voxel $R^2$ (NH2015 / B2021)', fontsize=11.5)
    ax.set_ylabel('CNeuroMod $R^2$', fontsize=12)
    ax.set_title(f'{pC}. Agreement with NH2015 & B2021', loc='left',
                 fontweight='bold', fontsize=13, pad=7)
    ax.legend(fontsize=9.2, loc='upper left', frameon=True, facecolor='white',
              framealpha=0.90, edgecolor='none', handletextpad=0.35, borderpad=0.3)

    # =========================================================================
    # Panel D: Best-predicted parcels outside NH2015/B2021 coverage
    # =========================================================================
    ax = axes[2]
    abbrev = {
        'Motor Cortex': 'Motor',
        'Prefrontal Cortex': 'Prefrontal',
        "Wernicke's / Semantic": "Wernicke's",
        'Higher Visual': 'Higher Vis.',
        'Early Visual': 'Early Vis.',
        'Medial/Inferior Temporal': 'Med./Inf. Temp.',
    }
    top = sorted(outside, key=lambda p: -v.loc[p, 'cneuromod_r2'])[:12][::-1]
    labels, vals, cols = [], [], []
    for p in top:
        e = mapping[str(p)]
        hemi = 'LH' if p < 500 else 'RH'
        fc = e['functional_class']
        if 'Visual' in fc:
            sysname = 'Visual'
        elif fc.startswith('Motor'):
            sysname = 'Motor'
        elif fc.startswith('Prefrontal'):
            sysname = 'Prefrontal'
        else:
            sysname = "Wernicke's"
        cls = fc.split(' (')[0]
        labels.append(f"{hemi} {e['mmp_area']} ({abbrev.get(cls, cls)})")
        vals.append(float(v.loc[p, 'cneuromod_r2']))
        cols.append(SYS_COLOR[sysname])

    yp = np.arange(len(top))
    ax.barh(yp, vals, height=0.70, color=cols, edgecolor='white', linewidth=0.4, zorder=3)
    ax.set_yticks(yp)
    ax.set_yticklabels(labels, fontsize=10.0)
    ax.tick_params(axis='x', labelsize=10.5)
    ax.set_ylim(-0.6, len(top) - 0.3)

    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel('CNeuroMod $R^2$', fontsize=12)
    ax.set_title(f'{pD}. Top uncovered parcels (outside ROI)', loc='left',
                 fontweight='bold', fontsize=13, pad=7)
    ax.grid(axis='y', visible=False)

    handles = [Line2D([0], [0], marker='s', ls='', markersize=7, color=c, label=k)
               for k, c in SYS_COLOR.items()]
    ax.legend(handles=handles, fontsize=9.2, loc='lower right',
              frameon=True, facecolor='white', framealpha=0.92, edgecolor='none',
              handletextpad=0.35, borderpad=0.3)

    # Console summary numbers for verification against paper text
    out_mean = float(v.loc[outside, 'cneuromod_r2'].mean())
    cn_b2only_mean = float(v.loc[b2_only, 'cneuromod_r2'].mean())
    b2_b2only_mean = float(v.loc[b2_only, 'b2_r2'].mean())
    for col, mlabel in [('nh_r2', 'NH2015'), ('b2_r2', 'B2021'), ('cneuromod_r2', 'CNeuroMod')]:
        arr = v.loc[inter, col].to_numpy()
        print(f'shared {mlabel}: {np.nanmean(arr):.3f}')
    print('b2_only B2021:', round(b2_b2only_mean, 3),
          '| b2_only CNeuroMod:', round(cn_b2only_mean, 3))
    print('outside CNeuroMod:', round(out_mean, 3),
          '| inside union:', round(float(v.loc[sorted(union), 'cneuromod_r2'].mean()), 3))



CONTOUR_COLORS = {'inter': '#ffffff', 'b2_only': '#00e5ff', 'nh_only': '#ffd600',
                  'top50': '#2bff2b'}
MIN_COMPONENT = 3  # parcels; smaller isolated parcels are not contoured


def mesh_geometry(gii_path):
    g = nib.load(str(gii_path))
    coords = np.asarray(g.agg_data('pointset'), dtype=np.float64)
    faces = np.asarray(g.agg_data('triangle'))
    # nilearn's _plot_surf mean-centers the mesh before drawing; do the same
    # so overlaid line collections share the surface's coordinate frame
    coords = coords - coords.mean(axis=0)
    return coords, faces


def parcel_adjacency(labels_list, faces_list):
    adj = {}
    for labels, faces in zip(labels_list, faces_list):
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
        for a, b in e:
            pa, pb = int(labels[a]), int(labels[b])
            if pa > 0 and pb > 0 and pa != pb:
                adj.setdefault(pa, set()).add(pb)
                adj.setdefault(pb, set()).add(pa)
    return adj


def keep_components(parcel_set, adj, min_size=MIN_COMPONENT):
    """Parcel subset: connected components (within parcel_set) of >= min_size parcels."""
    keep = set()
    unseen = set(parcel_set)
    while unseen:
        seed = unseen.pop()
        comp = [seed]
        stack = [seed]
        while stack:
            x = stack.pop()
            for y in adj.get(x, ()):
                if y in unseen:
                    unseen.discard(y)
                    comp.append(y)
                    stack.append(y)
        if len(comp) >= min_size:
            keep.update(comp)
    return keep


def vertex_neighbors(faces, n_vertices):
    adj = [set() for _ in range(n_vertices)]
    for a, b, c in faces:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    return adj


def mesh_closing(mask, adj, rounds=3):
    """Binary morphological closing on the vertex mesh: fills interior holes and
    smooths jagged region boundaries before contour extraction."""
    m = mask.copy()
    for _ in range(rounds):
        # dilate
        add = set()
        for v in np.where(m)[0]:
            for u in adj[v]:
                if not m[u]:
                    add.add(u)
        m[list(add)] = True if add else m[0]
        # erode (dilate of the complement)
        notm = ~m
        add2 = set()
        for v in np.where(notm)[0]:
            for u in adj[v]:
                if not notm[u]:
                    add2.add(u)
        if add2:
            m[list(add2)] = True
        m = m & ~np.isin(np.arange(len(m)), list(add2)) if False else m
        # erosion: keep only vertices whose whole neighbourhood is inside
        keep = np.ones(len(m), dtype=bool)
        for v in np.where(m)[0]:
            if any(not m[u] for u in adj[v]):
                keep[v] = False
        m = m & keep
    return m


# 'region': closed outline of the masked region itself (dashboard-style, hugs
# the blob); 'convex': convex hull of the region's visible points (simpler
# shape but covers cortex outside concavities of the region)
OUTLINE_MODE = 'region'


def _smooth_closed(poly, window=11, iters=2):
    """Circular moving-average smoothing of a closed polygon (removes the
    pixel-scale stair-steps of the rasterized contour without changing shape)."""
    n = len(poly)
    half = window // 2
    out = np.asarray(poly, dtype=np.float64)
    for _ in range(iters):
        ext = np.vstack([out[-half:], out, out[:half]])
        k = np.ones(window) / window
        out = np.stack([np.convolve(ext[:, 0], k, 'valid'),
                        np.convolve(ext[:, 1], k, 'valid')], axis=1)
    return out[:n] if len(out) != n else out


class SurfaceView:
    """View frame + front-surface rasterizer for one rendered view.

    matplotlib 3D does not depth-sort line collections against the surface, so
    overlay geometry must be culled to the front surface.  The nilearn views
    are axis-aligned; this rasterizes the surface along the view axis and
    exposes `visible(points)` (front-surface visibility test), `project(points)`
    (2D view-plane coordinates) and `outline(mask)` (closed outline loops of a
    masked region as seen from this view).
    """

    def __init__(self, coords, faces, viewer_dir, res=1024):
        self.faces = faces
        self.res = res
        v = np.asarray(viewer_dir, dtype=np.float64)
        self.v = v / np.linalg.norm(v)
        self.u = np.cross(np.array([0.0, 0.0, 1.0]), self.v)
        self.u = self.u / np.linalg.norm(self.u)
        self.w = np.cross(self.v, self.u)
        self.U, self.W, self.D = coords @ self.u, coords @ self.w, coords @ self.v
        self.umin, self.wmin = self.U.min(), self.W.min()
        self.du = (self.U.max() - self.umin) / res
        self.dw = (self.W.max() - self.wmin) / res
        self.buf = np.full((res, res), -np.inf)  # frontmost surface depth / pixel
        for _, (i0, i1, j0, j1), m, depth in self._face_pixels():
            sub = self.buf[i0:i1 + 1, j0:j1 + 1]
            np.maximum(sub, np.where(m, depth, -np.inf), out=sub)
        # nearest valid depth lookup (contour points can land just outside the
        # rasterized silhouette after smoothing/closing)
        from scipy.ndimage import distance_transform_edt
        _, (ni, nj) = distance_transform_edt(~np.isfinite(self.buf), return_indices=True)
        self._nn_i, self._nn_j = ni, nj

    def _face_pixels(self):
        """Per-face rasterization data: (verts, slices, coverage, depth grid)."""
        U, W, D, res = self.U, self.W, self.D, self.res
        for a, b, c in self.faces:
            iu = (U[[a, b, c]] - self.umin) / self.du
            iw = (W[[a, b, c]] - self.wmin) / self.dw
            i0, i1 = max(int(np.floor(iu.min())), 0), min(int(np.ceil(iu.max())), res - 1)
            j0, j1 = max(int(np.floor(iw.min())), 0), min(int(np.ceil(iw.max())), res - 1)
            if i1 < i0 or j1 < j0:
                continue
            X, Y = np.meshgrid(np.arange(i0, i1 + 1) + 0.5,
                               np.arange(j0, j1 + 1) + 0.5, indexing='ij')
            det = (iw[1] - iw[2]) * (iu[0] - iu[2]) + (iu[2] - iu[1]) * (iw[0] - iw[2])
            if abs(det) < 1e-12:
                continue
            l0 = ((iw[1] - iw[2]) * (X - iu[2]) + (iu[2] - iu[1]) * (Y - iw[2])) / det
            l1 = ((iw[2] - iw[0]) * (X - iu[2]) + (iu[0] - iu[2]) * (Y - iw[2])) / det
            l2 = 1.0 - l0 - l1
            m = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            if not m.any():
                continue
            depth = l0 * D[a] + l1 * D[b] + l2 * D[c]
            yield (a, b, c), (i0, i1, j0, j1), m, depth

    def _mask_raster(self, mask):
        """Frontmost-surface raster of a per-vertex mask (the dashboard-style
        filled coverage plot seen from this view)."""
        out = np.zeros((self.res, self.res), dtype=bool)
        for (a, b, c), (i0, i1, j0, j1), m, depth in self._face_pixels():
            front = m & (depth >= self.buf[i0:i1 + 1, j0:j1 + 1] - 1e-9)
            if front.any():
                cell = out[i0:i1 + 1, j0:j1 + 1]
                cell[front] = (int(mask[a]) + int(mask[b]) + int(mask[c])) >= 2
        return out

    def visible(self, points, tol=6.0):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        ii = np.floor((points @ self.u - self.umin) / self.du).astype(int)
        jj = np.floor((points @ self.w - self.wmin) / self.dw).astype(int)
        ok = (ii >= 0) & (ii < self.res) & (jj >= 0) & (jj < self.res)
        out = np.zeros(len(points), dtype=bool)
        if ok.any():
            out[ok] = (points @ self.v)[ok] >= self.buf[ii[ok], jj[ok]] - tol
        return out

    def project(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return np.stack([points @ self.u, points @ self.w], axis=1)

    def to3d(self, uv):
        """2D view-plane points -> 3D points on the front surface."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        ii = np.clip(np.floor((uv[:, 0] - self.umin) / self.du).astype(int), 0, self.res - 1)
        jj = np.clip(np.floor((uv[:, 1] - self.wmin) / self.dw).astype(int), 0, self.res - 1)
        d = self.buf[self._nn_i[ii, jj], self._nn_j[ii, jj]]  # nearest valid depth
        return uv[:, :1] * self.u + uv[:, 1:2] * self.w + d[:, None] * self.v

    def outline(self, mask, min_area=100.0):
        """Closed outline loops of the masked region as seen from this view.

        The mask is rasterized on the front surface (the dashboard's
        filled-region plot), morphologically closed and hole-filled, and its
        0.5 contour is mapped back onto the surface: loops are CLOSED by
        construction and hug the region without leaving the silhouette.
        """
        from scipy.ndimage import binary_closing, binary_fill_holes
        img = binary_fill_holes(binary_closing(self._mask_raster(mask),
                                               structure=np.ones((3, 3)), iterations=3))
        if not img.any():
            return []
        fig, ax = plt.subplots()
        cs = ax.contour(img.astype(float), levels=[0.5])
        plt.close(fig)
        loops = []
        for path in cs.get_paths():
            for poly in path.to_polygons():
                if len(poly) < 4:
                    continue
                x, y = poly[:, 0], poly[:, 1]
                area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
                if area < min_area:
                    continue
                uv = np.stack([self.umin + (y + 0.5) * self.du,
                               self.wmin + (x + 0.5) * self.dw], axis=1)
                loops.append(self.to3d(_smooth_closed(uv)))
        return loops


def convex_hull_loops(mask, coords, vadj_h, visible, project, min_pts=25):
    """Closed outline per connected component of the visible mask.

    Raw boundary chains are open where the surface curves away from the viewer.
    Instead, each component is outlined by the convex hull of its visible
    vertices in the view plane (the masked-region outline of the dashboard's
    filled coverage plots), which always yields a CLOSED loop.
    """
    from scipy.spatial import ConvexHull
    loops = []
    seen = np.zeros(len(mask), dtype=bool)
    for seed in np.where(visible(coords) & mask)[0]:
        if seen[seed]:
            continue
        comp = [int(seed)]
        seen[seed] = True
        stack = [int(seed)]
        while stack:
            x = stack.pop()
            for y in vadj_h[x]:
                if mask[y] and not seen[y]:
                    seen[y] = True
                    comp.append(int(y))
                    stack.append(int(y))
        pts = coords[comp]
        pts = pts[visible(pts)]
        if len(pts) < min_pts:
            continue
        try:
            hull = ConvexHull(project(pts))
        except Exception:
            continue  # degenerate (collinear) component
        loops.append(pts[hull.vertices])
    return loops


# viewer direction (from brain toward the eye) for each rendered view
VIEWER = {
    ('lh', 'lateral'): np.array([-1.0, 0.0, 0.0]),
    ('lh', 'medial'): np.array([1.0, 0.0, 0.0]),
    ('rh', 'lateral'): np.array([1.0, 0.0, 0.0]),
    ('rh', 'medial'): np.array([-1.0, 0.0, 0.0]),
}


def fill_unlabeled(coords, values):
    """Fill NaN vertices (unlabeled atlas islands) with the nearest labelled value."""
    from scipy.spatial import cKDTree
    lab = np.where(np.isfinite(values))[0]
    out = values.copy()
    unlab = np.where(~np.isfinite(values))[0]
    if len(lab) and len(unlab):
        tree = cKDTree(coords[lab])
        _, j = tree.query(coords[unlab], k=1)
        out[unlab] = values[lab][j]
    return out



def plot_fig4_brain_coverage(results_dir=None, save_dir=None):
    labels_lh, labels_rh = schaefer_labels_on_fsaverage5()
    bdir = get_results_bundle_dir(results_dir)
    pred = np.asarray(json.loads((bdir / 'parcels_mean_r2.json').read_text()), dtype=float)
    cov = json.loads((bdir / 'nh2015_b2021_parcel_coverage.json').read_text())
    nh, b2, inter = set(cov['NH2015']), set(cov['B2021']), set(cov['intersection'])

    fs = datasets.fetch_surf_fsaverage('fsaverage5')
    views = [('lh', 'lateral'), ('lh', 'medial'), ('rh', 'lateral'), ('rh', 'medial')]
    titles = ['LH lateral', 'LH medial', 'RH lateral', 'RH medial']

    def _mesh(hemi):
        return fs[f'pial_{"left" if hemi == "lh" else "right"}']

    def _sulc(hemi):
        return fs[f'sulc_{"left" if hemi == "lh" else "right"}']

    geo = {h: mesh_geometry(_mesh(h)) for h in ('lh', 'rh')}
    adj = parcel_adjacency([labels_lh, labels_rh], [geo['lh'][1], geo['rh'][1]])

    # canonical top-50 (same selection as fig_cneuromod_results); every parcel
    # is meaningful, so no >=3-parcel component filter for this set
    top50_set = set(int(i) for i in np.load(bdir / 'cneuromod_parcel_r.npz', allow_pickle=True)['top50_indices'])

    # category parcel sets, noise-filtered
    sets = {
        'inter': keep_components(inter, adj),
        'nh_only': keep_components(nh - inter, adj),
        'b2_only': keep_components(b2 - inter, adj),
        'top50': keep_components(top50_set, adj, min_size=1),
    }
    for k, v in sets.items():
        print(f'contour {k}: {len(v)} parcels (of {len(set(cov[{"inter": "intersection", "nh_only": "NH2015", "b2_only": "B2021"}[k]])) if False else len(v)})')

    def vert_vals(labels, hemi):
        out = np.full(len(labels), np.nan)
        for v, p in enumerate(labels):
            if p > 0:
                out[v] = pred[p - 1]
        return fill_unlabeled(geo[hemi][0], out)

    vadj = {h: vertex_neighbors(geo[h][1], len(labels_lh if h == 'lh' else labels_rh))
            for h in ('lh', 'rh')}

    def vert_mask(labels, hemi, pset):
        m = np.zeros(len(labels), dtype=bool)
        for v, p in enumerate(labels):
            if p > 0 and (p - 1) in pset:
                m[v] = True
        return mesh_closing(m, vadj[hemi])

    fig = plt.figure(figsize=(15.5, 8.3))
    # Top row (Panel A): 4 tightly framed brain surface views + compact colorbar
    # Bottom row (Panels B, C, D): cortical region ranking, NH2015/B2021 agreement,
    # and top uncovered parcels.
    vmax = float(np.percentile(pred, 99))

    # Panel A header (title + inline contour legend on one crisp top line)
    fig.text(0.015, 0.972,
             'A. CNeuroMod whole-brain test $R^2$ averaged across models',
             fontsize=13.5, fontweight='bold', ha='left', va='center')

    legend_items = [('top50', 'Top-50 predictable'), ('inter', 'NH2015 ∩ B2021'),
                    ('b2_only', 'B2021 only'), ('nh_only', 'NH2015 only')]
    handles = [plt.Line2D([0], [0], color=CONTOUR_COLORS[k], lw=3.6, label=l,
                          path_effects=[pe.Stroke(linewidth=5.6, foreground='black'),
                                        pe.Normal()])
               for k, l in legend_items if len(sets[k])]
    fig.legend(handles=handles, loc='upper right', ncol=len(handles),
               fontsize=11.5, frameon=False, bbox_to_anchor=(0.99, 0.996),
               handlelength=2.0, columnspacing=1.2, handletextpad=0.5)

    # Tight manual placement for the 4 brain 3D axes so matplotlib's tall square
    # 3D boxes do not introduce vertical dead space.
    brain_lefts = [0.004, 0.232, 0.460, 0.688]
    brain_w = 0.236
    brain_bottom = 0.515
    brain_h = 0.425

    for idx_v, ((hemi, view), title) in enumerate(zip(views, titles)):
        ax = fig.add_axes([brain_lefts[idx_v], brain_bottom, brain_w, brain_h],
                          projection='3d')
        ax.set_facecolor('none')
        labels = labels_lh if hemi == 'lh' else labels_rh
        plotting.plot_surf(_mesh(hemi), surf_map=vert_vals(labels, hemi), bg_map=_sulc(hemi),
                           hemi=('left' if hemi == 'lh' else 'right'), view=view,
                           axes=ax, figure=fig, cmap='inferno', colorbar=False,
                           vmax=vmax, bg_on_data=False, alpha=1)
        coords, faces = geo[hemi]
        sv = SurfaceView(coords, faces, VIEWER[(hemi, view)])
        # Zoom slightly tighter around the mesh center to minimize blank padding
        lims = []
        for lo, hi in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim()):
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.85
            lims.append((mid - half, mid + half))
        # draw outline loops over the surface: disable matplotlib's inter-artist
        # 3D depth sorting (it sorts whole collections and the surface would
        # cover the on-surface lines); far-side geometry is already removed by
        # the visibility culling, so draw order = surface, then lines
        ax.computed_zorder = False
        for key in ('b2_only', 'nh_only', 'inter', 'top50'):
            mask = vert_mask(labels, hemi, sets[key])
            if OUTLINE_MODE == 'convex':
                loops = convex_hull_loops(mask, coords, vadj[hemi], sv.visible, sv.project)
            else:
                loops = sv.outline(mask)
            lw_under, lw_over, z_u, z_o = (4.6, 2.6, 4, 5) if key == 'top50' else (4.0, 2.2, 2, 3)
            for loop in loops:
                seg = np.stack([loop, np.roll(loop, -1, axis=0)], axis=1)
                # black underlay + colored line: readable over dark AND bright areas
                under = Line3DCollection(seg, colors='black', linewidths=lw_under, zorder=z_u)
                over = Line3DCollection(seg, colors=CONTOUR_COLORS[key], linewidths=lw_over, zorder=z_o)
                ax.add_collection3d(under)
                ax.add_collection3d(over)
        # keep the surface framing: collections must not rescale the axes
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
        # Compact view subtitle cleanly clear of the brain crown
        ax.text2D(0.5, 0.915, title, transform=ax.transAxes,
                  ha='center', va='bottom', fontsize=12.5, fontweight='semibold',
                  color='#1f2937')

    # Compact colorbar aligned with the brain silhouettes ($R^2$ title on top)
    cax = fig.add_axes([0.932, 0.585, 0.013, 0.265])
    cb = fig.colorbar(ScalarMappable(Normalize(0, vmax), cmap='inferno'), cax=cax)
    cb.ax.set_title('$R^2$', fontsize=13, fontweight='bold', pad=8)
    cb.ax.tick_params(labelsize=11)

    # Bottom row (Panels B, C, D) with generous horizontal room for larger y-tick labels
    ax_b = fig.add_axes([0.136, 0.075, 0.214, 0.405])
    ax_c = fig.add_axes([0.422, 0.075, 0.214, 0.405])
    ax_d = fig.add_axes([0.785, 0.075, 0.200, 0.405])

    draw_region_panels((ax_b, ax_c, ax_d), bdir=bdir, panel_letters=('B', 'C', 'D'))
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'fig_brain_coverage_map.{ext}', bbox_inches='tight', dpi=220)
    return fig

    r_nh = [pred[i] for i in sorted(nh)]
    r_inter = [pred[i] for i in sorted(inter)]
    r_top50 = sorted(pred)[-50:]
    r_out = [pred[i] for i in range(1000) if i not in nh and i not in b2]
    print(f'mean R²: NH2015-covered={np.mean(r_nh):.3f} | intersection={np.mean(r_inter):.3f} '
          f'| top-50={np.mean(r_top50):.3f} | outside coverage={np.mean(r_out):.3f}')
    missed = sorted(top50_set - set(nh) - set(b2))
    print(f'top-50 parcels OUTSIDE any coverage: {len(missed)} -> {missed}')


