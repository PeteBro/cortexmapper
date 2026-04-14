"""
Parcellation strategies for grouping fsaverage surface vertices.

Three modes are provided:

    VertexLevel             no parcellation — each vertex is its own parcel
    ROIParcellation       named parcels from a {name: vertex_indices} dict
    SearchlightParcellation overlapping per-vertex neighborhoods

All three expose the same interface:

    parcellation.n_parcels            int
    parcellation.labels               list of parcel identifiers
    parcellation.items()              yields (label, vertex_array) pairs
    parcellation.as_sparse_weights()  (n_parcels, n_vertices) mean-pooling
                                      sparse tensor for GPU parcel averaging

Building an ROIParcellation
-----------------------------
The class takes a plain dict — how you build it is up to the caller.

From a FreeSurfer .annot file, use the annot_to_rois helper:

    rois = annot_to_rois(lh_annot_path)
    parc = ROIParcellation(rois, n_vertices=163842)

From electrode geodesic neighbourhoods via SurfaceMapper:

    neighborhoods = mapper.vertices_within_radius(
        electrode_verts, hemisphere="L", radius_mm=5.0
    )
    rois = {f"elec_{i}": verts for i, (verts, _) in enumerate(neighborhoods)}
    parc = ROIParcellation(rois, n_vertices=163842)

From any custom definition:

    rois = {"V1": np.array([...]), "MT+": np.array([...])}
    parc = ROIParcellation(rois, n_vertices=163842)

Searchlight — pass an existing mapper to avoid rebuilding surface graphs:

    mapper = SurfaceMapper(fsaverage_dir)
    parc   = SearchlightParcellation("L", radius_mm=5.0, mapper=mapper)

Searchlight — or let the class build the mapper itself:

    parc = SearchlightParcellation("L", radius_mm=5.0, fsaverage_dir=fsaverage_dir)
"""

import os
import numpy as np
import scipy.sparse
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def annot_to_rois(annot_path):
    """Load a FreeSurfer .annot file and return a {name: vertex_indices} dict.

    Skips the 'unknown' parcel (index 0) and any parcel with no assigned
    vertices (e.g. medial wall regions).

    Parameters
    ----------
    annot_path : str
        Path to a hemisphere annotation file (e.g. lh.HCPMMP1.annot).

    Returns
    -------
    rois : dict {str: np.ndarray of int}
    """
    import nibabel.freesurfer.io as fsio

    labels, _, names = fsio.read_annot(annot_path)
    labels = np.array(labels, dtype=int)
    names  = [n.decode("utf-8") if isinstance(n, bytes) else n for n in names]

    rois = {}
    for i, name in enumerate(names):
        if i == 0:
            continue  # skip 'unknown' / unassigned
        verts = np.where(labels == i)[0]
        if len(verts) > 0:
            rois[name] = verts
    return rois


# ---------------------------------------------------------------------------
# VertexLevel — identity (no parcellation)
# ---------------------------------------------------------------------------

class VertexLevel:
    """No parcellation — each vertex is its own single-element parcel.

    Useful as a drop-in so analysis code can switch to full vertex resolution
    without changing any downstream logic.

    Parameters
    ----------
    n_vertices : int
        Total surface vertices (163842 per hemisphere on fsaverage).
    """

    def __init__(self, n_vertices):
        self.n_vertices = n_vertices

    @property
    def n_parcels(self):
        return self.n_vertices

    @property
    def labels(self):
        return list(range(self.n_vertices))

    def items(self):
        """Yield (vertex_idx, array([vertex_idx])) for each vertex."""
        for v in range(self.n_vertices):
            yield v, np.array([v], dtype=np.int64)

    def as_sparse_weights(self, device="cpu"):
        """Return the (n_vertices × n_vertices) identity as a sparse tensor."""
        idx     = torch.arange(self.n_vertices, dtype=torch.long)
        indices = torch.stack([idx, idx])
        values  = torch.ones(self.n_vertices, dtype=torch.float32)
        return torch.sparse_coo_tensor(
            indices, values, (self.n_vertices, self.n_vertices), device=device
        ).coalesce()


# ---------------------------------------------------------------------------
# ROIParcellation — named ROIs over surface vertices
# ---------------------------------------------------------------------------

class ROIParcellation:
    """Named parcels over a set of surface vertices.

    Takes a plain {name: vertex_indices} dict. Use annot_to_rois() to build
    one from a FreeSurfer .annot file, or construct it directly from mapper
    output, custom arrays, or any other source.

    Parameters
    ----------
    rois : dict {str: array-like of int}
        Mapping from ROI name to 0-based vertex indices.
    n_vertices : int
        Total number of vertices on the surface (e.g. 163842 for one
        fsaverage hemisphere). Needed to size the sparse weight matrix.
    """

    def __init__(self, rois, n_vertices):
        self.n_vertices   = n_vertices
        self.labels       = list(rois.keys())
        self.vertex_arrays = [np.asarray(v) for v in rois.values()]

    @property
    def n_parcels(self):
        return len(self.labels)

    def items(self):
        """Yield (name, vertex_array) pairs for each parcel."""
        yield from zip(self.labels, self.vertex_arrays)

    def as_sparse_weights(self, device="cpu"):
        """Return a (n_parcels × n_vertices) mean-pooling sparse tensor.

        Entry [p, v] = 1 / |parcel_p| if vertex v belongs to parcel p,
        so torch.sparse.mm(W, fmri_data) computes the per-parcel mean.
        """
        rows, cols, vals = [], [], []
        for p_idx, verts in enumerate(self.vertex_arrays):
            n = len(verts)
            rows.extend([p_idx] * n)
            cols.extend(verts.tolist())
            vals.extend([1.0 / n] * n)
        indices = torch.tensor([rows, cols], dtype=torch.long)
        values  = torch.tensor(vals, dtype=torch.float32)
        return torch.sparse_coo_tensor(
            indices, values, (self.n_parcels, self.n_vertices), device=device
        ).coalesce()


# ---------------------------------------------------------------------------
# SearchlightParcellation — overlapping per-vertex neighborhoods
# ---------------------------------------------------------------------------

class SearchlightParcellation:
    """One overlapping neighborhood per surface vertex.

    Each neighborhood contains all vertices within radius_mm, measured either
    along the surface (geodesic) or in straight-line 3D space (Euclidean).

    Geodesic neighborhoods are expensive to build (several minutes for a full
    hemisphere). Pass cache_path to save and reload automatically.

    Parameters
    ----------
    hemisphere : str
        'L' or 'R'.
    radius_mm : float
        Neighborhood radius in mm.
    mapper : SurfaceMapper, optional
        Pre-constructed mapper. Pass this when you already have one to avoid
        rebuilding the surface graphs.
    fsaverage_dir : str, optional
        Path to the fsaverage FreeSurfer subject directory. A SurfaceMapper is
        built internally when mapper is not supplied. One of mapper or
        fsaverage_dir must be given.
    method : str
        'geodesic' — along-surface distance via Dijkstra (default).
        'euclidean' — straight-line 3D distance via KDTree.
    cache_path : str or None
        If given, save/load the neighborhood matrix as a .npz file.
    """

    def __init__(self, hemisphere, radius_mm, mapper=None, fsaverage_dir=None,
                 method="geodesic", cache_path=None):
        if mapper is None:
            if fsaverage_dir is None:
                raise ValueError("Provide either mapper or fsaverage_dir.")
            from src.cortexmap.cortexmap.mapper import SurfaceMapper
            mapper = SurfaceMapper(fsaverage_dir)

        coords = mapper.lh_coords if hemisphere == "L" else mapper.rh_coords
        self.n_vertices = len(coords)

        if method == "geodesic":
            W_csr = self._load_or_build_geodesic(
                mapper.graphs[hemisphere], self.n_vertices, radius_mm, cache_path
            )
        elif method == "euclidean":
            W_csr = self._build_euclidean(coords, self.n_vertices, radius_mm)
        else:
            raise ValueError(f"method must be 'geodesic' or 'euclidean', got {method!r}")

        self.labels = list(range(self.n_vertices))
        self.vertex_arrays = [
            W_csr.indices[W_csr.indptr[v]:W_csr.indptr[v + 1]]
            for v in range(self.n_vertices)
        ]
        self._W_csr = W_csr

    def _load_or_build_geodesic(self, graph, n_vertices, radius_mm, cache_path):
        if cache_path is not None and os.path.exists(cache_path):
            print(f"Loading cached geodesic neighborhoods from {cache_path}...")
            return scipy.sparse.load_npz(cache_path).tocsr()

        print(f"Building geodesic neighborhoods (radius={radius_mm} mm) — this may take several minutes...")
        W = self._build_geodesic(graph, n_vertices, radius_mm)

        if cache_path is not None:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            scipy.sparse.save_npz(cache_path, W)
            print(f"  Saved to {cache_path}")

        return W

    @staticmethod
    def _build_geodesic(graph, n_vertices, radius_mm, batch_size=512):
        import networkx as nx
        from scipy.sparse.csgraph import dijkstra

        adj  = nx.to_scipy_sparse_array(graph, format="csr", weight="weight")
        rows, cols, vals = [], [], []

        for batch_start in range(0, n_vertices, batch_size):
            batch_end   = min(batch_start + batch_size, n_vertices)
            sources     = np.arange(batch_start, batch_end)
            dist_matrix = dijkstra(adj, indices=sources, limit=radius_mm, directed=False)

            for source_local_idx, source in enumerate(sources):
                neighbors = np.where(dist_matrix[source_local_idx] <= radius_mm)[0]
                n = len(neighbors)
                if n > 0:
                    rows.extend([source] * n)
                    cols.extend(neighbors.tolist())
                    vals.extend([1.0 / n] * n)

            print(f"  Geodesic build: {batch_end}/{n_vertices} vertices done", end="\r")

        print()
        return scipy.sparse.csr_matrix(
            (vals, (rows, cols)), shape=(n_vertices, n_vertices), dtype=np.float32
        )

    @staticmethod
    def _build_euclidean(coords, n_vertices, radius_mm):
        from scipy.spatial import cKDTree

        tree           = cKDTree(coords)
        neighbor_lists = tree.query_ball_point(coords, radius_mm)

        rows, cols, vals = [], [], []
        for source, neighbors in enumerate(neighbor_lists):
            n = len(neighbors)
            rows.extend([source] * n)
            cols.extend(neighbors)
            vals.extend([1.0 / n] * n)

        return scipy.sparse.csr_matrix(
            (vals, (rows, cols)), shape=(n_vertices, n_vertices), dtype=np.float32
        )

    @property
    def n_parcels(self):
        return self.n_vertices

    def items(self):
        """Yield (vertex_idx, neighbor_vertex_array) for each vertex."""
        yield from zip(self.labels, self.vertex_arrays)

    def as_sparse_weights(self, device="cpu"):
        """Return a (n_vertices × n_vertices) mean-pooling sparse tensor.

        Entry [v, u] = 1 / |neighborhood_v| if vertex u is in vertex v's
        neighborhood, so torch.sparse.mm(W, fmri_data) computes the
        neighborhood mean for each vertex.
        """
        W_coo   = self._W_csr.astype(np.float32).tocoo()
        indices = torch.tensor(np.stack([W_coo.row, W_coo.col]), dtype=torch.long)
        values  = torch.tensor(W_coo.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(
            indices, values, (self.n_vertices, self.n_vertices), device=device
        ).coalesce()
