"""
SurfaceMapper — nearest-vertex lookup and distance queries on the fsaverage
pial surface.

Loads lh.pial and rh.pial from a FreeSurfer subjects directory. Provides:

  nearest_vertex          find the closest surface vertex to one or more 3D coordinates
  vertex_distance         Euclidean or geodesic distance between vertex pairs
  vertices_within_radius  all vertices within a distance cutoff of one or more sources

Vertex indices are 0-based throughout. FreeSurfer and NSD electrode TSVs use
1-based indices — subtract 1 before passing to any method here.

Single-input calls return a single result; passing a list returns a list:

    dist, vertex = mapper.nearest_vertex([x, y, z], hemisphere="L")
    results      = mapper.nearest_vertex([[x1,y1,z1], [x2,y2,z2]], hemisphere="L")
    # [(dist1, vertex1), (dist2, vertex2)]

    d       = mapper.vertex_distance((v1, v2), hemisphere="L")
    results = mapper.vertex_distance([(v1, v2), (v3, v4)], hemisphere="L")
    # [d1, d2]
"""

import os
import numpy as np
import nibabel.freesurfer.io as fsio
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class SurfaceMapper:
    """Nearest-vertex lookup and distance queries on the fsaverage pial surface.

    Parameters
    ----------
    fsaverage_dir : str
        Path to the fsaverage subject directory.
        Must contain surf/lh.pial and surf/rh.pial.

    Attributes
    ----------
    lh_coords, rh_coords : np.ndarray, shape (163842, 3)
        Vertex coordinates in MNI305 mm space.
    lh_faces, rh_faces : np.ndarray, shape (n_faces, 3)
        Triangle face definitions (0-based vertex indices).
    """

    def __init__(self, fsaverage_dir):
        self.lh_coords, self.lh_faces = fsio.read_geometry(
            os.path.join(fsaverage_dir, "surf", "lh.pial")
        )
        self.rh_coords, self.rh_faces = fsio.read_geometry(
            os.path.join(fsaverage_dir, "surf", "rh.pial")
        )

        self._coords = {"L": self.lh_coords, "R": self.rh_coords}

        self._kdtrees = {
            "L": cKDTree(self.lh_coords),
            "R": cKDTree(self.rh_coords),
        }

        print("Building surface graphs for geodesic queries (runs once per session)...")
        self._adjs = {
            "L": self._build_surface_graph(self.lh_coords, self.lh_faces),
            "R": self._build_surface_graph(self.rh_coords, self.rh_faces),
        }
        print("  Done.")

    # ------------------------------------------------------------------
    # Coordinate → nearest vertex
    # ------------------------------------------------------------------

    def nearest_vertex(self, coords, hemisphere):
        """Find the nearest pial surface vertex to one or more 3D coordinates.

        Parameters
        ----------
        coords : array-like, shape (3,) or (N, 3)
            XYZ coordinate(s) in MNI305 mm space.
        hemisphere : str
            'L' or 'R'.

        Returns
        -------
        (distance, vertex) for a single input, or
        [(distance, vertex), ...] for multiple inputs.
        """
        coords = np.asarray(coords)
        single = coords.ndim == 1
        dists, verts = self._kdtrees[hemisphere].query(np.atleast_2d(coords))
        results = [(float(d), int(v)) for d, v in zip(dists, verts)]
        return results[0] if single else results

    # ------------------------------------------------------------------
    # Vertex-to-vertex distance
    # ------------------------------------------------------------------

    def vertex_distance(self, pairs, hemisphere, method="geodesic"):
        """Distance between one or more pairs of surface vertices.

        Parameters
        ----------
        pairs : (int, int) or list of (int, int)
            A single vertex pair or a list of pairs (0-based indices).
        hemisphere : str
            'L' or 'R'.
        method : str
            'geodesic' or 'euclidean'.

        Returns
        -------
        float for a single pair, or list of float for multiple pairs.
        """
        single = isinstance(pairs[0], (int, np.integer))
        pair_list = [pairs] if single else pairs

        if method == "geodesic":
            results = self._geodesic_distance(pair_list, hemisphere)
        elif method == "euclidean":
            results = self._euclidean_distance(pair_list, hemisphere)
        else:
            raise ValueError(f"method must be 'geodesic' or 'euclidean', got {method!r}")

        return results[0] if single else results

    def _geodesic_distance(self, pairs, hemisphere):
        v1s = np.array([p[0] for p in pairs])
        v2s = np.array([p[1] for p in pairs])
        unique_sources, inverse = np.unique(v1s, return_inverse=True)
        dist_matrix = dijkstra(self._adjs[hemisphere], indices=unique_sources, directed=False)
        return [float(dist_matrix[inverse[i], v2s[i]]) for i in range(len(pairs))]

    def _euclidean_distance(self, pairs, hemisphere):
        coords = self._coords[hemisphere]
        v1s    = np.array([p[0] for p in pairs])
        v2s    = np.array([p[1] for p in pairs])
        return list(np.linalg.norm(coords[v1s] - coords[v2s], axis=1).astype(float))

    # ------------------------------------------------------------------
    # Neighborhood query
    # ------------------------------------------------------------------

    def vertices_within_radius(self, vertex, hemisphere, radius_mm, method="geodesic"):
        """Return all vertices within radius_mm of one or more source vertices.

        Parameters
        ----------
        vertex : int or list of int
            0-based source vertex index/indices.
        hemisphere : str
            'L' or 'R'.
        radius_mm : float
            Distance cutoff in mm.
        method : str
            'geodesic' or 'euclidean'.

        Returns
        -------
        (vertices, distances) for a single input, or
        [(vertices, distances), ...] for multiple inputs.
        """
        single = np.isscalar(vertex)
        indices = np.atleast_1d(vertex)

        if method == "geodesic":
            results = self._geodesic_neighbors(indices, hemisphere, radius_mm)
        elif method == "euclidean":
            results = self._euclidean_neighbors(indices, hemisphere, radius_mm)
        else:
            raise ValueError(f"method must be 'geodesic' or 'euclidean', got {method!r}")

        return results[0] if single else results

    def _geodesic_neighbors(self, indices, hemisphere, radius_mm):
        dist_matrix = dijkstra(
            self._adjs[hemisphere], indices=indices, limit=radius_mm, directed=False
        )
        results = []
        for row in dist_matrix:
            mask = row <= radius_mm
            results.append((np.where(mask)[0], row[mask]))
        return results

    def _euclidean_neighbors(self, indices, hemisphere, radius_mm):
        coords        = self._coords[hemisphere]
        neighbor_lists = self._kdtrees[hemisphere].query_ball_point(coords[indices], radius_mm)
        results = []
        for src_idx, neighbors in zip(indices, neighbor_lists):
            verts = np.array(neighbors)
            dists = np.linalg.norm(coords[verts] - coords[src_idx], axis=1)
            results.append((verts, dists))
        return results

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _build_surface_graph(coords, faces):
        n = len(coords)
        i_idx = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 1], faces[:, 2], faces[:, 2], faces[:, 0]])
        j_idx = np.concatenate([faces[:, 1], faces[:, 0], faces[:, 2], faces[:, 1], faces[:, 0], faces[:, 2]])
        weights = np.linalg.norm(coords[i_idx] - coords[j_idx], axis=1)
        return csr_matrix((weights, (i_idx, j_idx)), shape=(n, n))
