"""
cortexmap — surface distance queries and parcellation for fsaverage cortical analyses.

Modules
-------
mapper.py
    SurfaceMapper class. Loads lh/rh pial geometry from a FreeSurfer subjects
    directory and provides:
        nearest_vertex           closest vertex to a 3D MNI305 coordinate
        vertex_distance          Euclidean or geodesic distance between vertex pairs
        vertices_within_radius   all vertices within a distance cutoff

parcellation.py
    Three parcellation classes — all share the same .n_parcels / .labels /
    .items() / .as_sparse_weights() interface:
        VertexLevel              no parcellation; each vertex is its own parcel
        ROIParcellation        named parcels from a {name: vertex_indices} dict
        SearchlightParcellation  overlapping per-vertex neighborhoods
    Plus a helper:
        annot_to_rois            convert a .annot file to a {name: vertices} dict

Typical workflows
-----------------
Atlas parcellation from a .annot file:

    from cortexmap.parcellation import ROIParcellation, annot_to_rois

    rois = annot_to_rois(lh_annot_path)
    parc = ROIParcellation(rois, n_vertices=163842)

Electrode-based ROIs from geodesic neighbourhoods:

    from cortexmap.mapper import SurfaceMapper
    from cortexmap.parcellation import ROIParcellation

    mapper = SurfaceMapper(fsaverage_dir)
    neighborhoods = mapper.vertices_within_radius(
        electrode_verts, hemisphere="L", radius_mm=5.0
    )
    rois = {f"elec_{i}": verts for i, (verts, _) in enumerate(neighborhoods)}
    parc = ROIParcellation(rois, n_vertices=163842)

Searchlight parcellation — reuse an existing mapper or let it build one:

    parc = SearchlightParcellation("L", radius_mm=5.0, mapper=mapper)
    parc = SearchlightParcellation("L", radius_mm=5.0, fsaverage_dir=fsaverage_dir)
"""

from .mapper import SurfaceMapper
from .parcellation import VertexLevel, ROIParcellation, SearchlightParcellation, annot_to_rois

__all__ = [
    "SurfaceMapper",
    "VertexLevel",
    "ROIParcellation",
    "SearchlightParcellation",
    "annot_to_rois",
]
