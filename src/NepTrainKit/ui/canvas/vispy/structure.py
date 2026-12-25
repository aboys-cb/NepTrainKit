"""VisPy-based widgets for rendering and exploring 3D structures.
"""

from __future__ import annotations
from typing import Any

from vispy.visuals.filters import ShadingFilter
from vispy.visuals.transforms import MatrixTransform, STTransform
from vispy.scene.cameras.perspective import PerspectiveCamera
from vispy.util import keys

from NepTrainKit.config import Config
from NepTrainKit.core.structure import table_info
from NepTrainKit.ui.canvas.structure_view import structure_view_state
from NepTrainKit.core.atom_inspection import pick_front_atom
from NepTrainKit.ui.canvas.atom_hover import AtomHoverController, projected_atom_discs
import numpy as np
from vispy.util.transforms import rotate
from vispy import app, scene, visuals
from vispy.geometry import MeshData, create_cylinder, create_cone, create_sphere
from vispy.scene.visuals import Mesh, Line, Text
from vispy.color import Color, get_colormap


AUTO_BAD_BOND_HIGHLIGHT_MAX_ATOMS = 500
_ARROW_MAX_RADIAL_SCALE = 1.5
_ARROW_SHAFT_FRACTION = 0.8
_ARROW_HEAD_FRACTION = 0.2
_DEFAULT_AXES_DIRECTIONS = (
    np.array([1.0, 0.0, 0.0], dtype=np.float64),
    np.array([0.0, 1.0, 0.0], dtype=np.float64),
    np.array([0.0, 0.0, 1.0], dtype=np.float64),
)
_HIGHLIGHT_HALO_COLOR = np.array([1.0, 1.0, 0.0, 0.6], dtype=np.float32)

_MAX_TABLE_ATOMIC_NUMBER = max(int(number) for number in table_info)
# Theme accent, translucent: distinct from the yellow short-contact halos.
_HOVER_HALO_COLOR = (0.0, 0.624, 0.667, 0.45)
_ATOM_RADIUS_LOOKUP = np.full(
    _MAX_TABLE_ATOMIC_NUMBER + 1,
    70.0 / 150.0,
    dtype=np.float32,
)
_ATOM_COLOR_LOOKUP = np.tile(
    np.asarray(Color("#808080").rgba, dtype=np.float32),
    (_MAX_TABLE_ATOMIC_NUMBER + 1, 1),
)
for _number, _info in table_info.items():
    _index = int(_number)
    _ATOM_RADIUS_LOOKUP[_index] = float(_info.get("radii", 70)) / 150.0
    try:
        _ATOM_COLOR_LOOKUP[_index] = np.asarray(
            Color(_info.get("color", "#808080")).rgba,
            dtype=np.float32,
        )
    except ValueError:
        pass


class _ReusableSphereMeshData(MeshData):
    """Mesh data whose sphere normals remain valid when atoms only translate."""

    def __init__(self, *, vertices, faces, vertex_colors, vertex_normals):
        super().__init__(
            vertices=vertices,
            faces=faces,
            vertex_colors=vertex_colors,
        )
        self._fixed_vertex_normals = np.ascontiguousarray(
            vertex_normals, dtype=np.float32
        )
        self._fixed_face_vertex_normals = np.ascontiguousarray(
            self._fixed_vertex_normals[np.asarray(faces)], dtype=np.float32
        )

    def get_vertex_normals(self, indexed=None):
        if indexed is None:
            return self._fixed_vertex_normals
        if indexed == "faces":
            return self._fixed_face_vertex_normals
        raise ValueError("Invalid indexing mode. Accepts: None, 'faces'")


class StructureTurntableCamera(scene.cameras.TurntableCamera):
    """Turntable camera with structure-view mouse bindings."""

    def __init__(self, *args, translate_speed=1.3, **kwargs):
        super().__init__(*args, translate_speed=translate_speed, **kwargs)
        self._rotation_center = None
        self._rotation_center_changed_callback = None

    def set_rotation_center(self, center):
        self._rotation_center = tuple(float(v) for v in np.asarray(center, dtype=np.float64).reshape(3))
        self._notify_rotation_center_changed()

    def clear_rotation_center(self):
        self._rotation_center = None
        self._notify_rotation_center_changed()

    def set_rotation_center_changed_callback(self, callback):
        self._rotation_center_changed_callback = callback

    def _notify_rotation_center_changed(self):
        callback = self._rotation_center_changed_callback
        if callback is not None:
            try:
                callback()
            except Exception:
                pass

    def _translation_scale(self):
        if self.fov == 0:
            return self._scale_factor
        return float(self._actual_distance or self._distance or self._scale_factor)

    def _center_delta_for_screen_delta(self, screen_delta):
        norm = np.mean(self._viewbox.size)
        dist = -np.asarray(screen_delta, dtype=np.float64)[:2] / norm * self._translation_scale()
        dist[1] *= -1
        dx, dy, dz = self._dist_to_trans(dist)
        ff = self._flip_factors
        up, forward, right = self._get_dim_vectors()
        dx, dy, dz = right * dx + forward * dy + up * dz
        dx, dy, dz = ff[0] * dx, ff[1] * dy, dz * ff[2]
        return np.asarray([dx, dy, dz], dtype=np.float64)

    def _translate_from_mouse_delta(self, p1, p2):
        if self._event_value is None or len(self._event_value) == 2:
            self._event_value = self.center
        delta = np.asarray(p2, dtype=np.float64)[:2] - np.asarray(p1, dtype=np.float64)[:2]
        dx, dy, dz = self._center_delta_for_screen_delta(delta)
        c = self._event_value
        self.center = c[0] + dx, c[1] + dy, c[2] + dz
        if self._rotation_center is None:
            self._notify_rotation_center_changed()

    def _project_scene_point(self, point):
        try:
            mapped = self._viewbox.scene.node_transform(self._viewbox.canvas.scene).map(
                np.asarray([point], dtype=np.float64)
            )[0]
        except Exception:
            return None
        mapped = np.asarray(mapped, dtype=np.float64)
        if mapped.shape[0] >= 4:
            if not np.isfinite(mapped[3]) or abs(mapped[3]) <= 1e-12:
                return None
            mapped = mapped[:2] / mapped[3]
        else:
            mapped = mapped[:2]
        if not np.all(np.isfinite(mapped)):
            return None
        return mapped

    def _update_rotation(self, event):
        p1 = event.mouse_event.press_event.pos
        p2 = event.mouse_event.pos
        pivot = self._rotation_center
        if pivot is None:
            return super()._update_rotation(event)

        if self._event_value is None or len(self._event_value) != 4:
            self._event_value = (
                self.azimuth,
                self.elevation,
                tuple(float(v) for v in self.center),
                self._project_scene_point(pivot),
            )
        start_azimuth, start_elevation, start_center, pivot_screen = self._event_value
        delta = p2 - p1
        self.center = start_center
        self.azimuth = start_azimuth - delta[0] * 0.5
        self.elevation = start_elevation + delta[1] * 0.5
        current_screen = self._project_scene_point(pivot)
        if pivot_screen is None or current_screen is None:
            return
        correction = np.asarray(pivot_screen, dtype=np.float64) - np.asarray(current_screen, dtype=np.float64)
        if np.any(np.abs(correction) > 1e-6):
            center = np.asarray(self.center, dtype=np.float64) + self._center_delta_for_screen_delta(correction)
            self.center = tuple(float(v) for v in center)

    def viewbox_mouse_event(self, event):
        """Use left drag for rotate, right drag for pan, wheel for zoom."""
        if event.handled or not self.interactive:
            return

        PerspectiveCamera.viewbox_mouse_event(self, event)

        if event.type == 'mouse_release':
            self._event_value = None
        elif event.type == 'mouse_press':
            event.handled = True
        elif event.type == 'mouse_move':
            if event.press_event is None:
                return
            if 1 in event.buttons and 2 in event.buttons:
                return

            modifiers = event.mouse_event.modifiers
            p1 = event.mouse_event.press_event.pos
            p2 = event.mouse_event.pos
            d = p2 - p1

            if 1 in event.buttons and not modifiers:
                self._update_rotation(event)
            elif 2 in event.buttons and not modifiers:
                self._translate_from_mouse_delta(p1, p2)
            elif 1 in event.buttons and keys.SHIFT in modifiers:
                self._translate_from_mouse_delta(p1, p2)
            elif 2 in event.buttons and keys.SHIFT in modifiers:
                if self._event_value is None:
                    self._event_value = self._fov
                fov = self._event_value - d[1] / 5.0
                self.fov = min(180.0, max(0.0, fov))


def create_arrow_mesh()->MeshData:
    """Create mesh geometry describing an arrow aligned with the +Z axis.
    
    Returns
    -------
    vispy.geometry.MeshData
        Mesh combining a cylinder shaft and cone head.
    """
    cyl = create_cylinder(1, 16, radius=[0.05, 0.05], length=_ARROW_SHAFT_FRACTION)
    cone = create_cone(16, radius=0.1, length=_ARROW_HEAD_FRACTION)
    verts = np.vstack((cyl.get_vertices(), cone.get_vertices() + [0, 0, _ARROW_SHAFT_FRACTION]))
    faces = np.vstack((cyl.get_faces(),
                       cone.get_faces() + len(cyl.get_vertices())))
    return MeshData(vertices=verts, faces=faces)


def _safe_axis_directions(cell) -> list[np.ndarray]:
    """Return finite unit directions for lattice axes, falling back to XYZ for zero vectors."""
    cell_arr = np.asarray(cell, dtype=np.float64)
    if cell_arr.shape != (3, 3):
        return [axis.copy() for axis in _DEFAULT_AXES_DIRECTIONS]
    directions: list[np.ndarray] = []
    for axis_vec, fallback in zip(cell_arr, _DEFAULT_AXES_DIRECTIONS):
        norm = float(np.linalg.norm(axis_vec))
        if np.isfinite(norm) and norm > 1e-12 and np.all(np.isfinite(axis_vec)):
            directions.append(axis_vec / norm)
        else:
            directions.append(fallback.copy())
    return directions


def _arrow_scale_parameters(
    lengths: np.ndarray,
    *,
    max_radial_scale: float = _ARROW_MAX_RADIAL_SCALE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(radial_scale, shaft_length, head_length)`` for arrow lengths.

    Keeps shaft/head thickness bounded while scaling the shaft length along the
    vector direction so high-force arrows stay slender and readable.
    """
    lengths_arr = np.asarray(lengths, dtype=np.float64)
    radial_scale = np.minimum(lengths_arr, float(max_radial_scale))
    head_length = _ARROW_HEAD_FRACTION * radial_scale
    shaft_length = lengths_arr - head_length
    return radial_scale, shaft_length, head_length


def _arrow_rotations_from_z(directions: np.ndarray) -> np.ndarray:
    """Return batch ``(N, 3, 3)`` SO(3) rotation matrices mapping ``+Z`` to ``directions``."""
    dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = dirs / safe_norms

    dx = unit[:, 0]
    dy = unit[:, 1]
    dz = unit[:, 2]
    one_plus_dz = 1.0 + dz
    antiparallel = one_plus_dz <= 1e-6
    inv = np.where(antiparallel, 0.0, 1.0 / np.where(antiparallel, 1.0, one_plus_dz))

    rot = np.empty((unit.shape[0], 3, 3), dtype=np.float64)
    rot[:, 0, 0] = np.where(antiparallel, 1.0, 1.0 - dx * dx * inv)
    rot[:, 0, 1] = np.where(antiparallel, 0.0, -dx * dy * inv)
    rot[:, 0, 2] = np.where(antiparallel, 0.0, dx)

    rot[:, 1, 0] = np.where(antiparallel, 0.0, -dx * dy * inv)
    rot[:, 1, 1] = np.where(antiparallel, -1.0, 1.0 - dy * dy * inv)
    rot[:, 1, 2] = np.where(antiparallel, 0.0, dy)

    rot[:, 2, 0] = np.where(antiparallel, 0.0, -dx)
    rot[:, 2, 1] = np.where(antiparallel, 0.0, -dy)
    rot[:, 2, 2] = np.where(antiparallel, -1.0, dz)
    return rot


def _arrow_rotation_from_z(direction: np.ndarray) -> np.ndarray:
    """Return a column-vector transform from +Z to ``direction``."""
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    axis = np.cross(z_axis, direction)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-6:
        angle = np.degrees(
            np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        )
        # vispy.util.transforms.rotate() follows the row-vector convention,
        # while the arrow mesh below is transformed as column vectors.
        return rotate(angle, axis).T
    if direction[2] < 0:
        return rotate(180, (1, 0, 0)).T
    return np.eye(4)


class ArrowAxes:
    """Manage 3D arrow-based coordinate axes attached to a parent node.
    """
    def __init__(
        self,
        canvas,
        parent,
        directions=None,
        colors=None,
        labels=None,
        label_positions=None,
        scale=0.5,
        font_size=12
    ):
        """Initialise arrow visuals representing orthogonal axes.
        
        Parameters
        ----------
        canvas : scene.SceneCanvas
            Canvas used for event handling.
        parent : scene.Node
            Parent node that receives the axes visuals.
        directions : Sequence[Sequence[float]], optional
            Direction vectors for each axis.
        colors : Sequence, optional
            Colours applied to each axis arrow.
        labels : Sequence[str], optional
            Axis label strings.
        label_positions : Sequence[Sequence[float]], optional
            Positions used for label placement.
        scale : float, optional
            Uniform scale factor applied to the arrows.
        font_size : float, optional
            Font size used for axis labels.
        """
        self.canvas = canvas
        self.axis_root = scene.Node(parent=parent)
        self.arrow_mesh = create_arrow_mesh()
        self.transform = MatrixTransform()
        self.axis_root.transform = self.transform

        # Default values
        self.directions = directions or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.colors = colors or ['red', 'green', 'blue']
        self.labels = labels or ['X', 'Y', 'Z']
        self.label_positions = label_positions or [[0.6, 0, 0], [0, 0.6, 0], [0, 0, 0.6]]
        self.scale = scale
        self.font_size = font_size
        self.arrows = []
        self.arrow_transforms = []
        self.label_visuals = []

        # Create arrows and labels
        self._create_arrows()
        self._create_labels()

        # Connect events
        self.canvas.events.mouse_move.connect(self._on_mouse_move)
        self.canvas.events.resize.connect(self._on_resize)

        # Initial update
        self._update_axis()

    def _arrow_transform(self, direction):
        """Build a transform that aligns the arrow mesh to ``direction``."""
        transform = MatrixTransform()
        direction = np.array(direction, dtype=float)
        if np.linalg.norm(direction) == 0:
            raise ValueError("Direction vector is zero, cannot normalize.")
        direction /= np.linalg.norm(direction)

        z_axis = np.array([0, 0, 1], dtype=float)
        if not np.allclose(direction, z_axis) and not np.allclose(direction, -z_axis):
            axis = np.cross(z_axis, direction)
            axis_norm = np.linalg.norm(axis)
            if axis_norm > 1e-6:
                axis /= axis_norm
                angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0)) * 180 / np.pi
                transform.rotate(angle, axis)
            elif np.allclose(direction, -z_axis):
                transform.rotate(180, [1, 0, 0])
        transform.scale([self.scale, self.scale, self.scale])
        return transform

    def _create_arrows(self):
        """Create arrow meshes for each axis direction.
        
        Parameters
        ----------
        directions : Sequence[Sequence[float]]
            Direction vectors for each axis.
        colors : Sequence
            Colour values for each axis arrow.
        scale : float
            Uniform scale factor applied to meshes.
        """
        for i, (direction, color) in enumerate(zip(self.directions, self.colors)):
            arrow = Mesh(meshdata=self.arrow_mesh, color=color, parent=self.axis_root)
            # arrow.set_gl_state(depth_test=False, depth_func='always', cull_face=False)
            transform = self._arrow_transform(direction)
            arrow.transform = transform
            self.arrows.append(arrow)
            self.arrow_transforms.append(transform)

            # Debug direction
            # print(f"Axis {self.labels[i]} direction: {direction}")

    def _create_labels(self):
        """Create axis label visuals and position them relative to the origin.
        
        Parameters
        ----------
        labels : Sequence[str]
            Axis label strings.
        label_positions : Sequence[Sequence[float]]
            Positions used for label placement.
        font_size : float
            Font size for the labels.
        """
        for label, color, pos in zip(self.labels, self.colors, self.label_positions):
            text = Text(
                label,
                color=color,
                bold=False,
                font_size=self.font_size,
                anchor_x='center',
                anchor_y='center',
                pos=pos,
                parent=self.axis_root
            )
            self.label_visuals.append(text)
            # text.set_gl_state(depth_test=False)

    def update_directions(self, directions):
        """Update arrow orientations without recreating visuals or event hooks."""
        self.directions = directions
        for arrow, direction in zip(self.arrows, self.directions):
            arrow.transform = self._arrow_transform(direction)
        self.axis_root.update()

    def _update_axis(self, event=None):
        """Update arrow transform and label to reflect a new orientation.
        
        Parameters
        ----------
        index : int
            Axis index being updated.
        direction : Sequence[float]
            Target direction vector.
        """

        cam = self.canvas.view.camera
        self.axis_root.transform.reset()
        self.axis_root.transform.rotate(cam.roll, (0, 0, 1))
        self.axis_root.transform.rotate(cam.elevation+90, (1, 0, 0))
        self.axis_root.transform.rotate(cam.azimuth, (0, 1, 0))
        self.axis_root.transform.scale((100, 100, 0.001))
        self.axis_root.transform.translate((80, self.canvas.size[1] - 80))

        self.axis_root.update()

    def _on_mouse_move(self, event):
        """Rotate axes to follow camera changes on mouse move.
        """
        if event.button == 1 and event.is_dragging:
            self._update_axis()

    def _on_resize(self, event):
        """Keep axes aligned after canvas resize events.
        """
        self._update_axis()

class StructurePlotWidget(scene.SceneCanvas):

    """SceneCanvas widget for rendering and interacting with 3D structures.
    """
    def __init__(self, *args, **kwargs):
        """Initialise the scene canvas, default geometry templates, and event hooks.
        
        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :class:`vispy.scene.SceneCanvas`.
        **kwargs : dict
            Keyword arguments forwarded to :class:`vispy.scene.SceneCanvas`.
        """
        super().__init__( *args, **kwargs)
        self.unfreeze()
        self._lattice_color = (0.0, 0.0, 0.0, 1.0)
        self._lattice_lines_pos = None
        self.apply_style_from_config(redraw_lattice=False)

        self.grid = self.central_widget.add_grid(margin=5
                                                 )

        self.grid.spacing = 3

        self.view = self.grid.add_view(row=0,col=0,row_span=10,col_span=8)

        self.view.camera = 'turntable'  # Interactive camera
        self.auto_view=False
        self._has_fitted_structure = False
        self.ortho = False
        self.atom_items = []  # Store atom meshes and metadata
        self.bond_items = []  # Store bond meshes
        self._bond_mesh = None
        self._bond_meshdata = None
        self._bond_shading_filter = None
        self.arrow_items = []
        self.arrow_colorbar = None
        self._arrow_mesh = None
        self._arrow_meshdata = None
        self._arrow_shading_filter = None
        self._arrow_base_xy = None
        self._arrow_shaft_z_norm = None
        self._arrow_head_z_norm = None
        self._arrow_base_normals = None
        self._arrow_base_faces = None
        self._arrow_base_vertex_count = 0
        self._arrow_colorbar_signature = None
        self._highlighted_atoms: set[int] = set()
        self._highlight_halo_mesh = None
        self._highlight_halo_meshdata = None
        self._highlight_halo_shading_filter = None
        self._rotation_center_marker = None
        self._atom_mesh = None
        self._atom_meshdata = None
        self._atom_signature = None
        self._atom_template_vertices = None
        self._atom_faces = None
        self._atom_colors = None
        self._atom_sizes = None
        self._atom_colors_by_atom = None
        self._axes_signature = None
        self._lighting_initialized = False
        self.arrow_config:dict[str,Any]
        self.arrow_config = None
        self.lattice_item = None  # Store lattice lines
        self.structure = None
        self.show_bond_flag = False
        self.axes=None
        self.scale_factor = 1
        initial_camera_dir = (0, -1, 0)  # for a default initialised camera

        self.initial_light_dir = self.view.camera.transform.imap(initial_camera_dir)[:3]

        # Precompute sphere template (reduced resolution)

        self.sphere_meshdata =create_sphere(15,15,depth=10,radius= 1 ,offset=False)


        # Precompute cylinder template
        self.cylinder_meshdata = create_cylinder(1, 10, radius=[0.1, 0.1], offset=False)





        self.shading_filter = ShadingFilter(shading="smooth",
                                            ambient_light = (1, 1, 1, .5),


                                            )
        self.set_projection(False)
        self.events.mouse_move.connect(self._on_mouse_move)
        self.events.resize.connect(self._on_resize)
        self.events.mouse_double_click.connect(self._on_mouse_double_click)
        self._hover_halo = None
        self._atom_hover = AtomHoverController(self.native, self)

    def _install_camera_callbacks(self):
        setter = getattr(self.view.camera, "set_rotation_center_changed_callback", None)
        if setter is not None:
            setter(self._refresh_rotation_center_marker)
    def _on_mouse_move(self,ev):
        """Handle mouse move events (placeholder for future interaction hooks).
        
        Parameters
        ----------
        ev : vispy.app.MouseEvent
            Mouse move event.
        """
        pass
    def _on_resize(self,ev):
        """Maintain overlay placement after a canvas resize.
        
        Parameters
        ----------
        ev : vispy.app.CanvasResizeEvent
            Resize event carrying the new canvas size.
        """
        pass
        if self.arrow_colorbar is not None:


            self.arrow_colorbar.pos=[self.size[0]-50,self.size[1]-150]
            self.arrow_colorbar.update()
            # self.update( self.arrow_colorbar)

    def _nearest_atom_index_at_canvas_pos(self, pos, max_distance=18.0):
        """Return nearest atom index under a canvas position, if any."""
        structure = getattr(self, "structure", None)
        if structure is None:
            return None
        positions = np.asarray(getattr(structure, "positions", []), dtype=np.float64)
        if positions.ndim != 2 or positions.shape[0] == 0 or positions.shape[1] != 3:
            return None
        try:
            mapped = self.view.scene.node_transform(self.scene).map(positions)
        except Exception:
            return None
        mapped = np.asarray(mapped, dtype=np.float64)
        if mapped.ndim != 2 or mapped.shape[0] != positions.shape[0]:
            return None
        if mapped.shape[1] >= 4:
            w = mapped[:, 3]
            valid = np.isfinite(w) & (np.abs(w) > 1e-12)
            screen = mapped[:, :2] / w[:, None]
        else:
            valid = np.ones(mapped.shape[0], dtype=bool)
            screen = mapped[:, :2]
        click = np.asarray(pos, dtype=np.float64)[:2]
        valid &= np.all(np.isfinite(screen), axis=1)
        if not np.any(valid):
            return None
        dist2 = np.sum((screen - click) ** 2, axis=1)
        dist2[~valid] = np.inf
        atom_index = int(np.argmin(dist2))
        if dist2[atom_index] > float(max_distance) ** 2:
            return None
        return atom_index

    def atom_index_at(self, pos):
        """Return the front-most atom whose rendered sphere covers ``pos``."""
        structure = getattr(self, "structure", None)
        sizes = self._atom_sizes
        if structure is None or sizes is None:
            return None
        positions = np.asarray(structure.positions, dtype=np.float64).reshape(-1, 3)
        sizes = np.asarray(sizes, dtype=np.float64).reshape(-1)
        if positions.shape[0] == 0 or sizes.shape[0] != positions.shape[0]:
            return None
        transform = self.view.scene.node_transform(self.scene)
        clip = np.asarray(transform.map(positions), dtype=np.float64)
        offsets = [
            np.asarray(
                transform.map(positions + sizes[:, None] * axis), dtype=np.float64
            )
            for axis in np.eye(3)
        ]
        screen, depth, radius = projected_atom_discs(
            clip, offsets, lambda points: points[:, :2]
        )
        return pick_front_atom(screen, depth, radius, pos)

    def set_hover_atom(self, atom_index):
        """Show a translucent halo around the hovered atom, or remove it."""
        if self._hover_halo is not None:
            self._hover_halo.parent = None
            self._hover_halo = None
        if atom_index is not None and 0 <= atom_index < len(self.atom_items):
            atom = self.atom_items[atom_index]
            vertices = self.sphere_meshdata.get_vertices() * atom['size'] * 1.3 + atom['position']
            self._hover_halo = Mesh(
                meshdata=MeshData(vertices=vertices, faces=self.sphere_meshdata.get_faces()),
                color=_HOVER_HALO_COLOR,
                shading='smooth',
                parent=self.view.scene,
            )
        self.update()

    def _rotation_center_marker_size(self):
        structure = getattr(self, "structure", None)
        if structure is None:
            return 0.25
        try:
            positions = np.asarray(structure.positions, dtype=np.float64)
            span = float(np.max(np.ptp(positions, axis=0))) if positions.size else 0.0
        except Exception:
            span = 0.0
        return max(span * 0.04, 0.25)

    def _set_rotation_center_marker(self, center):
        center = np.asarray(center, dtype=np.float32).reshape(3)
        size = np.float32(self._rotation_center_marker_size())
        axes = np.eye(3, dtype=np.float32) * size
        pos = np.array(
            [
                center - axes[0],
                center + axes[0],
                center - axes[1],
                center + axes[1],
                center - axes[2],
                center + axes[2],
            ],
            dtype=np.float32,
        )
        colors = np.array(
            [
                [1.0, 0.15, 0.10, 1.0],
                [1.0, 0.15, 0.10, 1.0],
                [0.10, 0.70, 0.20, 1.0],
                [0.10, 0.70, 0.20, 1.0],
                [0.15, 0.35, 1.0, 1.0],
                [0.15, 0.35, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        if self._rotation_center_marker is None:
            self._rotation_center_marker = Line(
                pos=pos,
                color=colors,
                connect="segments",
                width=3,
                method="gl",
                antialias=True,
                parent=self.view.scene,
            )
            self._rotation_center_marker.set_gl_state(depth_test=False)
        else:
            self._rotation_center_marker.set_data(pos=pos, color=colors, connect="segments")

    def _current_rotation_center(self):
        camera = self.view.camera
        center = getattr(camera, "_rotation_center", None)
        if center is None:
            center = getattr(camera, "center", None)
        if center is None:
            return None
        try:
            return np.asarray(center, dtype=np.float64).reshape(3)
        except Exception:
            return None

    def _refresh_rotation_center_marker(self):
        if getattr(self, "structure", None) is None:
            self._clear_rotation_center_marker()
            return
        center = self._current_rotation_center()
        if center is None:
            self._clear_rotation_center_marker()
            return
        self._set_rotation_center_marker(center)

    def _clear_rotation_center_marker(self):
        if self._rotation_center_marker is not None:
            self._rotation_center_marker.parent = None
            self._rotation_center_marker = None

    def _on_mouse_double_click(self, event):
        """Set rotation center to the atom nearest a left double-click."""
        if getattr(event, "button", None) != 1:
            return
        atom_index = self._nearest_atom_index_at_canvas_pos(event.pos)
        if atom_index is None:
            return
        try:
            center = np.asarray(self.structure.positions[atom_index], dtype=np.float64).reshape(3)
            setter = getattr(self.view.camera, "set_rotation_center", None)
            if setter is not None:
                setter(center)
            else:
                self.view.camera.center = tuple(float(v) for v in center)
                self._refresh_rotation_center_marker()
            event.handled = True
            self.update()
        except Exception:
            return
    def set_auto_view(self,auto_view):
        """Toggle automatic camera framing when a structure is displayed.
        
        Parameters
        ----------
        auto_view : bool
            Whether to re-frame the camera on each call to :meth:`show_structure`.
        """
        self.auto_view=auto_view
        if self.structure is not None:

            self.show_structure(self.structure)

    def reset_camera_fit(self):
        """Fit the next displayed structure without enabling continuous auto view."""
        self._has_fitted_structure = False


    def set_projection(self, ortho=True):
        """Switch between orthographic and perspective projection.
        
        Parameters
        ----------
        ortho : bool, optional
            Enable orthographic projection when ``True``.
        """
        self.ortho = ortho
        current_state = {
            'center': self.view.camera.center,
            'elevation': self.view.camera.elevation,
            'azimuth': self.view.camera.azimuth,

        }
        if self.ortho:
            self.view.camera = StructureTurntableCamera(
                fov=0,  # Orthographic
                **current_state
            )
            self._install_camera_callbacks()
            self.view.camera.distance=350

        else:
            self.view.camera = StructureTurntableCamera(
                fov=60,  # Perspective
                **current_state
            )
            self._install_camera_callbacks()
            self.view.camera.distance=50

        self._refresh_rotation_center_marker()
        self.update()

    def set_show_bonds(self, show_bonds=True):
        """Toggle bond visibility and adjust atom scaling.
        
        Parameters
        ----------
        show_bonds : bool, optional
            Whether bond geometry should be drawn when a structure is shown.
        """
        self.show_bond_flag = show_bonds
        if self.structure is not None:
            self.scale_factor = 0.6 if show_bonds else 1
            self.show_structure(self.structure)

    def update_lighting(self):
        """Update shading filters to align lighting with the current camera orientation.
        """
        transform = self.view.camera.transform
        dir = np.concatenate((self.initial_light_dir, [0]))
        light_dir = tuple(transform.map(dir)[:3])
        # Update shading filters for atoms, bonds, arrows, and halos
        for shading_filter in (
            self.shading_filter,
            self._bond_shading_filter,
            self._arrow_shading_filter,
            self._highlight_halo_shading_filter,
        ):
            if shading_filter is not None:
                shading_filter.light_dir = light_dir
        self.update()

        return


    def apply_style_from_config(self, redraw_lattice: bool = True):
        """Apply background and lattice line styles from persisted configuration."""
        bg = Config.get("widget", "structure_bg_color", "#FFFFFF")
        try:
            self.bgcolor = tuple(Color(str(bg)).rgba)
        except Exception:
            self.bgcolor = "white"

        lattice = Config.get("widget", "structure_lattice_color", "#000000")
        try:
            self._lattice_color = tuple(Color(str(lattice)).rgba)
        except Exception:
            self._lattice_color = (0.0, 0.0, 0.0, 1.0)

        lattice_item = getattr(self, "lattice_item", None)
        if redraw_lattice and lattice_item is not None and self._lattice_lines_pos is not None:
            try:
                lattice_item.set_data(
                    pos=self._lattice_lines_pos,
                    color=self._lattice_color,
                    connect="segments",
                )
            except Exception:
                pass

        self.update()

    def show_lattice(self, structure):
        """Draw the crystal lattice as line segments.
        
        Parameters
        ----------
        structure : Any
            Structure object exposing ``cell`` coordinates.
        """
        origin = np.array([0.0, 0.0, 0.0])
        a1, a2, a3 = structure.cell
        vertices = np.array([
            origin, a1, a2, a1 + a2, a3, a1 + a3, a2 + a3, a1 + a2 + a3
        ])
        edges = [
            [0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3],
            [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]
        ]
        lines = np.array([vertices[edge] for edge in edges]).reshape(-1, 3)
        self._lattice_lines_pos = lines
        if self.lattice_item:
            self.lattice_item.set_data(
                pos=lines,
                color=self._lattice_color,
                connect='segments',
            )
        else:
            self.lattice_item = Line(
                pos=lines,
                color=self._lattice_color,
                width=1.5,
                connect='segments',
                method='gl',
                parent=self.view.scene,antialias=True
            )


        #
        # def update_axis_visual():
        #     """Sync XYZAxis visual with camera angles"""
        #     axis.transform.reset()
        #
        #     axis.transform.rotate(self.view.camera.roll, (0, 0, 1))
        #     axis.transform.rotate(self.view.camera.elevation+90, (1, 0, 0))
        #     axis.transform.rotate(self.view.camera.azimuth, (0, 1, 0))
        #     axis.transform.scale((50, 50, 0.001))
        #     axis.transform.translate((50., 50.))
        #
        #     axis.update()
        #
        # update_axis_visual()
        #
        # @self.events.mouse_move.connect
        # def on_mouse_move(event):
        #     if event.button == 1 and event.is_dragging:
        #         update_axis_visual()
        #
        #
        directions = _safe_axis_directions(structure.cell)
        axes_signature = tuple(np.round(np.asarray(directions, dtype=np.float64).ravel(), 8))
        if self.axes is None:
            self.axes = ArrowAxes(
                canvas=self,
                parent=self.scene,
                directions=directions,
                colors=['red', 'green', 'blue'],
                labels=['X', 'Y', 'Z'],
                label_positions=[[0.6, 0, 0], [0, 0.6, 0], [0, 0, 0.6]],
                scale=0.5,
                font_size=12
            )
            self._axes_signature = axes_signature
        elif self._axes_signature != axes_signature:
            self.axes.update_directions(directions)
            self._axes_signature = axes_signature

    def _clear_bond_visuals(self):
        """Remove any existing bond meshes from the scene."""
        if self._bond_mesh is not None:
            self._bond_mesh.parent = None
            self._bond_mesh = None
        self._bond_meshdata = None
        self._bond_shading_filter = None
        self.bond_items = []

    def show_bond(self, structure):
        """Draw bonds as vectorized half-cylinders between atom pairs.
        
        Parameters
        ----------
        structure : Any
            Structure containing atom positions and metadata.
        """
        if not self.show_bond_flag:
            self._clear_bond_visuals()
            return
        bond_pairs = structure.get_bond_pairs()
        if bond_pairs is None or len(bond_pairs) == 0:
            self._clear_bond_visuals()
            return

        pairs = np.asarray(bond_pairs, dtype=np.intp).reshape(-1, 2)
        if pairs.shape[0] == 0:
            self._clear_bond_visuals()
            return

        positions = np.asarray(structure.positions, dtype=np.float32)
        numbers = np.asarray(structure.numbers, dtype=np.intp)
        idx0 = pairs[:, 0]
        idx1 = pairs[:, 1]

        pos1 = positions[idx0]
        pos2 = positions[idx1]
        vectors = pos2 - pos1
        full_lengths = np.linalg.norm(vectors, axis=1)

        z0 = numbers[idx0]
        z1 = numbers[idx1]
        style0 = np.where((z0 >= 0) & (z0 <= _MAX_TABLE_ATOMIC_NUMBER), z0, 0)
        style1 = np.where((z1 >= 0) & (z1 <= _MAX_TABLE_ATOMIC_NUMBER), z1, 0)

        scale_factor = np.float32(self.scale_factor)
        radius1 = _ATOM_RADIUS_LOOKUP[style0] * scale_factor
        radius2 = _ATOM_RADIUS_LOOKUP[style1] * scale_factor
        bond_lengths = full_lengths - radius1 - radius2

        valid = (
            np.isfinite(full_lengths)
            & (full_lengths > 1e-12)
            & np.isfinite(bond_lengths)
            & (bond_lengths > 1e-12)
        )
        if not np.any(valid):
            self._clear_bond_visuals()
            return

        pos1 = pos1[valid]
        vectors = vectors[valid]
        full_lengths = full_lengths[valid]
        radius1 = radius1[valid]
        half_lengths = (bond_lengths[valid] * np.float32(0.5)).astype(np.float32, copy=False)
        color1 = _ATOM_COLOR_LOOKUP[style0[valid]]
        color2 = _ATOM_COLOR_LOOKUP[style1[valid]]

        directions = (vectors / full_lengths[:, None]).astype(np.float32, copy=False)
        start1 = pos1 + directions * radius1[:, None]
        mid = start1 + directions * half_lengths[:, None]

        # Vectorized orthonormal frame (v1, v2, direction) per bond.
        use_z = np.abs(directions[:, 2]) < 0.999
        ref = np.where(
            use_z[:, None],
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        v1 = np.cross(directions, ref)
        v1_norm = np.linalg.norm(v1, axis=1, keepdims=True)
        v1 = v1 / np.where(v1_norm > 1e-12, v1_norm, 1.0)
        v2 = np.cross(directions, v1)
        v2_norm = np.linalg.norm(v2, axis=1, keepdims=True)
        v2 = v2 / np.where(v2_norm > 1e-12, v2_norm, 1.0)

        base_vertices = np.asarray(self.cylinder_meshdata.get_vertices(), dtype=np.float32)
        base_faces = np.asarray(self.cylinder_meshdata.get_faces(), dtype=np.uint32)
        base_normals = np.asarray(self.cylinder_meshdata.get_vertex_normals(), dtype=np.float32)
        base_vertex_count = int(base_vertices.shape[0])
        bond_count = int(directions.shape[0])

        basis_rot = np.stack((v1, v2, directions), axis=1).astype(np.float32, copy=False)
        basis_scaled = basis_rot.copy()
        basis_scaled[:, 2, :] *= half_lengths[:, None]

        local_cyl = np.matmul(base_vertices, basis_scaled)
        verts1 = local_cyl + start1[:, None, :]
        verts2 = local_cyl + mid[:, None, :]
        vertices = np.concatenate((verts1, verts2), axis=0).reshape(-1, 3)

        cyl_normals = np.matmul(base_normals, basis_rot)
        normals = np.concatenate((cyl_normals, cyl_normals), axis=0).reshape(-1, 3)

        offsets = np.arange(2 * bond_count, dtype=np.uint32) * base_vertex_count
        faces = (base_faces[None, :, :] + offsets[:, None, None]).reshape(-1, 3)
        colors = np.repeat(np.concatenate((color1, color2), axis=0), base_vertex_count, axis=0)

        self._bond_meshdata = _ReusableSphereMeshData(
            vertices=vertices,
            faces=faces,
            vertex_colors=colors,
            vertex_normals=normals,
        )
        if self._bond_mesh is None:
            self._bond_mesh = Mesh(
                meshdata=self._bond_meshdata,
                parent=self.view.scene,
            )
            self._bond_shading_filter = ShadingFilter(
                shading="smooth",
                ambient_light=(1, 1, 1, 0.5),
            )
            self._bond_shading_filter.light_dir = self.shading_filter.light_dir
            self._bond_mesh.attach(self._bond_shading_filter)
        else:
            self._bond_mesh.set_data(meshdata=self._bond_meshdata)
        self.bond_items = [self._bond_mesh]

    def show_elem(self, structure):
        """Render atom spheres for the current structure and mark problematic bonds.
        
        Parameters
        ----------
        structure : Any
            Structure instance providing ``numbers`` and ``positions`` arrays.
        """
        self.atom_items = []

        sphere_vertices=self.sphere_meshdata.get_vertices()
        sphere_vertices_size=sphere_vertices.shape[0]
        sphere_faces=self.sphere_meshdata.get_faces()

        numbers = np.asarray(structure.numbers)
        positions = np.asarray(structure.positions, dtype=np.float32)
        signature = (tuple(int(n) for n in numbers.tolist()), float(self.scale_factor), sphere_vertices_size)

        signature_changed = self._atom_signature != signature
        if signature_changed:
            style_indices = np.asarray(numbers, dtype=np.intp)
            style_indices = np.where(
                (style_indices >= 0)
                & (style_indices <= _MAX_TABLE_ATOMIC_NUMBER),
                style_indices,
                0,
            )
            sizes = _ATOM_RADIUS_LOOKUP[style_indices] * self.scale_factor
            colors_by_atom = _ATOM_COLOR_LOOKUP[style_indices]
            offsets = np.arange(numbers.size, dtype=np.int32) * sphere_vertices_size
            self._atom_template_vertices = (
                np.asarray(sphere_vertices, dtype=np.float32)[None, :, :] * sizes[:, None, None]
            )
            self._atom_faces = (sphere_faces[None, :, :] + offsets[:, None, None]).reshape(-1, 3)
            self._atom_colors = np.repeat(colors_by_atom, sphere_vertices_size, axis=0)
            self._atom_sizes = sizes
            self._atom_colors_by_atom = colors_by_atom
            self._atom_signature = signature

        if numbers.size == 0:
            if self._atom_mesh is not None:
                self._atom_mesh.parent = None
                self._atom_mesh = None
            self._atom_meshdata = None
            self.highlight_atoms((), replace=True)
            return

        vertices = (self._atom_template_vertices + positions[:, None, :]).reshape(-1, 3)
        if signature_changed or self._atom_meshdata is None:
            sphere_normals = np.asarray(
                self.sphere_meshdata.get_vertex_normals(), dtype=np.float32
            )
            vertex_normals = np.tile(sphere_normals, (numbers.size, 1))
            self._atom_meshdata = _ReusableSphereMeshData(
                vertices=vertices,
                faces=self._atom_faces,
                vertex_colors=self._atom_colors,
                vertex_normals=vertex_normals,
            )
        else:
            self._atom_meshdata.set_vertices(vertices, reset_normals=False)

        if self._atom_mesh is None:
            self._atom_mesh = Mesh(
                meshdata=self._atom_meshdata,
                parent=self.view.scene
            )
            self._atom_mesh.attach(self.shading_filter)
        else:
            self._atom_mesh.set_data(meshdata=self._atom_meshdata)

        for idx, (p, color, size) in enumerate(
            zip(positions, self._atom_colors_by_atom, self._atom_sizes)
        ):
            self.atom_items.append({
                'mesh': self._atom_mesh,
                'position': p,
                'original_color': color,
                'size': size,
                'halo': None,
                'vertex_range': idx * sphere_vertices_size
            })

        # Highlight bad bonds in one batched mesh update.
        radius_coefficient = Config.getfloat("widget", "radius_coefficient", 0.7)

        bond_pairs = structure.get_bad_bond_pairs(
            radius_coefficient,
            max_atoms=AUTO_BAD_BOND_HIGHLIGHT_MAX_ATOMS,
        )
        highlighted = [
            atom_idx
            for pair in bond_pairs
            for atom_idx in (pair[0], pair[1])
        ]
        self.highlight_atoms(highlighted, replace=True)

    def _clear_arrow_visuals(self):
        """Remove any existing arrow visuals from the scene.
        """
        if self._arrow_mesh is not None:
            self._arrow_mesh.parent = None
            self._arrow_mesh = None
        self._arrow_meshdata = None
        self._arrow_shading_filter = None
        self.arrow_items = []
        if self.arrow_colorbar:
            self.arrow_colorbar.parent = None
            # self.arrow_colorbar._colorbar.parent = None
            # self.grid.remove_widget(self.arrow_colorbar)
            self.arrow_colorbar = None
        self._arrow_colorbar_signature = None

    def _ensure_arrow_template(self):
        """Precompute base shaft/head arrow geometry and normals once."""
        if self._arrow_base_xy is not None:
            return
        cyl = create_cylinder(1, 16, radius=[0.05, 0.05], length=_ARROW_SHAFT_FRACTION)
        cone = create_cone(16, radius=0.1, length=_ARROW_HEAD_FRACTION)
        cyl_verts = np.asarray(cyl.get_vertices(), dtype=np.float32)
        cone_verts = np.asarray(cone.get_vertices(), dtype=np.float32)
        cyl_normals = np.asarray(cyl.get_vertex_normals(), dtype=np.float32)
        cone_normals = np.asarray(cone.get_vertex_normals(), dtype=np.float32)

        self._arrow_base_xy = np.vstack((cyl_verts[:, :2], cone_verts[:, :2])).astype(
            np.float32, copy=False
        )
        self._arrow_shaft_z_norm = (cyl_verts[:, 2] / np.float32(_ARROW_SHAFT_FRACTION)).astype(
            np.float32, copy=False
        )
        self._arrow_head_z_norm = (cone_verts[:, 2] / np.float32(_ARROW_HEAD_FRACTION)).astype(
            np.float32, copy=False
        )
        self._arrow_base_normals = np.vstack((cyl_normals, cone_normals)).astype(
            np.float32, copy=False
        )
        self._arrow_base_faces = np.vstack(
            (
                np.asarray(cyl.get_faces(), dtype=np.uint32),
                np.asarray(cone.get_faces(), dtype=np.uint32) + np.uint32(cyl_verts.shape[0]),
            )
        )
        self._arrow_base_vertex_count = int(self._arrow_base_xy.shape[0])

    def show_arrow(self, prop_name="spin", scale=1.0, cmap="viridis", label: str | None = None):
        """Render directional arrows that indicate per-atom vector data.
        
        Parameters
        ----------
        prop_name : str, optional
            Atomic property key containing per-atom 3D vectors.
        scale : float, optional
            Multiplicative scale applied to vector lengths.
        cmap : str, optional
            VisPy colormap name mapped from vector magnitudes.
        label : str or None, optional
            Colorbar label override.
        """
        self.arrow_config = {"prop_name": prop_name, "scale": scale, "cmap": cmap, "label": label}
        if self.structure is None:
            self._clear_arrow_visuals()
            return
        if prop_name not in self.structure.atomic_properties:
            self._clear_arrow_visuals()
            return
        vectors = np.asarray(self.structure.atomic_properties[prop_name], dtype=np.float64)
        positions = np.asarray(self.structure.positions, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != 3 or vectors.shape[0] != positions.shape[0]:
            self._clear_arrow_visuals()
            return
        vectors = vectors * float(scale)

        mags = np.linalg.norm(vectors, axis=1)
        finite_mags = mags[np.isfinite(mags)]
        max_mag = float(finite_mags.max()) if finite_mags.size and np.any(finite_mags) else 1.0
        min_mag = float(finite_mags.min()) if finite_mags.size and np.any(finite_mags) else 0.0

        valid = np.isfinite(mags) & (mags > 1e-12) & np.all(np.isfinite(positions), axis=1)
        if not np.any(valid):
            self._clear_arrow_visuals()
            return

        cmap_obj = get_colormap(cmap)
        safe_mags = np.where(np.isfinite(mags), mags, 0.0)
        color_values = np.asarray(
            cmap_obj.map(safe_mags / max_mag if max_mag > 0 else safe_mags),
            dtype=np.float32,
        )

        self._ensure_arrow_template()
        base_xy = self._arrow_base_xy
        shaft_z_norm = self._arrow_shaft_z_norm
        head_z_norm = self._arrow_head_z_norm
        base_normals = self._arrow_base_normals
        base_faces = self._arrow_base_faces
        base_vertex_count = self._arrow_base_vertex_count

        valid_positions = positions[valid]
        valid_vectors = vectors[valid]
        valid_mags = mags[valid]
        valid_colors = color_values[valid]

        if self._atom_sizes is not None and len(self._atom_sizes) == positions.shape[0]:
            atom_radii = np.asarray(self._atom_sizes, dtype=np.float64)[valid]
        else:
            atom_radii = np.array(
                [self.atom_items[i]['size'] for i in np.flatnonzero(valid)],
                dtype=np.float64,
            )

        lengths = valid_mags + atom_radii
        directions = valid_vectors / valid_mags[:, None]
        radial_scale, shaft_length, head_length = _arrow_scale_parameters(lengths)

        radial_f32 = radial_scale.astype(np.float32)
        shaft_f32 = shaft_length.astype(np.float32)
        head_f32 = head_length.astype(np.float32)

        scaled_xy = radial_f32[:, None, None] * base_xy[None, :, :]
        scaled_z_shaft = shaft_f32[:, None] * shaft_z_norm[None, :]
        scaled_z_head = shaft_f32[:, None] + head_f32[:, None] * head_z_norm[None, :]
        scaled_z = np.concatenate((scaled_z_shaft, scaled_z_head), axis=1)
        local_verts = np.concatenate((scaled_xy, scaled_z[:, :, None]), axis=2)

        rot_t = _arrow_rotations_from_z(directions).swapaxes(1, 2).astype(np.float32, copy=False)
        vertices = (np.matmul(local_verts, rot_t) + valid_positions[:, None, :]).reshape(-1, 3)
        normals = np.matmul(base_normals, rot_t).reshape(-1, 3)

        arrow_count = int(valid_positions.shape[0])
        offsets = np.arange(arrow_count, dtype=np.uint32) * base_vertex_count
        faces = (base_faces[None, :, :] + offsets[:, None, None]).reshape(-1, 3)
        colors = np.repeat(valid_colors, base_vertex_count, axis=0)

        self._arrow_meshdata = _ReusableSphereMeshData(
            vertices=vertices,
            faces=faces,
            vertex_colors=colors,
            vertex_normals=normals,
        )
        if self._arrow_mesh is None:
            self._arrow_mesh = Mesh(
                meshdata=self._arrow_meshdata,
                parent=self.view.scene,
            )
            self._arrow_mesh.set_gl_state(depth_test=True, cull_face=False)
            self._arrow_shading_filter = ShadingFilter(
                shading="smooth",
                ambient_light=(1, 1, 1, 0.5),
            )
            self._arrow_shading_filter.light_dir = self.shading_filter.light_dir
            self._arrow_mesh.attach(self._arrow_shading_filter)
            self.arrow_items = [self._arrow_mesh]
        else:
            self._arrow_mesh.set_data(meshdata=self._arrow_meshdata)

        signature = (cmap, label or prop_name)
        clim = (round(float(min_mag), 2), round(float(max_mag), 2))
        if self.arrow_colorbar is None or self._arrow_colorbar_signature != signature:
            if self.arrow_colorbar is not None:
                self.arrow_colorbar.parent = None
            self.arrow_colorbar = scene.ColorBar(
                cmap=cmap_obj,
                orientation='right',
                pos=(self.size[0] - 50, self.size[1] - 150),
                size=(200, 10),
                label=label or prop_name,
                clim=clim,
                parent=self.scene,
            )
            self._arrow_colorbar_signature = signature
        else:
            self.arrow_colorbar.clim = clim

    def clear_arrow(self):
        """Remove arrow visuals and associated colourbars from the scene.
        """
        self._clear_arrow_visuals()
        self.arrow_config = None

    def _clear_highlight_halos(self):
        """Remove the batched highlight halo mesh from the scene."""
        if self._highlight_halo_mesh is not None:
            self._highlight_halo_mesh.parent = None
            self._highlight_halo_mesh = None
        self._highlight_halo_meshdata = None
        self._highlight_halo_shading_filter = None

    def _rebuild_highlight_halos(self):
        """Rebuild the single batched highlight halo mesh for all highlighted atoms."""
        valid_indices = sorted(
            idx for idx in self._highlighted_atoms if 0 <= idx < len(self.atom_items)
        )
        self._highlighted_atoms = set(valid_indices)
        if not valid_indices:
            self._clear_highlight_halos()
            for atom in self.atom_items:
                atom['halo'] = None
            return

        indices_arr = np.asarray(valid_indices, dtype=np.intp)
        halo_positions = np.array(
            [self.atom_items[i]['position'] for i in valid_indices],
            dtype=np.float32,
        )
        if self._atom_sizes is not None and len(self._atom_sizes) == len(self.atom_items):
            halo_sizes = np.asarray(self._atom_sizes, dtype=np.float32)[indices_arr] * np.float32(1.2)
        else:
            halo_sizes = np.array(
                [float(self.atom_items[i]['size']) * 1.2 for i in valid_indices],
                dtype=np.float32,
            )

        sphere_verts = np.asarray(self.sphere_meshdata.get_vertices(), dtype=np.float32)
        sphere_faces = np.asarray(self.sphere_meshdata.get_faces(), dtype=np.uint32)
        sphere_normals = np.asarray(self.sphere_meshdata.get_vertex_normals(), dtype=np.float32)
        sphere_vertex_count = int(sphere_verts.shape[0])

        vertices = (
            sphere_verts[None, :, :] * halo_sizes[:, None, None] + halo_positions[:, None, :]
        ).reshape(-1, 3)
        offsets = np.arange(indices_arr.size, dtype=np.uint32) * sphere_vertex_count
        faces = (sphere_faces[None, :, :] + offsets[:, None, None]).reshape(-1, 3)
        vertex_normals = np.tile(sphere_normals, (indices_arr.size, 1))
        vertex_colors = np.broadcast_to(
            _HIGHLIGHT_HALO_COLOR,
            (vertices.shape[0], 4),
        ).copy()

        self._highlight_halo_meshdata = _ReusableSphereMeshData(
            vertices=vertices,
            faces=faces,
            vertex_colors=vertex_colors,
            vertex_normals=vertex_normals,
        )
        if self._highlight_halo_mesh is None:
            self._highlight_halo_mesh = Mesh(
                meshdata=self._highlight_halo_meshdata,
                parent=self.view.scene,
            )
            self._highlight_halo_shading_filter = ShadingFilter(
                shading="smooth",
                ambient_light=(1, 1, 1, 0.5),
            )
            self._highlight_halo_shading_filter.light_dir = self.shading_filter.light_dir
            self._highlight_halo_mesh.attach(self._highlight_halo_shading_filter)
        else:
            self._highlight_halo_mesh.set_data(meshdata=self._highlight_halo_meshdata)

        highlighted_set = self._highlighted_atoms
        for idx, atom in enumerate(self.atom_items):
            atom['halo'] = self._highlight_halo_mesh if idx in highlighted_set else None

    def highlight_atoms(self, atom_indices, *, replace: bool = False):
        """Highlight multiple atoms in a single batched mesh update."""
        had_halos = bool(self._highlighted_atoms) or self._highlight_halo_mesh is not None
        valid = {
            int(idx)
            for idx in (atom_indices or ())
            if 0 <= int(idx) < len(self.atom_items)
        }
        if replace:
            self._highlighted_atoms = valid
        else:
            self._highlighted_atoms.update(valid)
        self._rebuild_highlight_halos()
        if had_halos or self._highlighted_atoms:
            self.update()

    def highlight_atom(self, atom_index):
        """Emphasise an atom by adding it to the batched highlight halo mesh.
        
        Parameters
        ----------
        atom_index : int
            Index of the atom to highlight.
        """
        if 0 <= atom_index < len(self.atom_items):
            self._highlighted_atoms.add(int(atom_index))
            self._rebuild_highlight_halos()
            self.update()

    def reset_atom(self, atom_index):
        """Remove the highlight halo for the specified atom.
        
        Parameters
        ----------
        atom_index : int
            Index of the atom whose highlight should be cleared.
        """
        if 0 <= atom_index < len(self.atom_items):
            self._highlighted_atoms.discard(int(atom_index))
            self._rebuild_highlight_halos()
            self.update()


    def show_structure(self, structure:Structure):
        """Render lattice, atoms, bonds, and optional arrows for the provided structure.
        
        Parameters
        ----------
        structure : Any
            Structure object with ``cell`` and ``positions`` attributes.
        """
        self._atom_hover.clear()
        if structure is not self.structure:
            clear_center = getattr(self.view.camera, "clear_rotation_center", None)
            if clear_center is not None:
                clear_center()
        self.structure = structure
        self.apply_style_from_config(redraw_lattice=False)


        if self.auto_view or not self._has_fitted_structure:
            center, distance, elevation, azimuth = structure_view_state(structure)
            self.view.camera.set_state({
                'center': tuple(center),
                'elevation': elevation,
                'azimuth': azimuth,

            })
            self.view.camera.distance=distance
            self._has_fitted_structure = True

        self.show_lattice(structure)
        self.show_elem(structure)
        self.show_bond(structure)
        cfg = self.arrow_config
        if cfg and cfg.get("prop_name") in structure.atomic_properties:
            self.show_arrow(cfg["prop_name"], cfg["scale"], cfg["cmap"], cfg.get("label"))
        else:
            self._clear_arrow_visuals()
        if self.auto_view or not self._lighting_initialized:
            self.update_lighting()
            self._lighting_initialized = True
        self._refresh_rotation_center_marker()


    def on_mouse_move(self, event):
        """Update informative text when the mouse moves across the canvas.
        
        Parameters
        ----------
        event : vispy.app.MouseEvent
            Mouse move event.
        """
        if event.is_dragging:
            self.update_lighting()
if __name__ == '__main__':
    from PySide6.QtWidgets import QApplication
    from NepTrainKit.core.structure import Structure
    app = QApplication([])
    view = StructurePlotWidget()
    # view.set_show_bonds(True)
    view.set_projection(True)
    view.show()
    import time
    start = time.time()
    atoms = Structure.read_xyz(r"D:\Desktop\benchmark\lammps-test\gpu\model.xyz")
    view.show_structure(atoms)
    print(time.time() - start)
    QApplication.instance().exec_()
