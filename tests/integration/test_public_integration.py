import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pyvista as pv

from mesher import Mesh2D
from mesher.mesh2d.circular import extend_circular_mesh, imprint_circle
from mesher.mesh2d.circular.extend import (
    extend_circular_mesh as extend_circular_mesh_implementation,
)
from mesher.mesh2d.circular.imprint import (
    imprint_circle as imprint_circle_implementation,
)
from mesher.mesh2d.circular.imprint_v2 import imprint_circle as imprint_circle_v2
from mesher.mesh2d.circular.imprint_v2.mesher import (
    imprint_circle as imprint_circle_v2_implementation,
)
from mesher.mesh2d.generators import generate_rectilinear_mesh
from mesher.mesh2d.visualization import build_faces, view_mesh


class PublicIntegrationTests(unittest.TestCase):
    def test_public_api_imports_resolve_from_domain_namespaces(self):
        self.assertEqual(Mesh2D.__module__, "mesher.mesh2d.model")
        self.assertEqual(
            generate_rectilinear_mesh.__module__,
            "mesher.mesh2d.generators.rectilinear",
        )
        self.assertIs(imprint_circle, imprint_circle_implementation)
        self.assertIs(imprint_circle_v2, imprint_circle_v2_implementation)
        self.assertIs(
            extend_circular_mesh,
            extend_circular_mesh_implementation,
        )

    def test_checkerboard_returns_mesh_with_counter_clockwise_elements(self):
        mesh = generate_rectilinear_mesh(
            target_edge_size=0.5,
            x_coordinates=[0.0, 1.0, 2.0],
            y_coordinates=[0.0, 1.0, 2.0],
        )

        self.assertIsInstance(mesh, Mesh2D)
        self.assertEqual(mesh.nodes.dtype, np.dtype(np.float64))
        points = mesh.nodes[mesh.elements, :2]
        first_edges = points[:, 1] - points[:, 0]
        second_edges = points[:, 3] - points[:, 0]
        signed_corner_areas = (
            first_edges[:, 0] * second_edges[:, 1]
            - first_edges[:, 1] * second_edges[:, 0]
        )
        self.assertGreater(mesh.elements.shape[0], 0)
        self.assertTrue(np.all(signed_corner_areas > 0.0))

    def test_build_faces_handles_mesh_with_triangles_and_quads(self):
        mesh = Mesh2D(
            nodes=[[0, 0], [1, 0], [0, 1], [2, 0], [3, 0], [3, 1], [2, 1]],
            elements=np.array(
                [[0, 1, 2, 2], [3, 4, 5, 6]],
                dtype=np.int32,
            ),
        )

        faces = build_faces(mesh)

        np.testing.assert_array_equal(
            faces,
            np.array([3, 0, 1, 2, 4, 3, 4, 5, 6]),
        )

    def test_build_faces_supports_empty_mesh(self):
        mesh = Mesh2D(
            nodes=np.empty((0, 3), dtype=np.float64),
            elements=np.empty((0, 4), dtype=np.int32),
        )

        faces = build_faces(mesh)

        self.assertEqual(faces.ndim, 1)
        self.assertEqual(faces.size, 0)

    def test_legacy_checkerboard_tuple_unpacking_is_removed(self):
        mesh = generate_rectilinear_mesh(0.5, [0.0, 1.0], [0.0, 1.0])

        with self.assertRaises(TypeError):
            _nodes, _elements = mesh

    def test_legacy_build_faces_array_api_is_removed(self):
        elements = np.array([[0, 1, 2, 2]], dtype=np.int64)

        with self.assertRaises((TypeError, AttributeError)):
            build_faces(elements)

    def test_legacy_two_argument_view_mesh_api_is_removed(self):
        nodes = np.zeros((3, 3), dtype=np.float64)
        elements = np.array([[0, 1, 2, 2]], dtype=np.int64)

        with self.assertRaises(TypeError):
            view_mesh(nodes, elements)

    def test_view_mesh_highlights_requested_elements_in_red(self):
        mesh = Mesh2D(
            nodes=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [2.0, 1.0, 0.0],
                ]
            ),
            elements=np.array(
                [[0, 1, 2, 3], [1, 4, 5, 2]],
                dtype=np.int64,
            ),
        )
        plotter = MagicMock()

        with patch(
            "mesher.mesh2d.visualization.pyvista.pv.Plotter",
            return_value=plotter,
        ):
            view_mesh(mesh, element_indices=[1])

        displayed_mesh = plotter.add_mesh.call_args.args[0]
        np.testing.assert_array_equal(
            displayed_mesh.cell_data["face_colors"],
            np.array([[173, 216, 230], [255, 0, 0]], dtype=np.uint8),
        )
        self.assertEqual(plotter.add_mesh.call_args.kwargs["scalars"], "face_colors")
        self.assertTrue(plotter.add_mesh.call_args.kwargs["rgb"])
        plotter.add_points.assert_not_called()

    def test_view_mesh_colors_die_faces_and_prioritizes_red_highlights(self):
        mesh = Mesh2D(
            nodes=np.array([[x, y, 0.] for x in range(5) for y in (0, 3)]),
            elements=np.array([[0, 2, 1, 1], [2, 4, 5, 3],
                               [4, 6, 7, 5], [6, 8, 9, 7]]),
        )
        # The triangle's three vertices average to y=1, on the first die.
        boxes = [(0, 0, 1, 1), (2, 0, 4, 3)]
        with patch("mesher.mesh2d.visualization.pyvista.pv.Plotter") as plotter:
            view_mesh(mesh, element_indices=[3], die_boxes=boxes)

        displayed_mesh = plotter.return_value.add_mesh.call_args.args[0]
        np.testing.assert_array_equal(
            displayed_mesh.cell_data["face_colors"],
            [[255, 255, 0], [173, 216, 230], [255, 255, 0], [255, 0, 0]],
        )

    def test_view_mesh_highlights_requested_nodes_in_yellow(self):
        mesh = Mesh2D(
            nodes=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ]
            ),
            elements=np.array([[0, 1, 2, 3]], dtype=np.int64),
        )
        plotter = MagicMock()

        with patch(
            "mesher.mesh2d.visualization.pyvista.pv.Plotter",
            return_value=plotter,
        ):
            view_mesh(mesh, node_indices=[0, 2])

        highlighted_nodes = plotter.add_points.call_args.args[0]
        np.testing.assert_array_equal(highlighted_nodes, mesh.nodes[[0, 2]])
        self.assertEqual(plotter.add_points.call_args.kwargs["color"], "yellow")
        self.assertEqual(plotter.add_points.call_args.kwargs["point_size"], 12)
        self.assertTrue(
            plotter.add_points.call_args.kwargs["render_points_as_spheres"]
        )

    def test_view_mesh_can_highlight_nodes_without_elements(self):
        mesh = Mesh2D(
            nodes=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                ]
            ),
            elements=np.empty((0, 4), dtype=np.int64),
        )
        plotter = MagicMock()

        with patch(
            "mesher.mesh2d.visualization.pyvista.pv.Plotter",
            return_value=plotter,
        ):
            view_mesh(mesh, node_indices=[1])

        plotter.add_mesh.assert_not_called()
        self.assertEqual(plotter.add_points.call_count, 2)
        np.testing.assert_array_equal(
            plotter.add_points.call_args_list[0].args[0], mesh.nodes
        )
        np.testing.assert_array_equal(
            plotter.add_points.call_args.args[0],
            mesh.nodes[[1]],
        )

    def test_view_mesh_shows_coordinates_and_signed_offsets_for_snapped_nodes(self):
        mesh = Mesh2D([[0, 0], [3, 4], [0, 4]], [[0, 1, 2, 2]])
        plotter = MagicMock()
        plotter.renderer.IsInViewport.return_value = True
        plotter.renderer.GetSize.return_value = (200, 200)
        plotter.renderer.GetOrigin.return_value = (0, 0)
        projection = plotter.camera.GetCompositeProjectionTransformMatrix
        projection.return_value = pv.vtkmatrix_from_array(np.diag([0.2, 0.2, 1, 1]))

        with patch("mesher.mesh2d.visualization.pyvista.pv.Plotter", return_value=plotter):
            view_mesh(mesh)

        annotation = plotter.add_text.return_value
        self.assertEqual(plotter.add_text.call_args.kwargs["position"], "lower_right")
        self.assertEqual(plotter.add_text.call_args.args[0], "Click near the first node")
        callbacks = dict(
            call.args for call in plotter.iren.style.add_observer.call_args_list
        )

        def mouse_event(event, position):
            plotter.iren.get_event_position.return_value = position
            callbacks[event](None, event)

        def click(position):
            mouse_event("LeftButtonPressEvent", position)
            mouse_event("LeftButtonReleaseEvent", position)

        click((113, 100))
        annotation.set_text.assert_not_called()
        click((112, 100))
        second_prompt = "Click the same node for coordinates or another node for offset"
        annotation.set_text.assert_called_with("lower_right", second_prompt)
        markers = plotter.add_points.call_args.args[0]
        np.testing.assert_array_equal(markers.points, mesh.nodes[[0, 0]])

        # Change the zoom and viewport between picks. The second node now
        # projects to (155, 145) and can still be picked from 12 pixels away.
        projection.return_value = pv.vtkmatrix_from_array(np.diag([0.1, 0.1, 1, 1]))
        plotter.renderer.GetSize.return_value = (220, 200)
        plotter.renderer.GetOrigin.return_value = (12, 5)
        click((167, 145))
        annotation.set_text.assert_called_with("lower_right", "Offset (dx, dy): (3, 4)")
        np.testing.assert_array_equal(markers.points, mesh.nodes[[0, 1]])

        click((70, 70))
        mouse_event("LeftButtonPressEvent", (122, 105))
        mouse_event("InteractionEvent", (142, 105))
        mouse_event("LeftButtonReleaseEvent", (122, 105))
        self.assertEqual(annotation.set_text.call_count, 2)
        np.testing.assert_array_equal(markers.points, mesh.nodes[[0, 1]])

        click((155, 145))
        annotation.set_text.assert_called_with("lower_right", second_prompt)
        click((158, 143))
        annotation.set_text.assert_called_with("lower_right", "Coordinates (x, y): (3, 4)")
        np.testing.assert_array_equal(markers.points, mesh.nodes[[1, 1]])

        click((155, 145))
        click((122, 105))
        annotation.set_text.assert_called_with("lower_right", "Offset (dx, dy): (-3, -4)")
        np.testing.assert_array_equal(markers.points, mesh.nodes[[1, 0]])
        plotter.add_points.assert_called_once()

    def test_view_mesh_supports_an_empty_mesh(self):
        mesh = Mesh2D(
            nodes=np.empty((0, 3), dtype=np.float64),
            elements=np.empty((0, 4), dtype=np.int64),
        )
        plotter = MagicMock()

        with patch(
            "mesher.mesh2d.visualization.pyvista.pv.Plotter",
            return_value=plotter,
        ):
            view_mesh(mesh)

        plotter.add_mesh.assert_not_called()
        plotter.add_points.assert_not_called()
        plotter.add_text.assert_not_called()
        plotter.show.assert_called_once_with()

    def test_view_mesh_draws_reference_circles_boxes_and_lines(self):
        mesh = Mesh2D(
            nodes=np.empty((0, 3), dtype=np.float64),
            elements=np.empty((0, 4), dtype=np.int64),
        )
        plotter = MagicMock()

        with patch(
            "mesher.mesh2d.visualization.pyvista.pv.Plotter",
            return_value=plotter,
        ):
            view_mesh(
                mesh,
                reference_circles=[1.0, 2.0, 0.5],
                reference_boxes=[[-1.0, -2.0], [3.0, 4.0]],
                reference_lines=[[-3.0, 1.0], [5.0, 2.0]],
            )

        reference_segments = plotter.add_lines.call_args.args[0]
        self.assertEqual(reference_segments.shape, (266, 3))
        np.testing.assert_array_equal(
            reference_segments[-2:],
            np.array([[-3.0, 1.0, 0.0], [5.0, 2.0, 0.0]]),
        )
        self.assertEqual(plotter.add_lines.call_args.kwargs["color"], "blue")
        self.assertEqual(plotter.add_lines.call_args.kwargs["width"], 4)
        self.assertFalse(plotter.add_lines.call_args.kwargs["connected"])

    def test_view_mesh_accepts_multiple_reference_shapes(self):
        mesh = Mesh2D(
            nodes=np.empty((0, 3), dtype=np.float64),
            elements=np.empty((0, 4), dtype=np.int64),
        )
        plotter = MagicMock()

        with patch(
            "mesher.mesh2d.visualization.pyvista.pv.Plotter",
            return_value=plotter,
        ):
            view_mesh(
                mesh,
                reference_circles=[[0.0, 0.0, 1.0], [2.0, 2.0, 0.5]],
                reference_boxes=[
                    [[0.0, 0.0], [1.0, 1.0]],
                    [[2.0, 2.0], [3.0, 3.0]],
                ],
                reference_lines=[
                    [[0.0, 0.0], [1.0, 1.0]],
                    [[1.0, 0.0], [0.0, 1.0]],
                ],
            )

        self.assertEqual(plotter.add_lines.call_args.args[0].shape, (532, 3))

    def test_view_mesh_validates_reference_geometry(self):
        mesh = Mesh2D(
            nodes=np.empty((0, 3), dtype=np.float64),
            elements=np.empty((0, 4), dtype=np.int64),
        )
        invalid_cases = (
            ({"reference_circles": [0.0, 0.0, 0.0]}, ValueError),
            ({"reference_circles": [0.0, 1.0]}, ValueError),
            ({"reference_boxes": [[1.0, 0.0], [0.0, 1.0]]}, ValueError),
            ({"reference_lines": [[0.0, 0.0], [np.inf, 1.0]]}, ValueError),
            ({"reference_lines": [["x", 0.0], [1.0, 1.0]]}, TypeError),
        )

        for kwargs, expected_error in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(expected_error):
                    view_mesh(mesh, **kwargs)

    def test_view_mesh_validates_node_indices(self):
        mesh = Mesh2D(
            nodes=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ]
            ),
            elements=np.array([[0, 1, 2, 2]], dtype=np.int64),
        )
        invalid_cases = (
            ([[0]], ValueError),
            ([0.5], TypeError),
            ([-1], IndexError),
            ([3], IndexError),
        )

        for node_indices, expected_error in invalid_cases:
            with self.subTest(node_indices=node_indices):
                with self.assertRaises(expected_error):
                    view_mesh(mesh, node_indices=node_indices)


if __name__ == "__main__":
    unittest.main()
