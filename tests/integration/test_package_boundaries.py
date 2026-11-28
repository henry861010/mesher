import importlib
import os
import subprocess
import sys
import unittest
from pathlib import Path

from mesher import ElementType2D, GeometryTolerance, GeometryToleranceError, Mesh2D, Mesh3D, MeshSet


class PackageBoundaryTests(unittest.TestCase):
    def test_root_exports_core_mesh_and_tolerance_types(self):
        import mesher

        self.assertEqual(
            set(mesher.__all__),
            {"ElementType2D", "Mesh2D", "Mesh3D", "MeshSet", "GeometryTolerance", "GeometryToleranceError"},
        )
        self.assertIs(mesher.Mesh2D, Mesh2D)
        self.assertIs(mesher.Mesh3D, Mesh3D)
        self.assertIs(mesher.MeshSet, MeshSet)
        self.assertIs(mesher.ElementType2D, ElementType2D)
        self.assertIs(mesher.GeometryTolerance, GeometryTolerance)
        self.assertIs(mesher.GeometryToleranceError, GeometryToleranceError)
        self.assertFalse(hasattr(mesher, "ElementType3D"))

        import mesher.mesh3d as mesh3d

        self.assertIs(mesh3d.MeshSet, MeshSet)
        self.assertFalse(hasattr(mesh3d, "ElementType3D"))

    def test_utils_import_under_parent_package(self):
        source_root = Path(__file__).resolve().parents[2] / "src"
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                (
                    "import sys\n"
                    "from types import ModuleType\n"
                    "host = ModuleType('_mesher_host')\n"
                    "host.__path__ = [sys.argv[1]]\n"
                    "sys.modules[host.__name__] = host\n"
                    "sys.modules['mesher'] = None\n"
                    "from _mesher_host.mesher.mesh2d.imprint_line import BoxPairSpec\n"
                    "from _mesher_host.mesher.utils import mm2_control_area\n"
                    "assert mm2_control_area.BoxPairSpec is BoxPairSpec\n"
                ),
                str(source_root),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_removed_top_level_domain_modules_are_not_shimmed(self):
        for module_name in (
            "mesher.circular",
            "mesher.generators",
            "mesher.quality",
            "mesher.visualization",
            "mesher.process_flow.pipeline",
            "mesher.process_flow.domain",
            "mesher.process_flow.circle_planning",
            "mesher.process_flow.translation.standard_v1",
            "mesher.process_flow.translation.parse_meshcontrol",
        ):
            with self.subTest(module_name=module_name):
                with self.assertRaises(ModuleNotFoundError):
                    importlib.import_module(module_name)

    def test_core_import_does_not_load_optional_dependencies(self):
        repository_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(repository_root / "src")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import mesher; "
                    "optional = {'matplotlib', 'pyvista', 'PySide6', "
                    "'process_flow_kernel', 'shapely'}; "
                    "print(','.join(sorted(optional.intersection(sys.modules))))"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_adapter_public_exports_include_full_and_layer_apis(self):
        from mesher.mesh2d import adapter
        from mesher.mesh2d.adapter import layer, unit

        expected = {
            "generate_layer_adaptive_mesh", "plan_quad_sections", "QuadLayerResult",
            "QuadSectionPlan", "PreparedLayerSource", "Seam", "Section",
            "QuadLayerError", "UnmeshableDirectQuadLayout",
        }
        self.assertEqual(set(adapter.__all__), expected | {
            "generate_full_adaptive_mesh", "FullAdaptiveMeshResult", "FrontChain",
        })
        self.assertEqual(set(layer.__all__), expected)
        for name in expected:
            with self.subTest(name=name):
                self.assertIs(getattr(adapter, name), getattr(layer, name))
        for name in ("build_unit_1_1_1_x", "build_unit_1_1_x_y", "build_unit_1_x_y_z"):
            with self.subTest(name=name):
                self.assertTrue(callable(getattr(unit, name)))

    def test_adapter_modules_import_without_optional_dependencies(self):
        repository_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(repository_root / "src")
        result = subprocess.run(
            [sys.executable, "-c", (
                "import importlib, pkgutil, sys; import mesher.mesh2d.adapter as adapter; "
                "[importlib.import_module(info.name) for info in "
                "pkgutil.walk_packages(adapter.__path__, adapter.__name__ + '.')]; "
                "optional = {'matplotlib', 'pyvista', 'PySide6', 'shapely', "
                "'process_flow_kernel'}; "
                "print(','.join(sorted(optional.intersection(sys.modules))))"
            )],
            check=False, capture_output=True, text=True, env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_mesh_control_contract_import_does_not_load_meshing_runtime(self):
        repository_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(repository_root / "src")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "from mesher.contracts.process_flow_2_5d import "
                    "validate_mesh_control; "
                    "runtime = {'matplotlib', 'pyvista', 'PySide6', "
                    "'process_flow_kernel', 'shapely'}; "
                    "print(','.join(sorted(runtime.intersection(sys.modules))))"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


    def test_control_methods_and_interfaces_import_without_meshing_runtime(self):
        repository_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(repository_root / "src")
        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; from mesher.meshcontrol import get_control_obj; "
                "from mesher.mesh2d.controls import XYRegionControl; "
                "from mesher.mesh3d.controls import ZControl, LayerInfo; "
                "from mesher.mesh25d import build_mesh, SymmetryMode; "
                "runtime = {'matplotlib', 'pyvista', 'PySide6', "
                "'process_flow_kernel', 'shapely', 'mesher.mesh25d.pipeline', "
                "'mesher.mesh3d.extrusion'}; "
                "print(','.join(sorted(runtime.intersection(sys.modules))))"
            )],
            check=False, capture_output=True, text=True, env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_dimension_algorithms_do_not_import_orchestration(self):
        repository_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(repository_root / "src")
        result = subprocess.run(
            [sys.executable, "-c", (
                "import sys; import mesher.mesh2d.circular; "
                "from mesher.mesh3d.extrusion import Dragger; "
                "print(','.join(sorted(name for name in sys.modules if "
                "name.startswith(('mesher.mesh25d', 'mesher.meshcontrol', "
                "'mesher.process_flow')))))"
            )],
            check=False, capture_output=True, text=True, env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
