"""Pruebas de GeometrySpec y RegionSpec."""

import pytest
from eit_lib.geometry.spec import GeometrySpec, RegionSpec


class TestGeometrySpecValid:
    def test_rectangle(self):
        g = GeometrySpec(
            kind="rectangle",
            dims_m=(0.2, 0.1),
            mesh_size_m=0.01,
            thickness_m=0.05,
        )
        assert g.kind == "rectangle"
        assert g.regions == ()

    def test_circle(self):
        g = GeometrySpec(
            kind="circle",
            dims_m=(0.1,),
            mesh_size_m=0.005,
            thickness_m=0.01,
        )
        assert g.kind == "circle"

    def test_ellipse(self):
        g = GeometrySpec(
            kind="ellipse",
            dims_m=(0.15, 0.1),
            mesh_size_m=0.005,
            thickness_m=0.01,
        )
        assert g.kind == "ellipse"

    def test_external_mesh(self):
        g = GeometrySpec(
            kind="external_mesh",
            dims_m=(),
            mesh_size_m=0.01,
            thickness_m=0.05,
            mesh_file="mesh.msh",
        )
        assert g.mesh_file == "mesh.msh"

    def test_with_region(self):
        regions = (RegionSpec(id=1, kind="circle", center_m=(0.05, 0.0), size_m=(0.01, 0.01)),)
        g = GeometrySpec(
            kind="rectangle",
            dims_m=(0.2, 0.2),
            mesh_size_m=0.01,
            thickness_m=0.05,
            regions=regions,
        )
        assert len(g.regions) == 1


class TestRegionSpecValid:
    def test_circle_region(self):
        r = RegionSpec(id=1, kind="circle", center_m=(0.0, 0.0), size_m=(0.02, 0.02))
        assert r.kind == "circle"

    def test_rectangle_region(self):
        r = RegionSpec(id=2, kind="rectangle", center_m=(0.05, 0.0), size_m=(0.04, 0.02))
        assert r.kind == "rectangle"

    def test_ellipse_region(self):
        r = RegionSpec(id=3, kind="ellipse", center_m=(0.0, 0.05), size_m=(0.03, 0.02))
        assert r.kind == "ellipse"


class TestGeometrySpecInvalid:
    def test_unknown_kind(self):
        with pytest.raises(ValueError, match="kind"):
            GeometrySpec(kind="triangle", dims_m=(0.1,), mesh_size_m=0.01, thickness_m=0.01)

    def test_wrong_dims_rectangle(self):
        with pytest.raises(ValueError, match="2 dimensiones"):
            GeometrySpec(kind="rectangle", dims_m=(0.1,), mesh_size_m=0.01, thickness_m=0.01)

    def test_wrong_dims_circle(self):
        with pytest.raises(ValueError, match="1 dimensiones"):
            GeometrySpec(kind="circle", dims_m=(0.1, 0.2), mesh_size_m=0.01, thickness_m=0.01)

    def test_negative_dim(self):
        with pytest.raises(ValueError, match="dims_m\\[0\\]"):
            GeometrySpec(kind="rectangle", dims_m=(-0.1, 0.1), mesh_size_m=0.01, thickness_m=0.01)

    def test_zero_thickness(self):
        with pytest.raises(ValueError, match="thickness_m"):
            GeometrySpec(kind="rectangle", dims_m=(0.1, 0.1), mesh_size_m=0.01, thickness_m=0.0)

    def test_nan_mesh_size(self):
        with pytest.raises(ValueError, match="mesh_size_m"):
            GeometrySpec(
                kind="rectangle", dims_m=(0.1, 0.1), mesh_size_m=float("nan"), thickness_m=0.01
            )

    def test_inf_thickness(self):
        with pytest.raises(ValueError, match="thickness_m"):
            GeometrySpec(
                kind="rectangle", dims_m=(0.1, 0.1), mesh_size_m=0.01, thickness_m=float("inf")
            )

    def test_external_mesh_without_file(self):
        with pytest.raises(ValueError, match="mesh_file"):
            GeometrySpec(kind="external_mesh", dims_m=(), mesh_size_m=0.01, thickness_m=0.01)

    def test_duplicate_region_ids(self):
        regions = (
            RegionSpec(id=1, kind="circle", center_m=(0.0, 0.0), size_m=(0.01, 0.01)),
            RegionSpec(id=1, kind="circle", center_m=(0.05, 0.0), size_m=(0.01, 0.01)),
        )
        with pytest.raises(ValueError, match="duplicado"):
            GeometrySpec(
                kind="rectangle",
                dims_m=(0.2, 0.2),
                mesh_size_m=0.01,
                thickness_m=0.01,
                regions=regions,
            )

    def test_region_outside_rectangle(self):
        regions = (RegionSpec(id=1, kind="circle", center_m=(0.2, 0.0), size_m=(0.01, 0.01)),)
        with pytest.raises(ValueError, match="excede dominio"):
            GeometrySpec(
                kind="rectangle",
                dims_m=(0.1, 0.1),
                mesh_size_m=0.01,
                thickness_m=0.01,
                regions=regions,
            )


class TestRegionSpecInvalid:
    def test_unknown_kind(self):
        with pytest.raises(ValueError, match="kind"):
            RegionSpec(id=1, kind="triangle", center_m=(0.0, 0.0), size_m=(0.01, 0.01))

    def test_negative_size(self):
        with pytest.raises(ValueError, match="size_m"):
            RegionSpec(id=1, kind="circle", center_m=(0.0, 0.0), size_m=(-0.01, 0.01))

    def test_nan_center(self):
        with pytest.raises(ValueError, match="center_m"):
            RegionSpec(id=1, kind="circle", center_m=(float("nan"), 0.0), size_m=(0.01, 0.01))

    def test_bool_id(self):
        with pytest.raises(TypeError):
            RegionSpec(id=True, kind="circle", center_m=(0.0, 0.0), size_m=(0.01, 0.01))

    def test_circle_not_square(self):
        with pytest.raises(ValueError, match="circle"):
            RegionSpec(id=1, kind="circle", center_m=(0.0, 0.0), size_m=(0.01, 0.02))
