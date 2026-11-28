import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _eval_config_with_asymmetric_hw(
    config_rel_path: str,
    tpv_h: int,
    tpv_w: int,
    tpv_z: int,
    scale_h: int,
    scale_w: int,
    scale_z: int,
):
    src = (REPO_ROOT / config_rel_path).read_text(encoding='utf-8')
    overrides = {
        'tpv_h_': tpv_h,
        'tpv_w_': tpv_w,
        'tpv_z_': tpv_z,
        'scale_h': scale_h,
        'scale_w': scale_w,
        'scale_z': scale_z,
    }
    patched_lines = []
    for line in src.splitlines():
        stripped = line.strip()
        replaced = False
        for var, val in overrides.items():
            if stripped.startswith(f'{var} ='):
                patched_lines.append(f'{var} = {val}')
                replaced = True
                break
        if not replaced:
            patched_lines.append(line)
    ns = {}
    exec('\n'.join(patched_lines), ns)
    return ns


def _extract_aggregator_vox_dims(aggregator_rel_path: str):
    """Extract (dim_x, dim_y, dim_z) reshape args in TPVAggregator.forward."""
    tree = ast.parse((REPO_ROOT / aggregator_rel_path).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == 'logits_vox':
                    call = node.value
                    if isinstance(call, ast.Call) and isinstance(
                        call.func, ast.Attribute
                    ):
                        if call.func.attr == 'reshape':
                            return [ast.unparse(arg) for arg in call.args[2:]]
    raise AssertionError(f'logits_vox reshape not found in {aggregator_rel_path}')


def _extract_point_normalizers(aggregator_rel_path: str):
    """Extract denominators used to normalize points[..., 0..2]."""
    tree = ast.parse((REPO_ROOT / aggregator_rel_path).read_text(encoding='utf-8'))
    normalizers = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Subscript) and isinstance(
                target.slice, ast.Tuple
            ):
                elts = target.slice.elts
                if (
                    len(elts) == 2
                    and isinstance(elts[1], ast.Constant)
                    and elts[1].value in (0, 1, 2)
                ):
                    src = ast.unparse(node.value)
                    if 'self.tpv_' in src:
                        normalizers[elts[1].value] = src
    return normalizers


class TestGridSizeHWOrder(unittest.TestCase):
    CONFIG_PATHS = (
        'config/tpv04_occupancy.py',
        'config/tpv_lidarseg.py',
        'config/tpv_lidarseg_dim64.py',
        'config/tpv_lidarseg_dim96.py',
    )

    AGGREGATOR_PATHS = (
        'tpvformer04/tpv_aggregator.py',
        'tpvformer10/tpv_aggregator.py',
    )

    def test_configs_match_aggregator_whz_order(self):
        tpv_h, tpv_w, tpv_z = 6, 10, 4
        scale_h, scale_w, scale_z = 2, 1, 2
        expected_grid = [tpv_w * scale_w, tpv_h * scale_h, tpv_z * scale_z]

        for agg_path in self.AGGREGATOR_PATHS:
            dims = _extract_aggregator_vox_dims(agg_path)
            self.assertEqual(
                dims,
                [
                    'self.scale_w * self.tpv_w',
                    'self.scale_h * self.tpv_h',
                    'self.scale_z * self.tpv_z',
                ],
                msg=f'Unexpected voxel reshape order in {agg_path}',
            )
            normalizers = _extract_point_normalizers(agg_path)
            self.assertIn('self.tpv_w * self.scale_w', normalizers[0])
            self.assertIn('self.tpv_h * self.scale_h', normalizers[1])
            self.assertIn('self.tpv_z * self.scale_z', normalizers[2])

        for cfg_path in self.CONFIG_PATHS:
            with self.subTest(config=cfg_path):
                cfg = _eval_config_with_asymmetric_hw(
                    cfg_path, tpv_h, tpv_w, tpv_z, scale_h, scale_w, scale_z
                )
                self.assertEqual(
                    cfg['grid_size'],
                    expected_grid,
                    msg=f'{cfg_path} grid_size does not match (W, H, Z) voxel order',
                )

    def test_default_configs_preserve_nominal_grid_size(self):
        expected_defaults = {
            'config/tpv04_occupancy.py': [100, 100, 8],
            'config/tpv_lidarseg.py': [200, 200, 16],
            'config/tpv_lidarseg_dim64.py': [200, 200, 16],
            'config/tpv_lidarseg_dim96.py': [150, 150, 16],
        }
        for cfg_path, expected in expected_defaults.items():
            with self.subTest(config=cfg_path):
                ns = {}
                exec((REPO_ROOT / cfg_path).read_text(encoding='utf-8'), ns)
                self.assertEqual(ns['grid_size'], expected)


if __name__ == '__main__':
    unittest.main()
