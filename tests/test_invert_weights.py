import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from geodetic.invert import make_fault_from_insar1


class TrackWeightTests(unittest.TestCase):
    def test_track_weights_scale_each_track_green_function_and_data(self):
        slip_model = np.zeros((1, 13), dtype=np.float64)
        slip_model[0, [0, 2, 6, 7]] = [1, 1, 1000, 500]
        green = np.array([[1.0, 2.0]])
        data = np.array([3.0])
        solve_inputs = {}

        def fake_build_green_function(*args, **kwargs):
            return green.copy(), green.copy(), data.copy(), data.copy()

        def fake_solve(greens, bdata, *args, **kwargs):
            solve_inputs["greens"] = greens
            solve_inputs["bdata"] = bdata
            return SimpleNamespace(
                u=np.array([0.1, 0.2]),
                residual=np.zeros_like(bdata),
                exitflag=1,
                resnorm=0.0,
                name="test",
                success=True,
                message="",
            )

        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch(
                    "geodetic.invert.build_green_function",
                    side_effect=fake_build_green_function,
                ),
                patch(
                    "geodetic.invert.build_smooth_function",
                    return_value=(np.zeros((1, 2)), 1, None),
                ),
                patch(
                    "geodetic.invert.zero_slip_boundary",
                    return_value=(np.zeros((0, 2)), np.zeros(0)),
                ),
                patch("geodetic.invert.add_col_of", return_value=0),
                patch(
                    "geodetic.invert.bounds_new",
                    return_value=(np.full(2, -np.inf), np.full(2, np.inf)),
                ),
                patch("geodetic.invert.solve_bounded_lsq", side_effect=fake_solve),
                patch("geodetic.invert.plot_insar_model_resampled") as plot_fit,
            ):
                _, _, _, _, extras = make_fault_from_insar1(
                    slip_model,
                    None,
                    0,
                    ["A1", "D2", "A3"],
                    ["insar", "azo", "rng"],
                    track_weights=[2.0, 0.5, 1.5],
                    insar_ratio=1.0,
                    azi_ratio=1.0,
                    rng_ratio=0.25,
                    verbose=False,
                    plot_resampled_fits=True,
                    resampled_fit_dir=output_dir,
                )
            plot_names = [
                os.path.basename(call.kwargs["out_figure"])
                for call in plot_fit.call_args_list
            ]

        self.assertEqual(len(plot_names), 3)
        self.assertEqual(len(set(plot_names)), 3)
        self.assertTrue(plot_names[0].startswith("01_A1_insar_misfit_iter0"))
        self.assertTrue(plot_names[1].startswith("02_D2_azo_misfit_iter0"))
        self.assertTrue(plot_names[2].startswith("03_A3_rng_misfit_iter0"))
        np.testing.assert_allclose(
            extras["GrF"], [[2.0, 4.0], [0.5, 1.0], [0.375, 0.75]]
        )
        np.testing.assert_allclose(extras["Bdata"], [6.0, 1.5, 1.125])
        np.testing.assert_allclose(solve_inputs["bdata"][:3], [6.0, 1.5, 1.125])

    def test_invalid_track_weights_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "track_weights"):
            make_fault_from_insar1(
                np.zeros((1, 13)),
                None,
                0,
                ["A1"],
                ["insar"],
                track_weights=[float("nan")],
                verbose=False,
                plot_resampled_fits=False,
            )


if __name__ == "__main__":
    unittest.main()
