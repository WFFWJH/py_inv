import unittest
from unittest.mock import patch

import numpy as np

from geodetic.insar_data import make_insar_data


class FullGridDownsampleTests(unittest.TestCase):
    def test_downsample_receives_the_full_track_grid(self):
        x = np.array([10.0, 20.0])
        y = np.array([30.0, 40.0])
        grid = np.array([[1.0, 2.0], [3.0, 4.0]])
        downsampled = (
            np.array([15.0]),
            np.array([35.0]),
            np.array([2.0]),
            1,
            np.array([0.1]),
            np.array([10.0]),
            np.array([20.0]),
            np.array([30.0]),
            np.array([40.0]),
        )

        with (
            patch("geodetic.insar_data.read_grd", return_value=(x, y, grid)),
            patch("geodetic.insar_data.write_grd"),
            patch(
                "geodetic.insar_data.make_insar_downsample",
                return_value=downsampled,
            ) as downsample,
            patch(
                "geodetic.insar_data.make_look_downsample",
                side_effect=lambda _x, _y, _z, xo, yo, *_args: (
                    xo, yo, np.ones_like(xo),
                ),
            ),
            patch(
                "geodetic.insar_data.ll2xy",
                side_effect=lambda lon, lat, *_args: (
                    np.asarray(lon), np.asarray(lat),
                ),
            ),
            patch("geodetic.insar_data.plot_insar_sample"),
        ):
            make_insar_data(
                ["track"],
                [1],
                [8],
                [500],
                save_mat=False,
                save_plot=False,
            )

        np.testing.assert_array_equal(downsample.call_args.args[0], x)
        np.testing.assert_array_equal(downsample.call_args.args[1], y)
        np.testing.assert_array_equal(downsample.call_args.args[2], grid)


if __name__ == "__main__":
    unittest.main()
