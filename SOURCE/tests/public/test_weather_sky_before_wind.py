"""A windy day still shows its sky: "Clear and Windy" is a clear day, not a wind icon."""

from __future__ import annotations

import unittest

from utils.weather_normalization import classify_condition


class WeatherSkyBeforeWindTests(unittest.TestCase):
    def test_the_sky_wins_over_the_wind(self):
        expected = {
            "Clear and Windy": "clear",
            "Sunny and Windy": "clear",
            "Mostly Sunny then Windy": "clear",
            "Partly Cloudy and Windy": "partly_cloudy",
            "Mostly Cloudy and Windy": "cloudy",
            "Rain and Windy": "rain",
            "Windy": "wind",
            "Strong winds": "wind",
        }
        for condition, code in expected.items():
            with self.subTest(condition=condition):
                self.assertEqual(classify_condition(condition, None)["condition_code"], code)


if __name__ == "__main__":
    unittest.main()
