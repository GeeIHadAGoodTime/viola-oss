"""A forecast says which place it is for, and an unknown place is not guessed at.

The place lookups are scripted; no request leaves the machine.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import backend.weather_fetch as weather_fetch
from intent.instant_commands.weather import WeatherHandlersMixin
from intent.tools import weather_tool


class _Cache:
    def __init__(self):
        self.values = {}

    def get_public(self, key):
        return self.values.get(key)

    def set_public(self, key, value, ttl_seconds=None):
        self.values[key] = value


class _Response:
    def __init__(self, status_code, data=None):
        self.status_code = status_code
        self._data = data

    def json(self):
        return self._data


def _wttr(area, region, country):
    named = {"areaName": [{"value": area}], "region": [{"value": region}], "country": [{"value": country}]}
    current = {"temp_F": "50", "temp_C": "10", "weatherDesc": [{"value": "Sunny"}]}
    return _Response(200, {"current_condition": [current], "nearest_area": [named], "weather": []})


class WeatherPlaceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cache = _Cache()
        self.requests: list[str] = []
        self.answers = {"nominatim": _Response(200, []), "wttr": _Response(500)}

        async def get(_client, url, **_kwargs):
            self.requests.append(url)
            return self.answers["nominatim" if "nominatim" in url else "wttr"]

        async def free_slot():
            return True

        async def nothing(*_args, **_kwargs):
            return None

        async def endpoint(_city):
            self.requests.append("endpoint")
            return None, "Weather service unavailable"

        self.enterContext(patch.object(weather_fetch, "get_api_cache", lambda: cache))
        self.enterContext(patch.object(weather_fetch, "_reserve_nominatim_request_slot", free_slot))
        self.enterContext(patch.object(weather_fetch, "_fetch_self_gfs", nothing))
        self.enterContext(patch.object(weather_fetch, "_fetch_nws", nothing))
        self.enterContext(patch.object(weather_fetch, "_fetch_airnow_air_quality", nothing))
        self.enterContext(patch.object(weather_fetch.httpx.AsyncClient, "get", get))
        self.enterContext(patch.object(weather_tool, "_fetch_endpoint_weather_payload", endpoint))

    def _known(self, name, lat="46.5", lon="30.7"):
        self.answers["nominatim"] = _Response(200, [{"lat": lat, "lon": lon, "display_name": name}])

    def assert_not_found(self, result):
        assert result.ok is False
        assert "No place with that name was found" in result.error
        assert result.data["asked_for"] == "Blorptonville"
        assert "Blorptonville" not in result.error  # tool errors are logged

    async def test_unknown_town_is_reported_as_not_found(self):
        result = await weather_tool.weather_handler("Blorptonville")
        self.assert_not_found(result)
        assert "endpoint" not in self.requests

    async def test_a_guess_for_an_unknown_town_is_named_and_not_passed_off_as_the_town(self):
        self.answers["wttr"] = _wttr("Ojmjakon", "Yakutia", "Russia")
        for _ in ("fresh", "cached"):
            result = await weather_tool.weather_handler("Blorptonville")
            self.assert_not_found(result)
            assert result.data["location"] == "Ojmjakon, Yakutia, Russia"

    async def test_a_forecast_names_the_place_that_was_matched(self):
        self._known("Hogwarts, Odesa, Ukraine")
        self.answers["wttr"] = _wttr("Odesa", "Odesa", "Ukraine")
        result = await weather_tool.weather_handler("Hogwarts")
        assert result.ok is True
        assert result.data["matched_place"] == "Hogwarts, Odesa, Ukraine"
        # The forecast is for the matched coordinates, not a second name lookup.
        assert any("wttr.in/46.5,30.7" in url for url in self.requests)

    async def test_a_broken_lookup_is_not_called_an_unknown_town(self):
        self.answers["nominatim"] = _Response(503)
        result = await weather_tool.weather_handler("Paris")
        assert result.ok is False and "No place" not in result.error

        self.answers["wttr"] = _wttr("Saint-Merri", "Ile-de-France", "France")
        result = await weather_tool.weather_handler("Paris")
        assert result.ok is True
        assert result.data["matched_place"] == "Saint-Merri, Ile-de-France, France"

    async def test_quick_weather_command_says_the_town_was_not_found(self):
        ask = {"_original_text": "weather in Blorptonville"}
        for wttr in (_Response(500), _wttr("Ojmjakon", "Yakutia", "Russia")):
            self.answers["wttr"] = wttr
            result = await WeatherHandlersMixin().get_weather(ask)
            assert result["ok"] is False
            assert 'a place called "Blorptonville"' in result["message"]
            assert "50" not in result["message"]


if __name__ == "__main__":
    unittest.main()
