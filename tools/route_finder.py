import json
import os
import time
import requests
from geopy.geocoders import Nominatim, Photon
from geopy.distance import geodesic
import geopy
import folium
from datetime import datetime

class RouteFinder:
    GEOCODE_TIMEOUT = 15
    GEOCODE_RETRIES = 3
    CACHE_DIR = ".cache_geocode"

    def __init__(self):
        self.geolocators = [
            Nominatim(
                user_agent="magistras-route-optimizer/1.0",
                timeout=self.GEOCODE_TIMEOUT,
            ),
            Photon(user_agent="magistras-route-optimizer/1.0", timeout=self.GEOCODE_TIMEOUT),
        ]
        self.geolocator = self.geolocators[0]
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        self._geocode_cache_path = os.path.join(self.CACHE_DIR, "forward.json")
        self._reverse_cache_path = os.path.join(self.CACHE_DIR, "reverse.json")
        self._geocode_cache = self._load_json(self._geocode_cache_path)
        self._reverse_cache = self._load_json(self._reverse_cache_path)
        self.coordinate_list = None
        self.route_distance = None

    @staticmethod
    def _load_json(path):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    @staticmethod
    def _save_json(path, data):
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception:
            pass

    def _geocode(self, address):
        cached = self._geocode_cache.get(address)
        if cached:
            from collections import namedtuple
            Loc = namedtuple("Loc", ["latitude", "longitude", "address"])
            return Loc(cached["lat"], cached["lon"], cached.get("address", address))

        last_err = None
        for geocoder in self.geolocators:
            for attempt in range(self.GEOCODE_RETRIES):
                try:
                    loc = geocoder.geocode(address, timeout=self.GEOCODE_TIMEOUT)
                    if loc:
                        self._geocode_cache[address] = {
                            "lat": loc.latitude,
                            "lon": loc.longitude,
                            "address": str(loc.address),
                        }
                        self._save_json(self._geocode_cache_path, self._geocode_cache)
                        return loc
                    break
                except (
                    geopy.exc.GeocoderUnavailable,
                    geopy.exc.GeocoderTimedOut,
                    geopy.exc.GeocoderServiceError,
                ) as e:
                    last_err = e
                    time.sleep(2 ** attempt + 1)
        raise RuntimeError(
            f"Geocoding '{address}' failed across all providers: {last_err}"
        )

    def _reverse(self, lat, lon):
        key = f"{lat:.6f},{lon:.6f}"
        cached = self._reverse_cache.get(key)
        if cached is not None:
            return cached
        
        for geocoder in self.geolocators:
            for attempt in range(self.GEOCODE_RETRIES):
                try:
                    rev = geocoder.reverse(f"{lat}, {lon}", timeout=self.GEOCODE_TIMEOUT)
                    if rev is None:
                        break
                    payload = {
                        "address": str(rev.address),
                        "raw_address": (rev.raw or {}).get("address", {}) or {},
                    }
                    self._reverse_cache[key] = payload
                    self._save_json(self._reverse_cache_path, self._reverse_cache)
                    return payload
                except (
                    geopy.exc.GeocoderUnavailable,
                    geopy.exc.GeocoderTimedOut,
                    geopy.exc.GeocoderServiceError,
                ):
                    time.sleep(2 ** attempt + 1)
        self._reverse_cache[key] = {}
        self._save_json(self._reverse_cache_path, self._reverse_cache)
        return {}

    def calculate_route_data(self, start_address: str, end_address: str, stops=None):
        loc_a = self._geocode(start_address)
        loc_b = self._geocode(end_address)
        if not loc_a or not loc_b:
            raise ValueError

        coords_a = f"{loc_a.longitude},{loc_a.latitude}"
        coords_b = f"{loc_b.longitude},{loc_b.latitude}"
        url = f"http://router.project-osrm.org/route/v1/driving/{coords_a}"
        if stops:
            for stop in stops:
                loc_stop = self._geocode(stop)
                coords_stop = f"{loc_stop.longitude},{loc_stop.latitude}"
                url += f";{coords_stop}"

        url += f";{coords_b}?overview=full&geometries=geojson&steps=true"

        response = requests.get(url).json()
        if response.get("code") != "Ok":
            raise Exception("Could not calculate route")

        route = response["routes"][0]
        self.coordinate_list = route["geometry"]["coordinates"]
        self.route_distance = route.get("distance", 0) / 1000
        self.route_duration = round(float(route.get("duration")) / 3600, 2)

    def get_route_segment(self, start_km, end_km):
        if not self.coordinate_list:
            raise AttributeError("Calculate the route first.")

        segment = []
        cumulative_distance = 0.0

        segment.append(self.coordinate_list[0])

        for i in range(1, len(self.coordinate_list)):
            p1 = (self.coordinate_list[i - 1][1], self.coordinate_list[i - 1][0])
            p2 = (self.coordinate_list[i][1], self.coordinate_list[i][0])

            step_dist = geodesic(p1, p2).kilometers
            cumulative_distance += step_dist

            if start_km <= cumulative_distance <= end_km:
                segment.append(self.coordinate_list[i])

            if cumulative_distance > end_km:
                break

        return segment

    def visualize_route(self):
        if not self.coordinate_list:
            raise ValueError

        route_points = [[point[1], point[0]] for point in self.coordinate_list]

        start_point = route_points[0]
        m = folium.Map(location=start_point, zoom_start=12, tiles="OpenStreetMap")

        folium.PolyLine(
            locations=route_points,
            color="blue",
            weight=5,
            opacity=0.7,
            tooltip="Planned Route",
        ).add_to(m)

        folium.Marker(
            route_points[0], popup="Start", icon=folium.Icon(color="green")
        ).add_to(m)
        folium.Marker(
            route_points[-1], popup="Destination", icon=folium.Icon(color="red")
        ).add_to(m)

        return m.get_root().render()

    def get_gas_stations_along_route_segment(
        self, segment, radius_meters=1000, sampling_rate=None
    ):
        if sampling_rate is None:
            sampling_rate = max(1, len(segment) // 40)
        sampled_points = segment[::sampling_rate]
        around_coords = ",".join(f"{lat},{lon}" for lon, lat in sampled_points)

        query = f"""
        [out:json];
        (
        node["amenity"="fuel"](around:{radius_meters},{around_coords});
        way["amenity"="fuel"](around:{radius_meters},{around_coords});
        );
        out center;
        """

        overpass_url = "https://overpass-api.de/api/interpreter"
        headers = {"User-Agent": "magistras-route-optimizer/1.0"}
        response = requests.post(
            overpass_url, data={"data": query}, headers=headers, timeout=60
        )
        if response.status_code != 200:
            print(
                f"  Overpass returned HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )
            return []

        data = response.json()
        seen = set()
        stations = []
        for element in data.get("elements", []):
            elem_id = (element.get("type"), element.get("id"))
            if elem_id in seen:
                continue
            seen.add(elem_id)

            tags = element.get("tags", {})
            lat = element.get("lat") or element.get("center", {}).get("lat")
            lon = element.get("lon") or element.get("center", {}).get("lon")
            if lat is None or lon is None:
                continue

            road = tags.get("addr:street") or ""
            house = tags.get("addr:housenumber") or ""
            city = tags.get("addr:city") or tags.get("addr:place") or ""

            if not (road and city):
                rev = self._reverse(lat, lon)
                addr_parts = rev.get("raw_address", {}) if rev else {}
                road = road or addr_parts.get("road") or ""
                house = house or addr_parts.get("house_number") or ""
                city = city or (
                    addr_parts.get("city")
                    or addr_parts.get("town")
                    or addr_parts.get("village")
                    or addr_parts.get("municipality")
                    or ""
                )

            street_full = f"{road} {house}".strip() if road else ""
            display_parts = [p for p in [street_full, city] if p]
            clean_addr = ", ".join(display_parts) if display_parts else ""

            stations.append(
                {
                    "address": clean_addr,
                    "street": road,
                    "house_number": house,
                    "city": city,
                    "lat": lat,
                    "lon": lon,
                    "name": tags.get("brand") or tags.get("operator") or tags.get("name") or "Generic",
                }
            )
        return stations
