"""Load local AMap configuration without exposing credentials in repr/logs."""
from dataclasses import dataclass, field
import os
from pathlib import Path


LOCAL_CONFIG = Path(__file__).resolve().parents[2]/".env.amap"


def parse_center(value):
    if not value.strip():
        return None
    try:
        longitude, latitude = map(float, value.split(","))
        if not (-180 <= longitude <= 180 and -85 <= latitude <= 85):
            raise ValueError
        return (longitude, latitude)
    except ValueError:
        raise ValueError("AMAP_CENTER 应为有效的 经度,纬度") from None


@dataclass(frozen=True)
class MapSettings:
    key: str = field(repr=False)
    security_code: str = field(repr=False)
    center: tuple | None = None
    zoom: int = 12
    location_label: str = "配置参考点"

    @classmethod
    def load(cls, path=LOCAL_CONFIG, environ=None):
        values = {}
        if Path(path).is_file():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                    name, value = line.split("=", 1)
                    values[name.strip()] = value.strip().strip("\"'")
        env = os.environ if environ is None else environ
        for name in ("AMAP_JS_KEY", "AMAP_SECURITY_CODE", "AMAP_CENTER", "AMAP_ZOOM", "AMAP_LOCATION_LABEL"):
            if name in env and (env[name] or name == "AMAP_CENTER"):
                values[name] = env[name]
        try:
            zoom = max(3, min(18, int(values.get("AMAP_ZOOM", "12"))))
        except ValueError:
            raise ValueError("AMAP_ZOOM 应为 3–18 的整数") from None
        return cls(values.get("AMAP_JS_KEY", ""), values.get("AMAP_SECURITY_CODE", ""),
                   parse_center(values.get("AMAP_CENTER", "")), zoom,
                   values.get("AMAP_LOCATION_LABEL", "配置参考点")[:80])
