import json
import os
import sys
from datetime import datetime, timezone
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class AlarmError(Exception):
    pass


ALARM_EVENT_TYPE = "CCTV"

ACTIVITY_DESCRIPTION = {
    "drinking": "drinking a drink",
    "faucet": "using faucet",
    "microwave": "using microwave",
}


def build_alarm_content(iot_code: str, category: str, image_url: str) -> str:
    if category not in ACTIVITY_DESCRIPTION:
        raise AlarmError(f"Unknown detection category: {category}.")
    return (
        f" Person likely {ACTIVITY_DESCRIPTION[category]}."
        f" Image: {image_url}"
    )


class NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


urlopen = build_opener(NoRedirectHandler()).open


class AlarmClient:
    def __init__(self) -> None:
        self.url = os.environ.get("ALARM_URL", "").strip()
        self.api_key = os.environ.get("ALARM_API_KEY", "").strip()
        self.iot_code = os.environ.get("ALARM_IOT_CODE", "12F_PANTRY").strip()
        try:
            parts = urlsplit(self.url)
            valid_url = (
                parts.scheme.lower() == "https"
                and parts.hostname
                and parts.port != 0
                and not parts.username
                and not parts.password
                and not parts.query
                and not parts.fragment
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            raise AlarmError("ALARM_URL must be an HTTPS URL without credentials, query, or fragment.")
        if not self.api_key or self.api_key.startswith("REPLACE_"):
            raise AlarmError("Set ALARM_API_KEY in .env.")
        if not self.iot_code or self.iot_code.startswith("REPLACE_"):
            raise AlarmError("Set ALARM_IOT_CODE in .env.")

    def _post_payload(self, payload: dict) -> int:
        request = Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": self.api_key},
            method="POST",
        )
        try:
            with urlopen(request, timeout=30) as response:
                if not 200 <= response.status < 300:
                    raise AlarmError(f"Alarm API returned HTTP {response.status}.")
                return response.status
        except HTTPError as error:
            raise AlarmError(f"Alarm API returned HTTP {error.code}.") from None
        except (URLError, TimeoutError, OSError, HTTPException):
            raise AlarmError("Alarm API connection failed.") from None

    def send(self, image_urls: dict[str, str], event_time: datetime) -> None:
        if not image_urls:
            raise AlarmError("At least one detection category is required.")
        event_datetime = event_time.astimezone(timezone.utc).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")
        alarm_host = urlsplit(self.url).hostname or self.url
        for category, image_url in image_urls.items():
            status = self._post_payload(
                {
                    "iotCode": self.iot_code,
                    "iotType": 'CAMERA',
                    "eventDateTime": event_datetime,
                    "eventType": ALARM_EVENT_TYPE,
                    "content": build_alarm_content(
                        self.iot_code, category, image_url
                    ),
                }
            )
            print(
                f"Alarm API POST OK: HTTP {status} host={alarm_host} "
                f"category={category} eventType={ALARM_EVENT_TYPE} "
                f"iotCode={self.iot_code} eventDateTime={event_datetime}",
                file=sys.stdout,
                flush=True,
            )