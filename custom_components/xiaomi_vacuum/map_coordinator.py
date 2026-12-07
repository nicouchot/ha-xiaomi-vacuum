"""Coordinator that periodically downloads & renders the vacuum map (cloud-only)."""

from __future__ import annotations

import base64
import contextlib
import json
import time
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from xiaomi_vacuum_sdk import MapRenderer, RenderOptions
from xiaomi_vacuum_sdk.map.blob_decryptor import BlobDecryptor

from .cloud import XiaomiCloudAuthError
from .const import DOMAIN, LOGGER
from .spec import CleaningJobSignal

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .cloud import XiaomiCloud
    from .coordinator import XiaomiVacuumDataUpdateCoordinator
    from .data import (
        MapCalibration,
        MapRoom,
        RenderedMap,
        XiaomiVacuumConfigEntry,
    )

MAP_UPDATE_INTERVAL = timedelta(seconds=60)
# CAPTURE BUILD: poll faster while a job runs, record every payload.
CAPTURE_INTERVAL = timedelta(seconds=10)
CAPTURE_DIR = "xiaomi_vacuum_capture"
CAPTURE_MAX_FILES = 1500
MAP_STORAGE_VERSION = 1


class _StoredMap(TypedDict):
    """On-disk shape of the cached map; later fields arrived after ``png_b64``."""

    png_b64: str
    calibration: NotRequired[MapCalibration]
    rooms: NotRequired[list[MapRoom]]


class XiaomiVacuumMapCoordinator(DataUpdateCoordinator["RenderedMap | None"]):
    """Polls the cloud for the latest map binary and renders it to PNG bytes."""

    config_entry: XiaomiVacuumConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        cloud: XiaomiCloud,
        state_coordinator: XiaomiVacuumDataUpdateCoordinator,
    ) -> None:
        """Initialize."""
        super().__init__(
            hass=hass,
            logger=LOGGER,
            name=f"{DOMAIN}_map",
            update_interval=MAP_UPDATE_INTERVAL,
            config_entry=state_coordinator.config_entry,
        )
        self._cloud = cloud
        self._state_coordinator = state_coordinator
        self._last_raw: bytes | None = None
        self._store: Store[_StoredMap] = Store(
            hass,
            MAP_STORAGE_VERSION,
            f"{DOMAIN}.map_{state_coordinator.config_entry.entry_id}",
        )
        # The SDK's default RenderOptions carry this integration's palette,
        # scale and element sizes; only the 12 px breathing border is added
        # on top of the legacy render.
        self._renderer = MapRenderer(RenderOptions())

    async def async_load_cached(self) -> None:
        """Restore the last rendered map PNG from disk so it survives restarts."""
        stored = await self._store.async_load()
        if not stored:
            return
        try:
            png = base64.b64decode(stored["png_b64"], validate=True)
        except (KeyError, ValueError) as exception:
            LOGGER.warning("Discarding corrupt cached map: %s", exception)
            return
        LOGGER.debug("Restored cached map PNG: %s bytes", len(png))
        self.async_set_updated_data(
            {
                "png": png,
                "calibration": stored.get("calibration"),
                "rooms": stored.get("rooms", []),
            }
        )

    async def _async_update_data(self) -> RenderedMap | None:
        state = self._state_coordinator.data
        signal = self._state_coordinator.spec.cleaning_job_signal(
            state.get("status") if state else None,
            state.get("task_status") if state else None,
        )
        self.update_interval = (
            CAPTURE_INTERVAL
            if signal is CleaningJobSignal.IN_PROGRESS
            else MAP_UPDATE_INTERVAL
        )
        try:
            await self._async_capture(state)
        except Exception as exception:  # noqa: BLE001
            LOGGER.warning("Capture failed: %s", exception)
        return await self._async_update_map()

    async def _async_capture(self, state: object) -> None:
        """CAPTURE BUILD: save the map and trajectory payloads to /config."""
        device = self._cloud.device
        if not isinstance(state, dict) or device is None:
            return
        folder = Path(self.hass.config.path(CAPTURE_DIR))
        stamp = time.strftime("%Y%m%d_%H%M%S")
        record: dict[str, object] = {
            "t": stamp,
            "status": state.get("status"),
            "map_obj_name": state.get("map_obj_name"),
            "trajectory_obj_name": state.get("trajectory_obj_name"),
            "vacuum_position": state.get("vacuum_position"),
            "cleaning_area": state.get("cleaning_area"),
            "cleaning_time": state.get("cleaning_time"),
        }
        files: list[tuple[str, bytes]] = []
        for kind in ("map_obj_name", "trajectory_obj_name"):
            obj = self._extract_obj_name(state.get(kind))
            if not obj:
                continue
            try:
                raw = await self._cloud.async_get_map_bytes(obj)
            except Exception as exception:  # noqa: BLE001
                record[f"{kind}_error"] = repr(exception)
                continue
            if not raw:
                record[f"{kind}_bytes"] = 0
                continue
            record[f"{kind}_bytes"] = len(raw)
            last = getattr(self, f"_capture_last_{kind}", None)
            if raw == last:
                record[f"{kind}_same"] = True
                continue
            setattr(self, f"_capture_last_{kind}", raw)
            files.append((f"{stamp}_{kind}.bin", raw))
            try:
                payload = await self.hass.async_add_executor_job(
                    BlobDecryptor().decrypt, raw, device.model, str(device.device_id)
                )
            except Exception as exception:  # noqa: BLE001
                record[f"{kind}_decrypt_error"] = repr(exception)
                continue
            summary = {
                key: (len(value) if isinstance(value, list | dict | str) else value)
                for key, value in payload.items()
            }
            record[f"{kind}_keys"] = summary
            files.append((f"{stamp}_{kind}.json", json.dumps(payload).encode()))

        def _write() -> None:
            folder.mkdir(exist_ok=True)
            if len(list(folder.iterdir())) > CAPTURE_MAX_FILES:
                return
            for name, data in files:
                (folder / name).write_bytes(data)
            with (folder / "index.jsonl").open("a") as index:
                index.write(json.dumps(record, default=str) + "\n")

        await self.hass.async_add_executor_job(_write)

    async def _async_update_map(self) -> RenderedMap | None:
        # State is None while the robot has been offline since startup; keep
        # serving whatever we have (possibly the disk-restored PNG).
        state = self._state_coordinator.data
        obj_name = self._extract_obj_name(state.get("map_obj_name")) if state else None
        device = self._cloud.device
        if not obj_name or device is None:
            LOGGER.debug("No map obj_name or cloud device; skipping map update")
            return self.data
        try:
            raw = await self._cloud.async_get_map_bytes(obj_name)
            LOGGER.debug("Map blob: obj=%s bytes=%s", obj_name, len(raw) if raw else 0)
            if not raw:
                return self.data
            if raw == self._last_raw:
                # Same blob as last poll — skip the (expensive) parse + render.
                return self.data
            rendered = await self.hass.async_add_executor_job(
                self._render_blob, raw, device.model, str(device.device_id)
            )
            if rendered is None:
                LOGGER.debug("Renderer returned no image for obj=%s", obj_name)
                return self.data
            # Marked as seen only after a successful render, so a transient
            # parse/render failure is retried on the next poll instead of the
            # blob being skipped as a duplicate.
            self._last_raw = raw
        except XiaomiCloudAuthError as exception:
            # The stored session expired: prompt reauth (HA dedupes concurrent
            # flows) and keep serving the last rendered map meanwhile.
            LOGGER.warning("Cloud session rejected; starting reauth: %s", exception)
            self.config_entry.async_start_reauth(self.hass)
            return self.data
        except Exception as exception:
            raise UpdateFailed(exception) from exception
        LOGGER.debug("Rendered PNG: %s bytes", len(rendered["png"]))
        stored: _StoredMap = {"png_b64": base64.b64encode(rendered["png"]).decode()}
        if rendered["calibration"] is not None:
            stored["calibration"] = rendered["calibration"]
        if rooms := rendered.get("rooms"):
            stored["rooms"] = rooms
        await self._store.async_save(stored)
        return rendered

    def _render_blob(
        self, raw: bytes, model: str, device_id: str
    ) -> RenderedMap | None:
        """
        Decrypt, parse and render the map blob (CPU-bound, runs in the executor).

        ``render_map`` parses the blob once and returns the projection it drew
        with, so the stored calibration describes the served PNG exactly.
        """
        rendered = self._state_coordinator.spec.map_format.render(
            self._renderer, raw, model=model, device_id=device_id
        )
        if rendered is None:
            return None
        coordinates = rendered.coordinates
        calibration: MapCalibration = {
            "origin_x": coordinates.origin_x,
            "origin_y": coordinates.origin_y,
            "resolution": coordinates.resolution,
            "width": rendered.map_data.width,
            "height": coordinates.grid_height,
            "scale": coordinates.scale,
            # RenderOptions.border is an int; CoordinateSystem widens it.
            "border": int(coordinates.offset),
        }
        rooms: list[MapRoom] = [
            {"id": str(segment.id), "name": segment.name}
            for segment in rendered.map_data.segments
        ]
        return {"png": rendered.png, "calibration": calibration, "rooms": rooms}

    @staticmethod
    def _extract_obj_name(raw_field: str | None) -> str | None:
        """Extract the inner obj_name from the MIoT property's JSON envelope."""
        if not raw_field:
            return None
        with contextlib.suppress(json.JSONDecodeError, ValueError, TypeError):
            payload = json.loads(raw_field)
            # Dreame-built models name the key "object_name".
            if isinstance(payload, dict) and (
                name := payload.get("obj_name") or payload.get("object_name")
            ):
                return str(name)
        return raw_field if isinstance(raw_field, str) else None
