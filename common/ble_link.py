"""The board over Bluetooth Low Energy (firmware env t-beams3-supreme-ble).

Same public interface as board_link.BoardLink, so the recorder, the live test
and the game work unchanged; choose it with --board ble. The board advertises
as TTPaddle-XXXX with the Nordic UART service layout (firmware/src/link_ble.h):
every notification on TX is one board -> PC message, every write to RX one
PC -> board message, byte-for-byte as over UDP.

bleak is asyncio-based, so its event loop runs in a background thread and
send() hands writes to it. Lost connections are retried automatically.
"""
from __future__ import annotations

import asyncio
import threading
import time

from . import protocol as P
from .board_link import LinkCore

SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"   # PC writes here
TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"   # board notifies here
NAME_PREFIX = "TTPaddle-"


class BleBoardLink(LinkCore):
    def __init__(self, name: str | None = None, mode: int = P.MODE_KEEP) -> None:
        super().__init__(mode)
        self.name = name                      # exact name, or None for the first TTPaddle-*
        self.address: str | None = None
        self.mtu: int | None = None
        self.state = "starting"               # for messages: scanning / connecting / connected
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "BleBoardLink":
        try:
            import bleak  # noqa: F401
        except ImportError as e:
            raise SystemExit("Bluetooth needs the bleak package: pip install bleak") from e
        self._thread.start()
        self._ready.wait(5)
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def board_address(self) -> str | None:
        return self.address

    def send(self, data: bytes) -> None:
        loop, client = self._loop, self._client
        if loop is None or client is None:
            return                            # not connected yet; the hello loop repeats
        asyncio.run_coroutine_threadsafe(self._write(client, bytes(data)), loop)

    # ---- asyncio side -------------------------------------------------------
    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        try:
            self._loop.run_until_complete(self._main())
        finally:
            self._loop.close()

    def _matches(self, device, adv) -> bool:
        name = device.name or adv.local_name or ""
        if self.name:
            return name == self.name
        return name.startswith(NAME_PREFIX) or SERVICE_UUID in [u.lower() for u in adv.service_uuids]

    async def _write(self, client, data: bytes) -> None:
        try:
            await client.write_gatt_char(RX_UUID, data, response=False)
        except Exception:
            pass                              # link dropping; _main reconnects

    async def _main(self) -> None:
        from bleak import BleakClient, BleakScanner

        while not self._stop.is_set():
            self.state = "scanning"
            device = await BleakScanner.find_device_by_filter(self._matches, timeout=5.0)
            if device is None:
                continue
            self.state = "connecting"
            gone = asyncio.Event()
            client = BleakClient(device, disconnected_callback=lambda _c: gone.set())
            try:
                await client.connect(timeout=10.0)
                self.address = device.address
                self.mtu = getattr(client, "mtu_size", None)
                await client.start_notify(TX_UUID, lambda _s, data: self._handle(bytes(data), time.monotonic()))
                self._client = client
                self.state = "connected"
                while not self._stop.is_set() and not gone.is_set() and client.is_connected:
                    await self._write(client, P.hello(self.mode))
                    try:
                        await asyncio.wait_for(gone.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
            except Exception:
                await asyncio.sleep(1.0)      # board busy or out of range; scan again
            finally:
                self._client = None
                try:
                    await client.disconnect()
                except Exception:
                    pass
