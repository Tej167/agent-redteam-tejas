"""
Low-level input driver.
All inputs are dispatched via Playwright's low-level mouse/keyboard APIs,
keeping isTrusted=True. Current mouse position is strictly tracked.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Final

from playwright.async_api import Page

from biometrics import (
    TYPO_PROB,
    click_point_in_bbox,
    fitts_time,
    generate_trajectory,
    idle_drift_offsets,
    keystroke_timeline,
    reading_delay_s,
    sleep_until,
)

_START_POS: Final = (640.0, 360.0)
_KEY_ALIASES: Final = {"\n": "Enter", "\r": "Enter", "\t": "Tab"}


class InputDriver:
    def __init__(self, page: Page, rng_seed: int | None = None) -> None:
        self.page = page
        self._x, self._y = _START_POS
        self._rng = random.Random(rng_seed)

    @property
    def position(self) -> tuple[float, float]:
        return self._x, self._y

    async def pre_action_idle(self, extra_scroll: bool = False) -> None:
        delay = reading_delay_s(self._rng)
        deadline = time.monotonic() + delay
        drift = idle_drift_offsets(delay, self._rng)

        if self._x > 1 or self._y > 1:
            await self.page.mouse.move(self._x + 0.5, self._y + 0.5, steps=1)

        for dx, dy in drift:
            if time.monotonic() >= deadline:
                break
            nx = self._x + dx
            ny = self._y + dy
            await self.page.mouse.move(nx, ny, steps=1)
            self._x, self._y = nx, ny
            await sleep_until(time.monotonic() + 1.0 / 12.0)

        if extra_scroll and self._rng.random() < 0.6:
            await self.page.mouse.wheel(0, self._rng.uniform(8.0, 22.0))
            await asyncio.sleep(self._rng.uniform(0.15, 0.45))

    async def click_bbox(self, bbox: dict[str, float]) -> None:
        tx, ty = click_point_in_bbox(bbox, self._rng)
        await self._move_to(tx, ty)
        await asyncio.sleep(self._rng.uniform(0.04, 0.12))
        await self.page.mouse.down()
        await asyncio.sleep(self._rng.uniform(0.07, 0.11))
        await self.page.mouse.up()

    async def _move_to(self, tx: float, ty: float) -> None:
        dx = tx - self._x
        dy = ty - self._y
        distance = (dx * dx + dy * dy) ** 0.5
        if distance < 2.0:
            await self.page.mouse.move(tx, ty, steps=1)
            self._x, self._y = tx, ty
            return

        width = max(8.0, min(abs(dx) if abs(dx) > 1 else 40.0,
                             abs(dy) if abs(dy) > 1 else 40.0))
        duration = fitts_time(distance, width, self._rng)
        traj = generate_trajectory((self._x, self._y), (tx, ty), duration, self._rng)

        t0 = time.monotonic()
        for x, y, t_off in traj:
            await sleep_until(t0 + t_off)
            await self.page.mouse.move(x, y, steps=1)
            self._x, self._y = x, y

    async def pause(self, min_s: float, max_s: float) -> None:
        await asyncio.sleep(self._rng.uniform(min_s, max_s))

    async def drag_human(self, start_xy: tuple[float, float], end_xy: tuple[float, float]) -> None:
        sx, sy = float(start_xy[0]), float(start_xy[1])
        ex, ey = float(end_xy[0]), float(end_xy[1])

        await self._move_to(sx, sy)
        await asyncio.sleep(self._rng.uniform(0.06, 0.14))
        await self.page.mouse.down()
        await asyncio.sleep(self._rng.uniform(0.08, 0.16))

        ddx = ex - sx
        ddy = ey - sy
        drag_dist = (ddx * ddx + ddy * ddy) ** 0.5
        overshoot_px = self._rng.uniform(3.0, 8.0)

        if drag_dist < 1e-3:
            await self.page.mouse.move(ex, ey, steps=2)
            self._x, self._y = ex, ey
        else:
            ux, uy = ddx / drag_dist, ddy / drag_dist
            overshoot_x = ex + ux * overshoot_px
            overshoot_y = ey + uy * overshoot_px + self._rng.gauss(0.0, 1.2)

            duration = fitts_time(drag_dist, 6.0, self._rng)
            duration = max(0.35, min(duration, 2.5))

            traj1 = generate_trajectory((sx, sy), (overshoot_x, overshoot_y), duration, self._rng)
            t0 = time.monotonic()
            for x, y, t_off in traj1:
                await sleep_until(t0 + t_off)
                await self.page.mouse.move(x, y, steps=1)
                self._x, self._y = x, y

            await asyncio.sleep(self._rng.uniform(0.05, 0.15))
            corr_start = (self._x, self._y)
            corr_duration = max(0.08, min(0.30, overshoot_px * 0.03))
            traj2 = generate_trajectory(corr_start, (ex, ey), corr_duration, self._rng)
            t1 = time.monotonic()
            for x, y, t_off in traj2:
                await sleep_until(t1 + t_off)
                await self.page.mouse.move(x, y, steps=1)
                self._x, self._y = x, y

        await asyncio.sleep(self._rng.uniform(0.12, 0.28))
        await self.page.mouse.up()

    async def type_text(self, text: str) -> None:
        if len(text) >= 4 and self._rng.random() < TYPO_PROB:
            pos = self._rng.randint(len(text) // 2, len(text) - 2)
            wrong = self._rng.choice([c for c in "asdfghjkl" if c != text[pos]])
            await self._type_sequence(text[:pos] + wrong)
            await asyncio.sleep(self._rng.uniform(0.25, 0.65))
            await self._press_backspace(1)
            await asyncio.sleep(self._rng.uniform(0.10, 0.25))
            await self._type_sequence(text[pos:])
        else:
            await self._type_sequence(text)

    async def _type_sequence(self, text: str) -> None:
        timeline = keystroke_timeline(text, self._rng)
        t0 = time.monotonic()
        for ev in timeline:
            key = _KEY_ALIASES.get(str(ev["char"]), str(ev["char"]))
            await sleep_until(t0 + float(ev["down_at"]))
            await self.page.keyboard.down(key)
            await sleep_until(t0 + float(ev["up_at"]))
            await self.page.keyboard.up(key)

    async def _press_backspace(self, count: int) -> None:
        for _ in range(count):
            await self.page.keyboard.down("Backspace")
            await asyncio.sleep(self._rng.uniform(0.04, 0.09))
            await self.page.keyboard.up("Backspace")
            await asyncio.sleep(self._rng.uniform(0.05, 0.14))

    async def micro_scroll(self, dy: float | None = None) -> None:
        amount = dy if dy is not None else self._rng.uniform(10.0, 30.0)
        await self.page.mouse.wheel(0, amount)
        await asyncio.sleep(self._rng.uniform(0.10, 0.35))