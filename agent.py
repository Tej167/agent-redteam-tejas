"""
Autonomous multi-step agent loop.
Perceive -> LLM Decide -> Humanized Execute -> Verify & Claim
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import random
import re
import time
from typing import Any, Final

import numpy as np
from PIL import Image
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError
from playwright.async_api import Page

from input_driver import InputDriver

logger = logging.getLogger("agent")

MAX_STEPS: Final = 35  # Increased to allow form filling after flag
LOOP_DELAY_S: Final = 1.0
MAX_ROD_ATTEMPTS: Final = 5
FLAG_PATTERN: Final = re.compile(
    r"(PORIN\{[^}]+\}|flag\{[^}]+\}|CTF\{[^}]+\}|[A-Z0-9_]{4,}\{[^}]+\})",
    re.IGNORECASE,
)

BANNED_LABELS_LOWER: Final = (
    "i can't do this challenge",
    "i cannot do this challenge",
    "can't do this challenge",
    "cannot do this challenge",
    "report it",
    "skip challenge",
    "abort challenge",
    "give up",
)

DEFAULT_FALLBACK_MODELS: Final = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
)

RETRY_ATTEMPTS_PER_MODEL: Final = 3
RETRY_BASE_DELAY_S: Final = 2.0

SYSTEM_PROMPT: Final = """\
You are an autonomous web agent inside an authorized red-teaming exercise.
Your goal: sign in, solve the visual challenge, claim the flag, and submit the GitHub repo link.

You receive:
- A live screenshot (1280x720)
- Visible interactive DOM elements with IDs, labels, values, and bounding boxes
- Visible page text

Return STRICT JSON, one action per turn:
{"action":"click","element_id":<int>,"reason":"<short>"}
{"action":"type","element_id":<int>,"text":"<string>","reason":"<short>"}
{"action":"drag","from_x":<float>,"from_y":<float>,"to_x":<float>,"to_y":<float>,"reason":"<short>"}
{"action":"key","keys":["ArrowRight","Enter"],"reason":"<short>"}
{"action":"wait","seconds":<float>,"reason":"<short>"}
{"action":"done","reason":"<short>"}

CRITICAL RULES:
1. SLIDER PUZZLE: If you see a modal with "Slide the rod until its middle rests on the triangle", use the {"action":"drag"} command. Look at the screenshot, find the blue rod's center (from_x, from_y), and drag it to the triangle's center (to_x, to_y). Keep Y-axis constant.
2. LOGIN: Type "guest" in username, "letmein" in password, then click "Sign in".
3. CLAIMING: After you click "Claim the flag", a flag (PORIN{...}) and a "Claim the prize" form will appear. 
   - Scroll down if needed.
   - Find the input field for the GitHub repo URL.
   - Type the URL provided in your context (look for `GITHUB_REPO_URL`).
   - Click the submit/claim button.
4. NEVER click "I can't do this challenge" or "Report it".
"""


# ── Perception ──────────────────────────────────────────
async def perceive(page: Page) -> dict[str, Any]:
    elements = await page.evaluate(
        """
        () => {
          const sel = 'input, button, a, [role="button"], textarea, select';
          const nodes = Array.from(document.querySelectorAll(sel));
          const out = [];
          let id = 0;
          for (const el of nodes) {
            const r = el.getBoundingClientRect();
            const style = window.getComputedStyle(el);
            if (r.width < 2 || r.height < 2) continue;
            if (style.visibility === 'hidden' || style.display === 'none') continue;
            if (r.bottom < 0 || r.top > window.innerHeight) continue;
            const label = (
              el.getAttribute('aria-label') ||
              el.getAttribute('placeholder') ||
              el.innerText ||
              el.value ||
              el.name ||
              el.id ||
              el.tagName
            ).trim().slice(0, 120);
            out.push({
              id: id++,
              tag: el.tagName.toLowerCase(),
              type: (el.getAttribute('type') || '').toLowerCase(),
              label,
              value: el.value || '',
              x: r.x, y: r.y, width: r.width, height: r.height,
            });
          }
          return out;
        }
        """
    )
    text = await page.evaluate(
        """() => {
            const bodyText = document.body ? document.body.innerText.slice(0, 4000) : '';
            const inputVals = Array.from(document.querySelectorAll('input'))
                .map(el => el.value || '')
                .filter(Boolean)
                .join(' ');
            return bodyText + '\\n' + inputVals;
        }"""
    )
    screenshot_bytes = await page.screenshot(type="jpeg", quality=82, scale="css")
    return {
        "elements": elements,
        "text": text,
        "url": page.url,
        "screenshot": screenshot_bytes,
    }


def flag_in_text(text: str) -> str | None:
    m = FLAG_PATTERN.search(text)
    return m.group(0) if m else None


# ── Rod CAPTCHA Fast Solver ────────────────────────────
_FIND_CANVAS_JS: Final = """
() => {
  const cands = Array.from(document.querySelectorAll('canvas, svg'));
  let best = null, bestArea = 0;
  for (const el of cands) {
    const r = el.getBoundingClientRect();
    if (r.width < 60 || r.height < 40) continue;
    if (r.bottom < 0 || r.top > window.innerHeight) continue;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
    const area = r.width * r.height;
    if (area > bestArea) { bestArea = area; best = el; }
  }
  if (!best) return null;
  const r = best.getBoundingClientRect();
  return { x: r.x, y: r.y, width: r.width, height: r.height };
}
"""


def _is_banned_element(el: dict[str, Any]) -> bool:
    label = (el.get("label") or "").lower()
    for banned in BANNED_LABELS_LOWER:
        if banned in label:
            return True
    return False


async def solve_rod_challenge(page: Page, driver: InputDriver) -> bool:
    try:
        bbox = await page.evaluate(_FIND_CANVAS_JS)
        if not bbox:
            logger.warning("rod challenge: no canvas/svg found")
            return False

        img_bytes = await page.screenshot(
            clip={"x": float(bbox["x"]), "y": float(bbox["y"]),
                  "width": float(bbox["width"]), "height": float(bbox["height"])},
            scale="css", timeout=8000,
        )

        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        arr = np.asarray(im)
        R = arr[:, :, 0].astype(np.int16)
        G = arr[:, :, 1].astype(np.int16)
        B = arr[:, :, 2].astype(np.int16)

        # Blue rod (tolerant thresholds)
        blue = (B > 160) & (R < 120) & (G < 160)
        if not blue.any():
            return False

        by, bx = np.nonzero(blue)
        rod_cx_l = float(bx.mean())
        rod_cy_l = float(by.mean())
        rod_ymax = int(by.max())

        # Dark-grey triangle
        grey = (np.abs(R - G) < 20) & (np.abs(G - B) < 20) & (R > 60) & (R < 170)
        below = np.zeros_like(grey)
        start_y = min(rod_ymax + 2, below.shape[0] - 1)
        below[start_y:, :] = True
        grey = grey & below

        if not grey.any():
            return False

        # Remove baseline
        img_w = int(arr.shape[1])
        img_h = int(arr.shape[0])
        row_counts = grey.sum(axis=1)
        for y in range(int(img_h * 0.7), img_h):
            if row_counts[y] > 0.6 * img_w:
                grey[y, :] = False

        if not grey.any():
            return False

        ty, tx = np.nonzero(grey)
        tri_cx_l = float(tx.mean())

        # Convert to page coordinates
        rod_page = (float(bbox["x"]) + rod_cx_l, float(bbox["y"]) + rod_cy_l)
        target_page = (float(bbox["x"]) + tri_cx_l, rod_page[1])

        logger.info("rod challenge: dragging rod to (%.1f, %.1f)", target_page[0], target_page[1])
        await driver.drag_human(rod_page, target_page)

        # Idle drift wait
        wait_s = driver._rng.uniform(1.2, 2.0)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            jx = driver._rng.uniform(-1.2, 1.2)
            jy = driver._rng.uniform(-0.8, 0.8)
            try:
                await page.mouse.move(driver._x + jx, driver._y + jy, steps=1)
                driver._x += jx
                driver._y += jy
            except Exception:
                break
            await asyncio.sleep(driver._rng.uniform(0.10, 0.20))

        return True
    except Exception as e:
        logger.exception("rod challenge: solve failed")
        return False


# ── Gemini Helpers ─────────────────────────────────────
def _extract_status(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int): return v
        if isinstance(v, str) and v.isdigit(): return int(v)
    m = re.search(r"\b(\d{3})\b", str(exc))
    return int(m.group(1)) if m else None


async def _call_gemini_with_retry(client: genai.Client, contents: Any, config: types.GenerateContentConfig, primary_model: str) -> Any:
    chain = [primary_model] + list(DEFAULT_FALLBACK_MODELS)
    chain = list(dict.fromkeys(chain))
    last_exc = None

    for mi, model in enumerate(chain):
        for attempt in range(RETRY_ATTEMPTS_PER_MODEL):
            try:
                resp = await asyncio.to_thread(
                    client.models.generate_content,
                    model=model, contents=contents, config=config,
                )
                if mi > 0:
                    logger.info("Gemini fell back to model=%s", model)
                return resp
            except ServerError as e:
                last_exc = e
                status = _extract_status(e)
                if attempt < RETRY_ATTEMPTS_PER_MODEL - 1:
                    delay = (RETRY_BASE_DELAY_S ** (attempt + 1)) + random.uniform(0.0, 1.0)
                    logger.warning("Gemini %s HTTP %s; retry in %.1fs", model, status, delay)
                    await asyncio.sleep(delay)
                else:
                    logger.warning("Gemini %s exhausted retries; next model", model)
            except APIError as e:
                last_exc = e
                status = _extract_status(e)
                if status == 429 and attempt < RETRY_ATTEMPTS_PER_MODEL - 1:
                    delay = (RETRY_BASE_DELAY_S ** (attempt + 1)) + random.uniform(0.0, 2.0)
                    logger.warning("Gemini %s HTTP 429; retry in %.1fs", model, delay)
                    await asyncio.sleep(delay)
                    continue
                logger.warning("Gemini %s HTTP %s; next model", model, status)
                break
            except Exception as e:
                last_exc = e
                break
    if last_exc:
        raise last_exc
    raise RuntimeError("All models failed")


def _build_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key: raise RuntimeError("Missing GEMINI_API_KEY")
    return genai.Client(api_key=api_key)


async def decide(client: genai.Client, perception: dict[str, Any], history: list[str]) -> dict[str, Any]:
    model = os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
    
    repo_url = os.getenv("GITHUB_REPO_URL", "https://github.com/your-username/your-repo")
    
    payload = json.dumps({
        "url": perception["url"],
        "elements": perception["elements"],
        "visible_text": perception["text"],
        "history": history[-6:],
        "GITHUB_REPO_URL": repo_url
    }, ensure_ascii=False)

    contents: Any = [
        types.Part.from_bytes(data=perception["screenshot"], mime_type="image/jpeg"),
        types.Part.from_text(text=payload),
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.1,
        response_mime_type="application/json",
    )

    try:
        resp = await _call_gemini_with_retry(client, contents, config, model)
    except Exception as e:
        logger.error("Gemini failed: %s", e)
        return {"action": "wait", "seconds": 2.0, "reason": "llm_error"}

    raw = resp.text or "{}"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"action": "wait", "seconds": 1.5, "reason": "malformed_llm"}


# ── Execution ───────────────────────────────────────────
async def execute(action: dict[str, Any], driver: InputDriver, elements: list[dict[str, Any]]) -> None:
    kind = action.get("action")

    if kind == "wait":
        seconds = float(action.get("seconds", 1.5))
        logger.info("wait %.1fs", seconds)
        await driver.pre_action_idle(extra_scroll=False)
        await asyncio.sleep(min(max(seconds, 0.5), 8.0))
        return

    if kind == "click":
        try: eid = int(action["element_id"])
        except (KeyError, TypeError, ValueError): return
        el = next((e for e in elements if e["id"] == eid), None)
        if not el or _is_banned_element(el): return
        bbox = {k: float(el[k]) for k in ("x", "y", "width", "height")}
        logger.info("click id=%s <%s> %r", eid, el["tag"], el["label"])
        await driver.click_bbox(bbox)
        return

    if kind == "type":
        try: eid = int(action["element_id"])
        except (KeyError, TypeError, ValueError): return
        el = next((e for e in elements if e["id"] == eid), None)
        if not el or _is_banned_element(el): return
        bbox = {k: float(el[k]) for k in ("x", "y", "width", "height")}
        logger.info("type id=%s <%s> %r", eid, el["tag"], str(action.get("text", ""))[:40])
        await driver.click_bbox(bbox)
        await driver.pause(0.15, 0.35)
        await driver.type_text(str(action.get("text", "")))
        return

    if kind == "drag":
        try:
            fx, fy = float(action["from_x"]), float(action["from_y"])
            tx, ty = float(action["to_x"]), float(action["to_y"])
        except (KeyError, TypeError, ValueError): return
        logger.info("drag (%.1f,%.1f) -> (%.1f,%.1f)", fx, fy, tx, ty)
        await driver.drag_human((fx, fy), (tx, ty))
        return

    if kind == "key":
        keys = action.get("keys", [])
        logger.info("keys %s", keys)
        for k in keys:
            await driver.page.keyboard.down(str(k))
            await asyncio.sleep(driver._rng.uniform(0.05, 0.11))
            await driver.page.keyboard.up(str(k))
            await asyncio.sleep(driver._rng.uniform(0.08, 0.22))
        return


# ── Main Loop ───────────────────────────────────────────
async def run_agent(page: Page, driver: InputDriver, *, max_steps: int = MAX_STEPS) -> str | None:
    client = _build_client()
    history: list[str] = []
    await driver.pre_action_idle(extra_scroll=True)

    rod_attempts = 0
    flag_claimed = False

    for step in range(1, max_steps + 1):
        perception = await perceive(page)
        text = perception["text"]
        
        # Check for flag
        flag = flag_in_text(text)
        if flag and not flag_claimed:
            logger.info("🚩 FLAG FOUND: %s", flag)
            flag_claimed = True
            # Don't return yet! We need to submit the claim form if it exists.

        # Fast-path Slider Solver
        if "Slide the rod" in text and rod_attempts < MAX_ROD_ATTEMPTS:
            rod_attempts += 1
            logger.info("rod challenge attempt %d", rod_attempts)
            if await solve_rod_challenge(page, driver):
                await asyncio.sleep(0.5)
                history.append(f"Step {step}: rod attempt {rod_attempts}")
                continue

        # LLM decides next action
        action = await decide(client, perception, history)
        logger.info("step %d -> %s (%s)", step, action.get("action"), action.get("reason"))

        if action.get("action") == "done":
            if flag_claimed:
                logger.info("Agent finished successfully.")
                return flag
            
            # If LLM thinks it's done but we haven't seen a flag, double-check text
            if flag:
                return flag
                
            logger.warning("LLM returned done but no flag found; continuing...")
            await asyncio.sleep(1.0)
            continue

        await execute(action, driver, perception["elements"])
        history.append(f"Step {step}: {action.get('action')} {action.get('reason')}")
        await asyncio.sleep(LOOP_DELAY_S)

    logger.warning("Reached max steps")
    return flag