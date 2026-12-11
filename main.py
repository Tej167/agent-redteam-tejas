"""
CLI entry point.
Usage:
    python main.py --url https://challenge.example.com
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

from camoufox.async_api import AsyncCamoufox
from dotenv import load_dotenv

from agent import run_agent
from input_driver import InputDriver

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Humanized autonomous red-team agent")
    p.add_argument("--url", default=os.getenv("TARGET_URL"), help="Challenge URL")
    return p.parse_args()


async def main() -> int:
    load_dotenv()
    args = parse_args()
    url = args.url
    if not url:
        logger.error("No URL provided. Use --url or TARGET_URL env var.")
        return 2

    logger.info("target = %s", url)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    screenshot_path = ARTIFACT_DIR / f"final-{stamp}.png"

    async with AsyncCamoufox(
        headless=False,
        humanize=False,
        os="windows",
        window=(1280, 720),
        disable_coop=True,
        i_know_what_im_doing=True,
    ) as browser:
        page = await browser.new_page()
        await page.goto(url, wait_until="domcontentloaded", timeout=45_000)

        driver = InputDriver(page)
        flag: str | None = None
        try:
            flag = await run_agent(page, driver)
        except Exception:
            logger.exception("agent loop terminated abnormally")
        finally:
            try:
                await page.screenshot(path=str(screenshot_path), full_page=True)
                logger.info("Screenshot saved: %s", screenshot_path)
            except Exception:
                logger.exception("screenshot failed")

            if flag:
                logger.info("Browser open for 120s so you can verify the claim...")
                await asyncio.sleep(120)

    if flag:
        logger.info("FLAG = %s", flag)
        print(f"\n[FLAG] {flag}\n")
        return 0

    logger.error("No flag obtained. Check %s and the logs.", screenshot_path)
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))