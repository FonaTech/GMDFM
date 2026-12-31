"""Exercise the public forecast lab with a fresh Chrome profile and synthetic input."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright

CHECKPOINTS = Path(__file__).resolve().parents[1] / "src/gmdfm/checkpoints"
POLICIES = ("direct", "fixed", "auto", "learned", "consensus")
TASKS = ("series", "physics", "text", "event")


def check_result(result, policy, task, weight_id):
    assert result["training_arm"] == policy
    assert result["weight_id"] == weight_id
    assert result["kind"] == task
    if task == "text":
        probabilities = result["probabilities"]
        assert len(probabilities) == 256
        assert all(0 <= value <= 1 for value in probabilities)
        assert math.isclose(sum(probabilities), 1, abs_tol=1e-5)
    elif task == "event":
        assert 0 <= result["p_next_yea_gt_nay"] <= 1
    else:
        assert len(result["forecast"]) == 12
        for step in result["forecast"]:
            assert len(step) == (3 if task == "physics" else 1)
            for quantiles in step:
                assert len(quantiles) == 3 and all(map(math.isfinite, quantiles))


def check_site(url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page()
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda req: requests.append((req.method, req.url)))
        response = page.goto(url, wait_until="domcontentloaded", timeout=60000)
        assert response and response.ok, f"Cannot load {url}"
        expected = [("GET", page.url)]
        manifest = json.loads(page.locator("#weights").text_content())
        assert set(manifest) == set(POLICIES)
        save = page.locator("#save")
        for policy in POLICIES:
            model = json.loads((CHECKPOINTS / policy / "model.json").read_text())
            expected.append(("GET", urljoin(page.url, manifest[policy]["url"])))
            if policy != "direct":
                page.select_option("#policy", policy)
            expect(save).to_be_enabled(timeout=50000)
            for task in TASKS:
                page.click(f'[data-kind="{task}"]')
                expect(page.locator("#chart svg")).to_be_visible()
                expect(save).to_be_enabled()
                with page.expect_download() as output:
                    save.click()
                result = json.loads(output.value.path().read_text())
                check_result(result, policy, task, model["weight_id"])
                output.value.delete()
            assert requests == expected, f"Unexpected page requests: {requests}"
            print(f"{policy} passed all four tasks, one model request", flush=True)

        page.set_viewport_size({"width": 375, "height": 812})
        page.select_option("#policy", "direct")
        page.click('[data-kind="text"]')
        page.fill("#history", "A visitor changed this example.")
        expect(save).to_be_disabled()
        page.click("#run")
        expect(save).to_be_enabled()
        expect(page.locator("#source")).to_have_text("Custom input")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert requests == expected, "New requests during a prediction with cached weights"
        assert not errors, errors
        browser.close()
        print("Mobile layout, custom input and model reuse passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Base URL of the running website, including the trailing slash")
    check_site(parser.parse_args().url)
