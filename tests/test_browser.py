"""Drive the live page and, once recorded, the static replay."""
import functools
import http.server
import re
import threading
import time
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
REPLAY = Path(__file__).resolve().parent.parent / "docs" / "demo"
READY = "body[data-state=ready]"
SLOW = 60_000
STEPS = 7


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        for options in ({}, {"channel": "chrome"}):
            try:
                browser = p.chromium.launch(**options)
                break
            except playwright.Error:
                continue
        else:
            pytest.skip("no browser installed")
        yield browser
        browser.close()


@pytest.fixture(scope="module")
def replay_link():
    if not (REPLAY / "replay.json").exists():
        pytest.skip("not recorded yet: make record")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=REPLAY.parent))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/demo/"
    server.shutdown()
    server.server_close()


@pytest.fixture(params=[(1366, 850), (390, 844)], ids=["desktop", "phone"])
def page(browser, request):
    width, height = request.param
    page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce")
    page.set_default_timeout(SLOW)
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    yield page
    page.close()
    assert not page.problems


def open_ready(page, link):
    page.goto(link)
    page.wait_for_selector(READY)


def no_sideways_scroll(page):
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def titles(page, stage):
    return page.locator(f"[data-stage={stage}] .name").all_inner_texts()


def test_opens_at_the_top_and_fits(page, link):
    open_ready(page, link)
    assert page.evaluate("scrollY") == 0 and no_sideways_scroll(page)
    assert page.locator("#replay-notice").is_hidden()
    assert "Person 50" in page.locator("#history").inner_text()


def test_fits_with_a_wide_fallback_font(page, link):
    """Linux and Android have no Gill Sans, and their fallback is wider."""
    open_ready(page, link)
    page.add_style_tag(content=":root { --font: Verdana, 'DejaVu Sans', sans-serif !important; }")
    assert no_sideways_scroll(page)


def test_choosing_a_film_explains_it(page, link):
    open_ready(page, link)
    row = page.locator("[data-stage=final] .row").nth(3)
    name = row.locator(".name").inner_text()
    row.press("Enter")
    assert row.get_attribute("aria-pressed") == "true"
    assert name in page.locator("#film-title").inner_text()
    parts = page.locator(".reasons b").all_inner_texts()
    said = page.locator("#film-why p").first.inner_text()
    total = float(re.search(r"score is ([+−][0-9.]+)", said)[1].replace("−", "-"))
    assert len(parts) == 9 and sum(float(p.replace("−", "-")) for p in parts) == pytest.approx(total, abs=0.06)


def test_variety_changes_only_the_last_stage(page, link):
    open_ready(page, link)
    ranked, final = titles(page, "ranked"), titles(page, "final")
    page.locator("#strength").press("Home")
    assert titles(page, "final") == ranked
    page.locator("#strength").press("End")
    assert titles(page, "ranked") == ranked and titles(page, "final") not in (ranked, final)
    assert page.evaluate("document.activeElement.id") == "strength"


def test_another_quarter_is_fitted_on_request(browser, link):
    page = browser.new_page()
    page.set_default_timeout(SLOW)
    open_ready(page, link)
    page.locator("#quarter").select_option("2012 Q1")
    page.locator("#history", has_text="Person").wait_for()
    page.wait_for_selector(READY)
    assert "2012" in page.locator("#quarter").evaluate("e => e.selectedOptions[0].text")
    assert len(titles(page, "final")) == 10
    page.close()


def walk_the_guide(page, live):
    page.get_by_role("button", name="Guided demo").click()
    for number in range(1, STEPS + 1):
        page.get_by_text(f"Step {number} of {STEPS}").wait_for()
        page.locator("#guide-next:enabled").wait_for()
        page.wait_for_function("document.getElementById('guide-text').textContent !== 'Working…'")
        assert "could not load" not in page.locator("#guide-text").inner_text()
        assert no_sideways_scroll(page)
        assert live or ("Recorded replay" in page.locator("#guide-count").inner_text()
                        and page.locator("#replay-notice").bounding_box()["y"] == pytest.approx(0, abs=1))
        if number == 6:
            assert "not rated anything" in page.locator("#history").inner_text()
        page.locator("#guide-next").click()
    assert page.locator("#guide").is_hidden()


def test_guided_demo_live(page, link):
    open_ready(page, link)
    walk_the_guide(page, live=True)


def test_guided_demo_on_a_slow_connection(browser, link):
    page = browser.new_page()
    page.set_default_timeout(SLOW)

    def delay(route):
        time.sleep(0.7)
        route.continue_()

    page.route("**/api/**", delay)
    open_ready(page, link)
    walk_the_guide(page, live=True)
    page.close()


def test_guided_demo_replay(page, replay_link):
    page.goto(replay_link)
    assert page.locator("#replay-notice").is_visible()
    page.wait_for_selector(READY)
    assert page.evaluate("scrollY") == 0
    assert page.locator("#quarter").is_disabled()
    walk_the_guide(page, live=False)


def test_every_person_in_the_replay_opens(browser, replay_link):
    page = browser.new_page()
    page.set_default_timeout(SLOW)
    open_ready(page, replay_link)
    for value in page.locator("#person option").evaluate_all("all => all.map(o => o.value)"):
        page.locator("#person").select_option(value)
        page.wait_for_selector(READY)
        assert page.locator("#problem").is_hidden()
    page.close()


def test_slow_answers_never_replace_newer_ones(browser, link):
    """Delay the first choice so it arrives after the second one."""
    page = browser.new_page()
    page.set_default_timeout(SLOW)
    open_ready(page, link)

    def delay(route):
        page.wait_for_timeout(1500)
        route.continue_()

    page.route(re.compile("user=62$"), delay)
    page.locator("#person").select_option("62")
    page.locator("#person").select_option("68")
    page.wait_for_selector(READY)
    page.wait_for_timeout(3000)
    assert "Person 68" in page.locator("#history").inner_text()
    page.close()


def test_server_problem_is_explained_and_recoverable(browser, link):
    page = browser.new_page()
    page.set_default_timeout(SLOW)
    open_ready(page, link)
    page.route("**/api/person*", lambda route: route.fulfill(status=500, json={"error": "Something broke."}))
    page.locator("#person").select_option("62")
    page.wait_for_selector("body[data-state=error]")
    assert "Something broke. Choose a person again" in page.locator("#problem").inner_text()
    page.unroute("**/api/person*")
    page.locator("#person").select_option("68")
    page.wait_for_selector(READY)
    assert page.locator("#problem").is_hidden()
    page.close()
