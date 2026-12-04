"""Exercise the published research site using an isolated headless browser."""

import os
import re
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


LOG_COPY = {
    "en": ("Lab log", "Lab log", "Traced the IAS15 clock error"),
    "ru": ("Журнал лаборатории", "Журнал", "Проследили ошибку часов IAS15"),
    "de": ("Laborjournal", "Laborjournal", "Den IAS15-Uhrfehler nachverfolgt"),
}
TRACE = "**/data/apophis-clock-trace.json*"
MODE_RESULTS = "**/data/ias15_modes_strict_result.json*"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class SiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = os.environ.get("ORBIT_TEST_SITE_URL")
        if not cls.base_url:
            docs = Path(__file__).resolve().parents[1] / "docs"
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0), partial(QuietHandler, directory=docs)
            )
            cls.addClassCleanup(server.server_close)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cls.addClassCleanup(server.shutdown)
            cls.base_url = f"http://127.0.0.1:{server.server_port}/"
        playwright = cls.enterClassContext(sync_playwright())
        cls.browser = playwright.chromium.launch(
            executable_path=os.environ.get("ORBIT_TEST_CHROMIUM"),
        )
        cls.addClassCleanup(cls.browser.close)

    def page(self, **context_options):
        context = self.browser.new_context(**context_options)
        self.addCleanup(context.close)
        return context.new_page()

    def visit(self, page, lang, fragment):
        response = page.goto(f"{self.base_url}?lang={lang}#{fragment}")
        self.assertEqual(response.status, 200)

    def check_log(self, page, lang):
        title, nav, first = LOG_COPY[lang]
        expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
        expect(page.get_by_role("link", name=nav, exact=True)).to_have_attribute("href", "#versions")
        rows = page.locator("#versions .lab-log-list > li:visible")
        expect(rows).to_have_count(6)
        expect(rows.first.get_by_role("heading", name=first, exact=True)).to_be_visible()
        for row in rows.all():
            headings = row.get_by_role("heading", level=3)
            expect(headings).to_have_count(1)
            self.assertTrue(headings.inner_text().strip())
            self.assertTrue(any(text.strip() for text in row.locator("p:visible").all_inner_texts()))

    def test_log_direct_links_and_language_switch(self):
        page = self.page()
        for lang in LOG_COPY:
            with self.subTest(lang=lang):
                self.visit(page, lang, "versions")
                self.check_log(page, lang)
        for lang in ("ru", "en", "de"):
            page.locator("#lang").select_option(lang)
            expect(page).to_have_url(re.compile(rf"\?lang={lang}#versions$"))
            self.check_log(page, lang)

    def test_log_remains_visible_without_javascript(self):
        page = self.page(java_script_enabled=False)
        self.visit(page, "ru", "versions")
        self.check_log(page, "en")

    def test_log_language_is_independent_of_main_app_and_clock(self):
        page = self.page()
        page.route("**/app.js*", lambda route: route.abort())
        page.route("**/apophis-clock.js*", lambda route: route.abort())
        self.visit(page, "ru", "versions")
        self.check_log(page, "ru")
        page.locator("#lang").select_option("de")
        self.check_log(page, "de")

    def test_clock_direct_link_and_zoom(self):
        page = self.page()
        self.check_clock_interaction(page)

    def check_clock_interaction(self, page):
        self.visit(page, "ru", "apophis-clock")
        zoom = page.locator("#apophis-zoom")
        expect(zoom).to_be_enabled()
        path = page.locator("#apophis-plot .clock-path")
        expect(path).to_be_visible()
        expect(page.locator("#apophis-static-plot")).to_be_hidden()
        points = path.get_attribute("points")
        self.assertGreater(len(points.split()), 2)
        zoom.click()
        expect(zoom).to_have_attribute("aria-pressed", "true")
        self.assertNotEqual(path.get_attribute("points"), points)

    def check_clock_fallback(self, page):
        image = page.locator("#apophis-static-plot")
        expect(image).to_be_visible()
        expect(image).to_have_js_property("complete", True)
        self.assertGreater(image.evaluate("(image) => image.naturalWidth"), 0)
        expect(page.locator("#apophis-plot")).to_be_hidden()
        expect(page.locator("#apophis-zoom")).to_be_disabled()

    def test_clock_without_javascript(self):
        page = self.page(java_script_enabled=False)
        self.visit(page, "ru", "apophis-clock")
        self.check_clock_fallback(page)

    def test_clock_with_failed_trace(self):
        page = self.page()
        page.route(TRACE, lambda route: route.abort())
        with page.expect_event("requestfailed", predicate=lambda request: "apophis-clock-trace.json" in request.url):
            self.visit(page, "ru", "apophis-clock")
        self.check_clock_fallback(page)
        self.check_log(page, "ru")

    def test_clock_without_main_app_or_mode_results(self):
        page = self.page()
        page.route("**/app.js*", lambda route: route.abort())
        page.route(MODE_RESULTS, lambda route: route.abort())
        self.check_clock_interaction(page)

    def test_clock_trace_arrives_before_main_app(self):
        page = self.page()
        completed = []

        def release_app_after_trace(route):
            try:
                trace = page.wait_for_event(
                    "requestfinished",
                    predicate=lambda request: "apophis-clock-trace.json" in request.url,
                    timeout=5000,
                )
                completed.append(trace.response().status)
            finally:
                route.continue_()

        page.route("**/app.js*", release_app_after_trace)
        self.check_clock_interaction(page)
        self.assertEqual(completed, [200])

    def test_clock_and_log_with_incompatible_main_app(self):
        page = self.page()
        # A cached app that throws before its first render must not stop either section.
        page.route("**/app.js*", lambda route: route.fulfill(
            content_type="application/javascript",
            body='throw new Error("Incompatible app.js fixture");',
        ))
        self.check_clock_interaction(page)
        self.check_log(page, "ru")

    def test_encounter_plot_defaults_without_main_app(self):
        page = self.page()
        page.route("**/app.js*", lambda route: route.abort())
        self.visit(page, "en", "encounters")
        expect(page.locator("#minima")).to_be_visible()
        expect(page.locator("#minima circle:visible")).to_have_count(17)

    def test_encounter_plot_switches_objects(self):
        page = self.page()
        self.visit(page, "en", "encounters")
        expect(page.locator("#minima circle:visible")).to_have_count(17)
        eros = page.locator('[data-body="eros"]')
        eros.click()
        expect(eros).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#minima circle:visible")).to_have_count(5)

    def test_method_and_gpu_charts_render(self):
        page = self.page()
        self.visit(page, "ru", "method")
        for chart in ("#step-chart", "#clock-chart", ".gpu-chart"):
            with self.subTest(chart=chart):
                expect(page.locator(f"{chart} .bar-fill:visible").first).to_be_visible()


if __name__ == "__main__":
    unittest.main(verbosity=2)
