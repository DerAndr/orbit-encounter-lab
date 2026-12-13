"""Exercise the published research site using an isolated headless browser."""

import math
import hashlib
import json
import os
import re
import time
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


LOG_COPY_EN = (
    "Lab log",
    "News",
    "Checking the closest approach of Apophis",
)
SECTIONS_EN = {
    "turnover": "Force-model sensitivity of impact ensembles",
    "wave2": "Second-wave studies",
    "math": "Mathematical formulation",
    "flow": "Calculation flow",
}
LANGS = ("en", "ru", "de")
LOG_ROWS = 19
TRACE = "**/data/apophis-clock-trace.json*"
MODE_RESULTS = "**/data/ias15_modes_strict_result.json*"


class QuietHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        events = getattr(self.server, "access_events", None)
        if events is not None:
            events.append({
                "monotonic": time.perf_counter(),
                "message": format % args,
            })


class QuietServer(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, bind_and_activate=True):
        self.access_events = []
        super().__init__(server_address, RequestHandlerClass, bind_and_activate)

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exception(), (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class SiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = os.environ.get("ORBIT_TEST_SITE_URL")
        cls.http_server = None
        if not cls.base_url:
            docs = Path(__file__).resolve().parents[1] / "docs"
            server = QuietServer(
                ("127.0.0.1", 0), partial(QuietHandler, directory=docs)
            )
            cls.http_server = server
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

    def begin_clock_diagnostics(self, page, scenario):
        if not hasattr(self, "_clock_diagnostics"):
            self._clock_diagnostics = {}
        key = id(page)
        if key in self._clock_diagnostics:
            return self._clock_diagnostics[key]
        diag = {
            "scenario": scenario,
            "started_monotonic": time.perf_counter(),
            "trace_requests": [],
            "document_requests": [],
            "page_events": [],
            "server_access_start_index": (
                len(self.http_server.access_events) if self.http_server else None
            ),
            "console_errors": [],
            "page_errors": [],
            "render_states": [],
        }
        self._clock_diagnostics[key] = diag

        def trace_item(request):
            return "apophis-clock-trace.json" in request.url

        def on_request(request):
            if request.is_navigation_request():
                diag["document_requests"].append({
                    "event": "request",
                    "elapsed_ms": round(1000 * (time.perf_counter() - diag["started_monotonic"]), 3),
                    "url_path": request.url.split("?", 1)[0].rsplit("/", 1)[-1],
                    "resource_type": request.resource_type,
                    "status": None,
                    "failure": None,
                })
            if trace_item(request):
                diag["trace_requests"].append({
                    "event": "request",
                    "elapsed_ms": round(1000 * (time.perf_counter() - diag["started_monotonic"]), 3),
                    "url_path": request.url.split("?", 1)[0].rsplit("/", 1)[-1],
                    "status": None,
                    "failure": None,
                })

        def on_response(response):
            if response.request.is_navigation_request():
                item = next((entry for entry in reversed(diag["document_requests"])
                             if entry["status"] is None and entry["failure"] is None), None)
                if item is not None:
                    item["status"] = response.status
                    item["response_elapsed_ms"] = round(
                        1000 * (time.perf_counter() - diag["started_monotonic"]), 3
                    )
            if trace_item(response.request):
                item = next((entry for entry in reversed(diag["trace_requests"])
                             if entry["status"] is None and entry["failure"] is None), None)
                if item is not None:
                    item["status"] = response.status
                    item["response_elapsed_ms"] = round(
                        1000 * (time.perf_counter() - diag["started_monotonic"]), 3
                    )

        def on_request_failed(request):
            if request.is_navigation_request():
                item = next((entry for entry in reversed(diag["document_requests"])
                             if entry["status"] is None and entry["failure"] is None), None)
                if item is not None:
                    item["failure"] = request.failure
                    item["response_elapsed_ms"] = round(
                        1000 * (time.perf_counter() - diag["started_monotonic"]), 3
                    )
            if trace_item(request):
                item = next((entry for entry in reversed(diag["trace_requests"])
                             if entry["status"] is None and entry["failure"] is None), None)
                if item is None:
                    item = {"event": "request", "url_path": request.url.split("?", 1)[0].rsplit("/", 1)[-1]}
                    diag["trace_requests"].append(item)
                item["failure"] = request.failure
                item["response_elapsed_ms"] = round(
                    1000 * (time.perf_counter() - diag["started_monotonic"]), 3
                )

        page.on("request", on_request)
        page.on("response", on_response)
        page.on("requestfailed", on_request_failed)
        page.on("domcontentloaded", lambda: diag["page_events"].append({
            "event": "domcontentloaded",
            "elapsed_ms": round(1000 * (time.perf_counter() - diag["started_monotonic"]), 3),
        }))
        page.on("load", lambda: diag["page_events"].append({
            "event": "load",
            "elapsed_ms": round(1000 * (time.perf_counter() - diag["started_monotonic"]), 3),
        }))
        page.on("console", lambda message: diag["console_errors"].append(message.text)
                if message.type == "error" else None)
        page.on("pageerror", lambda error: diag["page_errors"].append(str(error)))
        self.addCleanup(self.emit_clock_diagnostics, diag)
        return diag

    def record_clock_render_state(self, page, diag, label):
        def visible(selector):
            try:
                return page.locator(selector).is_visible()
            except Exception as exc:
                return f"{type(exc).__name__}: {exc}"

        def enabled(selector):
            try:
                return page.locator(selector).is_enabled()
            except Exception as exc:
                return f"{type(exc).__name__}: {exc}"

        dynamic_visible = visible("#apophis-plot")
        if dynamic_visible is True:
            try:
                points = page.locator("#apophis-plot .clock-path").get_attribute("points", timeout=500) or ""
                point_count = len(points.split())
            except Exception as exc:
                points, point_count = "", f"{type(exc).__name__}: {exc}"
        else:
            points, point_count = "", 0
        try:
            zoom_aria_pressed = page.locator("#apophis-zoom").get_attribute("aria-pressed", timeout=500)
        except Exception as exc:
            zoom_aria_pressed = f"{type(exc).__name__}: {exc}"
        diag["render_states"].append({
            "label": label,
            "elapsed_ms": round(1000 * (time.perf_counter() - diag["started_monotonic"]), 3),
            "zoom_enabled": enabled("#apophis-zoom"),
            "zoom_aria_pressed": zoom_aria_pressed,
            "dynamic_plot_visible": dynamic_visible,
            "static_fallback_visible": visible("#apophis-static-plot"),
            "plot_point_count": point_count,
            "plot_points_sha256": hashlib.sha256(points.encode("utf-8")).hexdigest(),
        })

    def emit_clock_diagnostics(self, diag):
        diag["elapsed_ms"] = round(1000 * (time.perf_counter() - diag["started_monotonic"]), 3)
        if self.http_server and diag["server_access_start_index"] is not None:
            diag["server_access"] = [
                {
                    "elapsed_ms": round(
                        1000 * (event["monotonic"] - diag["started_monotonic"]), 3
                    ),
                    "message": event["message"],
                }
                for event in self.http_server.access_events[diag["server_access_start_index"]:]
            ]
        diag.pop("server_access_start_index", None)
        diag.pop("started_monotonic", None)
        if os.environ.get("ORBIT_CLOCK_DIAGNOSTICS") == "1":
            print("CLOCK_DIAGNOSTIC " + json.dumps(diag, sort_keys=True, ensure_ascii=True))

    def visit(self, page, lang, fragment, *, wait_until="load"):
        response = page.goto(f"{self.base_url}?lang={lang}#{fragment}", wait_until=wait_until)
        self.assertEqual(response.status, 200)
        return response

    def check_log(self, page, lang):
        title_span = page.locator(f"#lab-log-title span[lang='{lang}']")
        nav_span = page.locator("#lab-log-nav span")
        expect(title_span).to_be_visible()
        expect(nav_span).to_be_visible()
        self.assertTrue(title_span.inner_text().strip())
        expect(nav_span).to_have_text({"en": "News", "ru": "\u041d\u043e\u0432\u043e\u0441\u0442\u0438", "de": "Aktuelles"}[lang])
        for other in LANGS:
            if other != lang:
                expect(page.locator(f"#lab-log-title span[lang='{other}']")).to_be_hidden()
        expect(page.locator("#lab-log-nav")).to_have_attribute("href", "log.html")
        rows = page.locator("#versions .lab-log-list > li:visible")
        expect(rows).to_have_count(LOG_ROWS)
        lead = rows.first.get_by_role("heading", level=3)
        expect(lead).to_be_visible()
        expect(lead).to_have_text({
            "en": "Checking the closest approach of Apophis",
            "ru": re.compile(r"[\u0400-\u052f]"),
            "de": "\u00dcberpr\u00fcfung der Erdbegegnung von Apophis",
        }[lang], use_inner_text=True)
        if lang == "en":
            title, nav, first = LOG_COPY_EN
            expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
            expect(page.get_by_role("link", name=nav, exact=True)).to_have_attribute("href", "log.html")
            expect(rows.first.get_by_role("heading", name=first, exact=True)).to_be_visible()
        for row in rows.all():
            headings = row.get_by_role("heading", level=3)
            expect(headings).to_have_count(1)
            self.assertTrue(headings.inner_text().strip())
            self.assertTrue(any(text.strip() for text in row.locator("p:visible").all_inner_texts()))

    def check_sections(self, page, lang):
        for key, en_title in SECTIONS_EN.items():
            h2_span = page.locator(f"#{key}-title span[lang='{lang}']")
            expect(h2_span).to_be_visible()
            self.assertTrue(h2_span.inner_text().strip())
            for other in LANGS:
                if other != lang:
                    expect(page.locator(f"#{key}-title span[lang='{other}']")).to_be_hidden()
            if lang == "en":
                expect(page.get_by_role("heading", name=en_title, exact=True, level=2)).to_be_visible()
        expect(page.locator("#turnover table:visible")).to_have_count(7)
        expect(page.locator("#wave2 table")).to_have_count(11)
        expect(page.locator("#wave2 table:visible")).to_have_count(10)
        historical = page.locator("#wave2 details.historical-d1-table")
        expect(historical.locator("summary")).to_be_visible()
        expect(historical.locator("table")).to_be_hidden()
        historical.locator("summary").click()
        expect(historical.locator("tbody tr:visible")).to_have_count(10)
        historical.locator("summary").click()
        expect(historical.locator("table")).to_be_hidden()
        update = page.locator("#wave2 #two-way-radar-update")
        expect(update).to_be_visible()
        rows = update.locator("tbody tr:visible")
        expect(rows).to_have_count(10)
        for index, value in enumerate(("+0.936", "-2.511", "-0.402"), start=7):
            cell = rows.nth(index).locator("td").nth(6)
            expect(cell.locator(f"[lang='{lang}']")).to_be_visible()
            self.assertEqual(cell.inner_text().strip().replace(",", ".").replace("−", "-"), value)
        expect(update.locator("a[href='data/wave2-studies-two-way.json']:visible")).to_have_count(1)
        expect(page.locator("#math .formula-row:visible")).to_have_count(14)
        expect(page.locator("#math math")).not_to_have_count(0)
        expect(page.locator("#flow .flow-diagram svg:visible")).to_have_count(1)
        expect(page.locator("#flow table:visible")).to_have_count(1)
        expect(page.locator("#flow .flow-stage:visible")).to_have_count(26)
        for table in page.locator("#turnover table:visible, #wave2 table:visible").all():
            self.assertGreater(table.locator("tbody tr").count(), 0)
            self.assertEqual(table.locator("thead th").count() > 1, True)
        for stage in page.locator("#flow .flow-stage:visible").all():
            self.assertGreater(stage.locator(".flow-mods li").count(), 0)
            self.assertTrue(stage.get_by_role("heading", level=4).inner_text().strip())
        for nav in ("#turnover", "#wave2"):
            expect(page.locator(f".study-index a[href='{nav}']")).to_have_count(1)
        for nav in ("#math", "#flow"):
            expect(page.locator(f".study-nav a[href='{nav}']")).to_have_count(1)

    def test_hazard_opening_and_navigation_without_javascript(self):
        page = self.page(java_script_enabled=False, viewport={"width": 320, "height": 844})
        self.visit(page, "en", "main")
        expect(page.get_by_role("heading", level=1, name="Asteroid impact hazard")).to_be_visible()
        hero = page.locator(".hero")
        expect(hero.get_by_role("link", name="Calculations", exact=True)).to_have_attribute("href", "calculations.html")
        expect(hero.get_by_role("link", name="Asteroid catalog", exact=True)).to_have_attribute("href", "asteroids.html")
        expect(hero.locator("time")).to_have_attribute("datetime", "2029-04-13")
        expect(hero.locator(".encounter-range")).to_contain_text("38,011")
        self.assertGreater(hero.locator("img").evaluate("img => img.naturalWidth"), 0)
        data = page.request.get(f"{self.base_url}data/apophis-flyby-2029.json")
        self.assertEqual(data.status, 200)
        trajectory = data.json()
        self.assertAlmostEqual(trajectory["minimum_geocentric_distance_km"], 38011.45352201563, places=5)
        self.assertEqual(trajectory["samples"][48][0], 0)
        expect(page.locator("#milestones time")).to_have_count(3)
        expect(page.locator("#results")).to_contain_text("2013 GM3")
        expect(page.locator("#results")).to_contain_text("2022 SX55")
        self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), 320)
        hero.get_by_role("link", name="Calculations", exact=True).click()
        expect(page).to_have_url(re.compile(r"calculations\.html$"))
        expect(page.locator("#satellites")).to_contain_text("NASA CARA")

    def test_hazard_opening_language_switch(self):
        page = self.page()
        self.visit(page, "en", "main")
        hero = page.locator(".hero")
        image = hero.locator("img")
        english_alt = image.get_attribute("alt")
        for lang in ("ru", "de", "en"):
            page.locator("#lang").select_option(lang)
            expect(hero.locator(f"h1 span[lang='{lang}']")).to_be_visible()
            for other in LANGS:
                if other != lang:
                    expect(hero.locator(f"h1 span[lang='{other}']")).to_be_hidden()
            if lang == "en":
                expect(image).to_have_attribute("alt", english_alt)
            else:
                expect(image).not_to_have_attribute("alt", english_alt)
            expect(image).to_have_accessible_name(image.get_attribute("alt"))

    def test_site_and_language_versions_without_javascript(self):
        page = self.page(java_script_enabled=False)
        self.visit(page, "en", "site-release")
        release = page.locator("#site-release")
        expect(release.locator("summary data")).to_have_attribute("value", re.compile(r"^\d+\.\d+\.\d+$"))
        expect(release.locator("summary data")).to_have_text("1.14.0")
        release.locator("summary").click()
        rows = release.locator("tbody tr")
        expect(rows).to_have_count(3)
        english = int(release.locator("tr[data-edition='en'] td data").first.get_attribute("value"))
        for locale in LANGS:
            row = release.locator(f"tr[data-edition='{locale}']")
            values = row.locator("data")
            expect(values).to_have_count(2)
            numbers = values.all_text_contents()
            for value, number in zip(values.all(), numbers):
                expect(value).to_have_attribute("value", number)
            revision, source = map(int, numbers)
            self.assertEqual((revision, source), (18, 18))
            self.assertEqual(source, english)

    def test_german_terminology_and_version_label(self):
        page = self.page()
        self.visit(page, "de", "wave2")
        expect(page.locator("#wave2").get_by_role("heading", name=re.compile("Bernstein-Schranken"))).to_be_visible()
        expect(page.locator("#site-release summary")).to_contain_text("Website-Version", use_inner_text=True)

    def test_new_sections_direct_links_and_language_switch(self):
        page = self.page()
        for lang in LANGS:
            with self.subTest(lang=lang):
                self.visit(page, lang, "turnover")
                self.check_sections(page, lang)
        for lang in ("de", "ru", "en"):
            page.locator("#lang").select_option(lang)
            expect(page).to_have_url(re.compile(rf"\?lang={lang}#turnover$"))
            self.check_sections(page, lang)

    def test_new_sections_without_javascript_and_main_app(self):
        page = self.page(java_script_enabled=False)
        self.visit(page, "ru", "flow")
        self.check_sections(page, "en")
        page = self.page()
        page.route("**/app.js*", lambda route: route.abort())
        page.route("**/apophis-clock.js*", lambda route: route.abort())
        self.visit(page, "de", "math")
        self.check_sections(page, "de")

    def test_turnover_data_link_is_served(self):
        page = self.page()
        self.visit(page, "en", "turnover")
        for fname in ("turnover-studies.json", "wave2-studies.json"):
            response = page.request.get(f"{self.base_url}data/{fname}")
            self.assertEqual(response.status, 200)
            self.assertEqual(response.json()["schema_version"], 1)
        response = page.request.get(f"{self.base_url}data/wave2-studies-two-way.json")
        self.assertEqual(response.status, 200)
        archive = response.json()
        self.assertEqual(archive["schema_version"], 2)
        self.assertEqual(archive["radar_identity"]["model"], "two-way-geometric")
        self.assertEqual(archive["radar_identity"]["review_status"], "review_required")

    def test_minimum_distance_comparison_against_archives(self):
        page = self.page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        for lang in LANGS:
            with self.subTest(lang=lang):
                page.goto(f"{self.base_url}log.html?lang={lang}")
                page.locator("#encounter-accuracy a").click()
                expect(page).to_have_url(re.compile(rf"methods\.html\?lang={lang}#distance-variation$"))
                expect(page.locator("#distance-variation math")).to_have_count(3)
                study = page.locator("#step-comparison")
                expect(study.locator("h3 span:visible")).to_have_attribute("lang", lang)
                expect(study.locator("tbody tr")).to_have_count(2)
                self.assertEqual(study.locator("time").evaluate_all(
                    "nodes => nodes.map(n => n.dateTime)"), ["2028-11-25", "2029-04-20"])
                self.assertTrue(study.evaluate("el => el.scrollWidth <= el.clientWidth"))
                archives = [page.request.get(self.base_url + a.get_attribute("href")).json()
                            for a in study.locator("a").all()]
                early = archives[0]["objects"]["Apophis"]["refinement_pairs"]["local/J2000"]
                late = archives[1]["minus_fixed_45min"]["fixed_22_5min"]
                # The first archive stores coarse minus fine. Show fine minus coarse in mm.
                values = (-early["split_time_encounters"][-1]["distance_m"] * 1000,
                          late["encounters"][-1]["distance_m"] * 1000)
                for cell, value in zip(study.locator("tbody td:last-child").all(), values, strict=True):
                    expected = f"{value:+.3f}"
                    self.assertEqual(cell.inner_text().strip(), expected if lang == "en"
                                     else expected.replace(".", ","))

    def test_log_direct_links_and_language_switch(self):
        page = self.page()
        for lang in LANGS:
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
        diag = self.begin_clock_diagnostics(page, "interactive")
        self.visit(page, "ru", "apophis-clock", wait_until="domcontentloaded")
        self.record_clock_render_state(page, diag, "after-navigation")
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
        self.record_clock_render_state(page, diag, "after-zoom")

    def check_clock_fallback(self, page):
        diag = self.begin_clock_diagnostics(page, "fallback")
        image = page.locator("#apophis-static-plot")
        expect(image).to_be_visible()
        expect(image).to_have_js_property("complete", True)
        self.assertGreater(image.evaluate("(image) => image.naturalWidth"), 0)
        expect(page.locator("#apophis-plot")).to_be_hidden()
        expect(page.locator("#apophis-zoom")).to_be_disabled()
        self.record_clock_render_state(page, diag, "fallback-asserted")

    def test_clock_without_javascript(self):
        page = self.page(java_script_enabled=False)
        self.begin_clock_diagnostics(page, "javascript-disabled")
        self.visit(page, "ru", "apophis-clock")
        self.check_clock_fallback(page)

    def test_clock_with_failed_trace(self):
        page = self.page()
        diag = self.begin_clock_diagnostics(page, "trace-failure")
        page.route(TRACE, lambda route: route.abort())
        with page.expect_event("requestfailed", predicate=lambda request: "apophis-clock-trace.json" in request.url):
            self.visit(page, "ru", "apophis-clock")
        self.check_clock_fallback(page)
        self.assertTrue(diag["trace_requests"])
        self.assertTrue(diag["trace_requests"][-1]["failure"])
        self.check_log(page, "ru")

    def test_clock_renders_after_a_controlled_delayed_trace(self):
        page = self.page()
        diag = self.begin_clock_diagnostics(page, "controlled-delay")

        def delay_trace(route):
            response = route.fetch()
            page.wait_for_timeout(300)
            route.fulfill(response=response)

        page.route(TRACE, delay_trace)
        self.check_clock_interaction(page)
        trace = next(item for item in diag["trace_requests"] if item["status"] == 200)
        self.assertGreaterEqual(
            trace["response_elapsed_ms"] - trace["elapsed_ms"], 250.0
        )

    def test_clock_interaction_before_a_controlled_delayed_static_asset_load(self):
        page = self.page()
        diag = self.begin_clock_diagnostics(page, "delayed-static-asset")

        # Keep the unrelated image pending until zoom succeeds, regardless of CPU load.
        held_images = []
        page.route("**/apophis-flyby-2029.png", lambda route: held_images.append(route))
        try:
            self.check_clock_interaction(page)
            self.assertEqual(len(held_images), 1)
            self.assertFalse(any(event["event"] == "load" for event in diag["page_events"]))
            self.assertTrue(any(
                item["status"] == 200 and item["url_path"] == "apophis-clock-trace.json"
                for item in diag["trace_requests"]
            ))
        finally:
            for image_request in held_images:
                image_request.continue_()
        page.wait_for_load_state("load", timeout=5000)
        self.assertTrue(any(event["event"] == "load" for event in diag["page_events"]))

    def test_clock_without_main_app_or_mode_results(self):
        page = self.page()
        page.route("**/app.js*", lambda route: route.abort())
        page.route(MODE_RESULTS, lambda route: route.abort())
        self.check_clock_interaction(page)

    def test_clock_trace_arrives_before_main_app(self):
        page = self.page()
        completed = []
        pending_app = []
        trace_finished_at = []
        app_responded_at = []

        def release_app_on_trace(request):
            if "apophis-clock-trace.json" not in request.url:
                return
            response = request.response()
            completed.append(response.status if response else None)
            trace_finished_at.append(time.perf_counter())
            if pending_app:
                pending_app.pop().continue_()

        def release_app_after_trace(route):
            if completed:
                route.continue_()
            else:
                pending_app.append(route)

        diag = self.begin_clock_diagnostics(page, "trace-before-main-app")
        page.set_default_navigation_timeout(7000)
        page.on("requestfinished", release_app_on_trace)
        page.on(
            "response",
            lambda response: app_responded_at.append(time.perf_counter())
            if "app.js" in response.url else None,
        )
        page.route("**/app.js*", release_app_after_trace)
        self.check_clock_interaction(page)
        self.assertEqual(completed, [200])
        self.assertEqual(len(app_responded_at), 1)
        self.assertLessEqual(trace_finished_at[0], app_responded_at[0])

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

    def test_english_comparison_captions_and_no_javascript_fallbacks(self):
        page = self.page()
        self.visit(page, "en", "method")
        step_caption = page.locator('#method [data-text="stepCaption"]')
        expect(step_caption).to_contain_text("loose minus tight was \u221228.144 m")
        expect(step_caption).to_contain_text("Tight minus the fixed 45-minute run was \u22121.618 m")
        expect(step_caption).to_contain_text("10\u207b\u2075 m and 10\u207b\u2076 mm/s")
        clock_text = page.locator('#method [data-text="clockText"]')
        expect(clock_text).to_contain_text("J2000 origin minus 2029-encounter origin")
        expect(clock_text).to_contain_text("With one FP64 number")
        expect(clock_text).to_contain_text("two-part FP64 time")
        clock_caption = page.locator('#method [data-text="clockCaption"]')
        expect(clock_caption).to_contain_text("JD 2459215.5 TDB")
        expect(clock_caption).to_contain_text("0.000 m and 0.000 s")
        expect(clock_caption).to_contain_text("+373.2 m")
        expect(page.locator('#method [data-text="rootTest"]')).to_contain_text(
            "The completeness check here covers this synthetic case"
        )
        expect(page.locator('#method [data-text="locCaption"]')).to_contain_text(
            "5 Eros minima over 332 accepted steps and 17 Apophis minima over 86,443 steps"
        )

        no_js = self.page(java_script_enabled=False)
        self.visit(no_js, "en", "method")
        expect(no_js.locator('#method [data-text="stepCaption"]')).to_contain_text("\u221228.144 m")
        expect(no_js.locator('#method [data-text="clockCaption"]')).to_contain_text("0.000 m and 0.000 s")
        expect(no_js.locator('#method [data-text="rootTest"]')).to_contain_text("covers this synthetic case")

        self.visit(page, "ru", "method")
        expect(page.locator('#method [data-text="stepCaption"]')).to_contain_text("\u221228,144 \u043c")
        expect(page.locator('#method [data-text="stepCaption"]')).to_contain_text("\u22121,618 \u043c")
        expect(page.locator('#method [data-text="clockCaption"]')).to_contain_text("0,000")
        expect(page.locator('#method [data-text="clockCaption"]')).to_contain_text("+373,2")
        expect(page.locator('#method [data-text="locCaption"]')).to_contain_text("86 443")
        expect(page.locator('#method [data-text="rootTest"]')).to_contain_text("0,5201")

        self.visit(page, "de", "method")
        expect(page.locator('#method [data-text="stepCaption"]')).to_contain_text("\u221228,144 m")
        expect(page.locator('#method [data-text="stepCaption"]')).to_contain_text("\u22121,618 m")
        expect(page.locator('#method [data-text="clockText"]')).to_contain_text(
            "Zeitursprung J2000 minus 14. April 2029"
        )
        expect(page.locator('#method [data-text="clockCaption"]')).to_contain_text("0,000 m und 0,000 s")
        expect(page.locator('#method [data-text="clockCaption"]')).to_contain_text("+373,2 m")
        expect(page.locator('#method [data-text="locCaption"]')).to_contain_text("17 Apophis-Minima")
        expect(page.locator('#method [data-text="locCaption"]')).to_contain_text("443 Schritten")
        expect(page.locator('#method [data-text="rootTest"]')).to_contain_text("gilt f\u00fcr diesen synthetischen Fall")

    def test_bernstein_example_and_apophis_sources(self):
        page = self.page()
        self.visit(page, "en", "math")
        page.locator("#math .apo-jump").click()
        panel = page.locator("#wave2 #d4-example")
        expect(panel).to_be_visible()
        panel.locator("summary").first.press("Enter")
        expect(panel.locator("svg:visible")).to_have_count(6)
        examples = panel.locator("pre code").all_text_contents()
        self.assertEqual(len(examples), 2)
        for width in (320, 360, 1200):
            page.set_viewport_size({"width": width, "height": 800})
            for lang in ("ru", "de", "en"):
                page.locator("#lang").select_option(lang)
                expect(panel.locator("summary").first.locator("span:visible")).to_have_attribute("lang", lang)
                expect(panel.locator("h4:visible")).to_have_count(5)
                self.assertEqual(panel.locator("pre code").all_text_contents(), examples)
                self.assertTrue(panel.evaluate("el => el.scrollWidth <= el.clientWidth + 1"))
                sep = "." if lang == "en" else ","
                expect(page.locator('[data-text="stepText"]')).to_contain_text("+0" + sep + "238")
                expect(page.locator('[data-text="clockText"]')).to_contain_text("\u221268" + sep + "503")
                expect(page.locator('[data-text="clockCaption"]')).to_contain_text("+373" + sep + "208")
                expect(page.locator("#math .apo-jump")).to_have_count(1)
        expect(page.locator('#apophis-ephemeris a[href*="151754"]')).to_have_count(1)
        expect(page.locator('#apophis-ephemeris a[href*="de440_and_de441"]')).to_have_count(1)
        expect(page.locator('#math math').filter(has_text="minb\u03b1\u2264s")).to_have_count(1)
        page.goto(self.base_url + "methods.html?lang=de#flow")
        page.locator("#flow .apo-jump").click()
        expect(page.locator("#wave2 #d4-example")).to_be_visible()
        expect(page.locator("html")).to_have_attribute("lang", "de")
        static = self.page(java_script_enabled=False)
        self.visit(static, "en", "d4-example")
        expect(static.locator("#d4-example summary").first).to_contain_text("two orbits")
        expect(static.locator('[data-text="forceText"]')).to_contain_text("11 sources")
        expect(static.locator('[data-text="stepText"]')).to_contain_text("+0.238 mm")
        expect(static.locator('[data-text="clockText"]')).to_contain_text("0.000 m")

    def test_paginated_research_navigation_and_language(self):
        page = self.page(viewport={"width": 360, "height": 780})
        page.goto(f"{self.base_url}?lang=ru")
        expect(page.locator("#latest")).to_be_visible()
        expect(page.locator("#turnover")).to_be_hidden()
        page.locator('#latest a[href="optical.html"]').click()
        expect(page).to_have_url(re.compile(r"optical\.html\?lang=ru$"))
        expect(page.locator("html")).to_have_attribute("lang", "ru")
        expect(page.locator("main table tbody tr")).to_have_count(4)
        expect(page.locator("main table thead th").first).not_to_have_text("Object")
        self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), 360)
        page.locator('header a[href="methods.html"]').click()
        expect(page).to_have_url(re.compile(r"methods\.html\?lang=ru$"))
        expect(page.locator("#math")).to_be_visible()
        expect(page.locator("#turnover")).to_have_count(0)
        expect(page.locator("#step-chart .bar-fill").first).to_be_visible()
        page.locator('header a[href="data.html"]').click()
        page.locator('main a[href="archive.html"]').click()
        expect(page.locator("#wave2")).to_be_visible()
        expect(page.locator("#math")).to_have_count(0)
        expect(page.locator('header a[aria-current="location"]')).to_have_attribute("href", "data.html")

    def test_primary_navigation_catalog_and_satellite_section(self):
        page = self.page(viewport={"width": 360, "height": 780})
        page.goto(self.base_url)
        nav = page.locator(".primary-nav")
        expect(nav.get_by_role("link")).to_have_text(
            ["Home", "Calculations", "Methods", "Asteroids", "Details", "News"]
        )
        nav.get_by_role("link", name="Calculations").click()
        expect(page.locator("#asteroid-calculations").get_by_role("link", name="Optical orbit prediction")).to_be_visible()
        expect(page.locator("#satellites")).to_contain_text("Independent quadrature reproduced")
        nav.get_by_role("link", name="Asteroids").click()
        catalog = page.locator(".catalog-list")
        expect(catalog.get_by_role("heading", level=2)).to_have_count(6)
        expect(catalog.locator('a[href="2022-sx55.html"]')).to_be_visible()
        catalog.get_by_role("link", name="433 Eros").click()
        expect(page).to_have_url(re.compile(r"eros\.html\?lang=en$"))
        expect(nav.locator('a[aria-current="location"]')).to_have_text("Asteroids")
        page.locator('main a[href*="body=eros"]').click()
        expect(page.locator('[data-body="eros"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#minima circle:visible")).to_have_count(5)
        self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), 360)

    def test_asteroid_pages_link_figures_tables_and_sources(self):
        page = self.page(java_script_enabled=False)
        page.goto(f"{self.base_url}asteroids.html")
        objects = {
            "eros.html": ("433 Eros", "eros-minima.csv", "eros_sbdb.json"),
            "apophis.html": ("99942 Apophis", "apophis-minima.csv", "apophis_sbdb.json"),
            "2013-gm3.html": ("2013 GM3", "gm3-optical-exposures.csv", "2013_GM3_ades.json"),
            "2022-sx55.html": ("2022 SX55", "sx55-ensemble.csv", "turnover-studies.json"),
            "2024-yr4.html": ("2024 YR4", "yr4-optical-exposures.csv", "K24YE0.html"),
            "2026-os.html": ("2026 OS", "os2026-ensemble.csv", "2026_OS_sbdb.json"),
        }
        links = page.locator(".catalog-list h2 a")
        self.assertEqual({a.get_attribute("href") for a in links.all()}, set(objects))
        for path, (name, dataset, source) in objects.items():
            with self.subTest(object=name):
                response = page.goto(f"{self.base_url}{path}")
                self.assertEqual(response.status, 200)
                expect(page.get_by_role("heading", level=1)).to_have_text(name)
                sections = page.locator(".object-study > section")
                self.assertEqual([section.get_attribute("id") for section in sections.all()],
                                 ["overview", "figures", "results", "sources"])
                expect(page.locator(".object-contents a")).to_have_text(
                    ["Overview", "Figures", "Results", "Data and sources"]
                )
                expect(page.locator("#results table tbody tr").first).to_be_visible()
                expect(page.locator('#sources a[href$="' + source + '"]')).to_be_visible()
                img = page.locator("main figure img").first
                expect(img).to_have_js_property("complete", True)
                self.assertGreater(img.evaluate("img => img.naturalWidth"), 0)
                fig_data = page.locator(f'main figure a[href$="{dataset}"]')
                expect(fig_data).to_be_visible()
                self.assertEqual(page.request.get(self.base_url + fig_data.get_attribute("href")).status, 200)

    def test_home_release_and_flyby_scales(self):
        page = self.page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        for lang, lunar_distance in (("en", "384,400"), ("ru", "384 400"), ("de", "384.400")):
            self.visit(page, lang, "latest")
            update = page.locator("#latest")
            expect(update.locator("time")).to_have_attribute("datetime", "2026-12-14")
            self.assertTrue(update.evaluate(
                """element => Boolean(element.compareDocumentPosition(
                    document.getElementById("asteroid-carousel")
                ) & Node.DOCUMENT_POSITION_FOLLOWING)"""
            ))
            page.locator('.flyby a[href="#orbit-scales"]').click()
            scales = page.locator("#orbit-scales")
            expect(scales.locator("tbody tr")).to_have_count(6)
            measured = scales.locator("tbody tr").last.locator("td").inner_text()
            self.assertEqual(re.sub(r"\s", " ", measured), lunar_distance)
            expect(scales.locator("canvas")).to_be_visible(timeout=10000)
            expect(scales.locator("[data-flyby-earth]")).to_contain_text(re.compile(r"38\D011"))
            expect(scales.locator("[data-flyby-static]")).to_be_hidden()
            expect(page.locator("#turnover")).to_be_hidden()
            dataset = page.request.get(f"{self.base_url}data/apophis-orbit-scales/distances.csv")
            self.assertTrue(dataset.ok)
            self.assertEqual(len(dataset.text().splitlines()), 7)
            self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), 390)

    def test_interactive_flyby_time_zoom_and_distances(self):
        page = self.page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        self.visit(page, "en", "orbit-scales")
        view = page.locator("[data-flyby-interactive]")
        canvas = view.locator("canvas")
        slider = view.locator("#flyby-time")
        zoom = view.locator("#flyby-zoom")
        expect(view).to_be_visible()
        expect(view.locator("[data-flyby-inside-geo]")).to_be_visible()
        initial = canvas.evaluate("(canvas) => canvas.toDataURL()")
        slider.press("End")
        expect(slider).to_have_attribute("aria-valuetext", re.compile(r"\+240"))
        expect(view.locator("[data-flyby-outside-geo]")).to_be_visible()
        self.assertNotEqual(initial, canvas.evaluate("(canvas) => canvas.toDataURL()"))
        response = page.request.get(f"{self.base_url}data/apophis-orbit-scales/ephemeris.json")
        self.assertEqual(response.status, 200)
        _, ax, ay, az, mx, my, mz = response.json()["samples"][-1]
        expect(view.locator("[data-flyby-earth]")).to_contain_text(f"{math.hypot(ax, ay, az):,.0f}")
        expect(view.locator("[data-flyby-moon]")).to_contain_text(f"{math.dist((ax, ay, az), (mx, my, mz)):,.0f}")
        zoom.select_option("near")
        expect(view.locator("[data-flyby-outside]")).to_be_visible()
        before = canvas.evaluate("(canvas) => canvas.toDataURL()")
        zoom.select_option("moon")
        expect(view.locator("[data-flyby-outside]")).to_be_hidden()
        self.assertNotEqual(before, canvas.evaluate("(canvas) => canvas.toDataURL()"))
        page.locator("#lang").select_option("ru")
        expect(zoom).to_have_value("moon")
        expect(slider).to_have_value("240")
        view.locator("[data-flyby-reset]").click()
        expect(slider).to_have_value("0")
        expect(view.locator("[data-flyby-inside-geo]")).to_be_visible()

    def test_interactive_flyby_playback_and_camera(self):
        page = self.page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        self.visit(page, "en", "orbit-scales")
        view = page.locator("[data-flyby-interactive]")
        canvas = view.locator("canvas")
        slider = view.locator("#flyby-time")
        play = view.locator("[data-flyby-play]")
        expect(view.locator("[data-flyby-equator]")).to_contain_text("+18,328")
        expect(view.locator("[data-flyby-credit]")).to_be_visible()
        start = canvas.evaluate("(canvas) => canvas.toDataURL()")
        canvas.press("ArrowRight")
        self.assertNotEqual(start, canvas.evaluate("(canvas) => canvas.toDataURL()"))
        view.locator("[data-flyby-camera]").click()
        self.assertEqual(start, canvas.evaluate("(canvas) => canvas.toDataURL()"))

        page.clock.install()
        play.click()
        expect(play).to_have_text("Pause", use_inner_text=True)
        page.clock.run_for(420)
        slow = int(slider.input_value())
        self.assertGreater(slow, -240)
        play.click()
        paused = slider.input_value()
        page.clock.run_for(350)
        expect(slider).to_have_value(paused)
        view.locator("[data-flyby-reset]").click()
        view.locator("#flyby-speed").select_option("4")
        play.click()
        page.clock.run_for(420)
        self.assertGreater(int(slider.input_value()), slow + 10)
        page.clock.run_for(6100)
        expect(slider).to_have_value("240")
        expect(play).to_have_text("Play", use_inner_text=True)

    def test_flyby_geometry_and_camera_presets(self):
        page = self.page()
        self.visit(page, "en", "orbit-scales")
        view = page.locator("[data-flyby-interactive]")
        canvas = view.locator("canvas")
        expect(view.locator("[data-flyby-credit]")).to_be_visible()
        expect(view.locator("[data-flyby-epoch]")).to_have_text("2029-04-13 21:46:13 TDB")
        expect(view.locator("[data-flyby-gap]")).to_contain_text("20,359")
        initial = view.locator("dd").all_text_contents()
        view.locator("[data-flyby-pole]").click()
        expect(view.locator("[data-flyby-pole]")).to_have_attribute("aria-pressed", "true")
        view.locator("[data-flyby-side]").click()
        expect(view.locator("[data-flyby-measure]")).to_be_visible()
        view.locator('[data-orbit="geo"]').uncheck()
        expect(view.locator("[data-flyby-measure]")).to_be_hidden()
        view.locator('[data-orbit="geo"]').check()
        canvas.press("ArrowUp")
        expect(view.locator("[data-flyby-side]")).to_have_attribute("aria-pressed", "false")
        canvas.press("=")
        expect(view.locator("#flyby-zoom")).to_have_value("globe")
        before = canvas.evaluate("node => node.toDataURL()")
        canvas.press("ArrowRight")
        self.assertNotEqual(before, canvas.evaluate("node => node.toDataURL()"))
        self.assertEqual(view.locator("dd").all_text_contents(), initial)
        canvas.press("-")
        canvas.press("Home")
        data = page.request.get(self.base_url + "data/apophis-orbit-scales/ephemeris.json").json()
        geo = next(row for row in data["reference_orbits"] if row["family"] == "geo")
        # Compare readings with the archive, independently projecting onto the GEO basis.
        readings = view.evaluate("""v => {
            const slider = v.querySelector("#flyby-time");
            return Array.from({length: 481}, (_, i) => {
                slider.value = i - 240;
                slider.dispatchEvent(new Event('input'));
                return Array.from(v.querySelectorAll('dd'), d =>
                    parseInt(d.textContent.replaceAll(',', '').replace('−', '-'), 10));
            });
        }""")
        rows = data["samples"]
        for i, values in enumerate(readings):
            minute = i - 240
            start = min(max(i // 5 - 1, 0), len(rows) - 4)
            stencil = rows[start:start + 4]
            weights = [math.prod((minute - b[0]) / (a[0] - b[0]) for b in stencil if b != a)
                       for a in stencil]
            xyz = [sum(w * row[j] for w, row in zip(weights, stencil)) for j in range(1, 7)]
            a, moon = xyz[:3], xyz[3:]
            angle = math.atan2(sum(x * y for x, y in zip(a, geo["v"])),
                               sum(x * y for x, y in zip(a, geo["u"])))
            nearest = [geo["radius_km"] * (x * math.cos(angle) + y * math.sin(angle))
                       for x, y in zip(geo["u"], geo["v"])]
            self.assertEqual(values[0], round(math.hypot(*a)), minute)
            self.assertEqual(values[1], round(math.dist(a, moon)), minute)
            normal = [geo["u"][j-2] * geo["v"][j-1] - geo["u"][j-1] * geo["v"][j-2]
                      for j in range(3)]
            self.assertEqual(values[2], round(sum(x * n for x, n in zip(a, normal))), minute)
            self.assertEqual(values[3], round(math.dist(a, nearest)), minute)

    def test_satellite_snapshot_and_apophis_projection_switch(self):
        page = self.page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        self.visit(page, "en", "satellite-snapshot")
        section = page.locator("#satellite-snapshot")
        viewer = section.locator("[data-sat-snapshot]")
        canvas = viewer.locator("canvas")
        expect(viewer).to_be_visible(timeout=15000)
        expect(section.locator("time").first).to_have_attribute("datetime", "2026-12-11T18:00:00Z")
        group = viewer.locator("#sat-snapshot-group")
        picker = viewer.locator("#sat-snapshot-object")
        expect(picker.locator("option")).to_have_count(72)
        picker.select_option("67854")
        expect(viewer.locator("[data-sat-name]")).to_have_text("STARLINK-36608")
        expect(section.locator("[data-sat-distance]")).to_have_text("6,844.6")
        expect(viewer.locator("[data-sat-hidden]")).to_be_hidden()
        expect(viewer.locator("[data-sat-dashes]")).to_be_visible()
        expect(viewer.locator("[data-sat-credit]")).to_be_visible()
        def surface_patch():
            return canvas.evaluate("""node => {
                const pixels = node.getContext("2d").getImageData(
                    node.width / 2 - 16, node.height / 2 - 16, 32, 32
                );
                return Array.from(new Uint32Array(pixels.data.buffer));
            }""")

        initial_patch = surface_patch()
        self.assertGreater(len(set(initial_patch)), 100)
        canvas.press("ArrowRight")
        self.assertNotEqual(initial_patch, surface_patch())
        viewer.locator("[data-sat-camera-reset]").click()
        self.assertEqual(initial_patch, surface_patch())
        self.assertTrue(canvas.evaluate("""canvas => {
            const key = document.querySelector(".sat-selection");
            const color = getComputedStyle(key, "::before").backgroundColor;
            const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
            for (let i = 0; i < pixels.length; i += 4) {
                if (pixels[i + 3] === 255 &&
                    `rgb(${pixels[i]}, ${pixels[i+1]}, ${pixels[i+2]})` === color) return true;
            }
            return false;
        }"""))
        group.select_option("glo-ops")
        expect(picker.locator("option")).to_have_count(25)
        glyphs = canvas.evaluate("(canvas) => canvas.toDataURL()")
        viewer.locator("#sat-snapshot-mode").select_option("2d")
        expect(viewer.locator("[data-sat-camera]")).to_be_hidden()
        expect(viewer.locator("[data-sat-dashes]")).to_be_hidden()
        expect(viewer.locator("[data-sat-credit]")).to_be_hidden()
        expect(viewer.locator("[data-sat-hidden]")).to_be_hidden()
        self.assertNotEqual(glyphs, canvas.evaluate("(canvas) => canvas.toDataURL()"))
        response = page.request.get(f"{self.base_url}data/satellite-snapshot/snapshot.json")
        self.assertEqual(response.status, 200)
        data = response.json()
        self.assertEqual(data["frame"], "TEME")
        self.assertEqual(data["epoch_utc"], "2026-12-11T18:00:00+00:00")
        self.assertEqual(len(data["satellites"]), 178)
        selected = next(row for row in data["satellites"] if str(row["id"]) == picker.input_value())
        expect(viewer.locator("[data-sat-name]")).to_have_text(selected["name"])
        distances = {group_id: [math.hypot(*row["xyz_km"]) for row in data["satellites"]
                                if row["group"] == group_id] for group_id in ("starlink", "gps-ops")}
        self.assertGreater(min(distances["gps-ops"]) / max(distances["starlink"]), 3.75)
        self.assertLess(max(distances["gps-ops"]) / min(distances["starlink"]), 4.25)
        self.assertEqual(selected["xyz_km"], selected["orbit_xyz_km"][32])
        for axis in "XYZ":
            expect(section.locator("[data-sat-coordinates]")).to_contain_text(axis)
        expect(section.locator("[data-sat-epoch]")).to_have_attribute("datetime", selected["element_epoch_utc"])
        self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
        section.locator('a[href="#orbit-scales"]').click()
        flyby = page.locator("[data-flyby-interactive]")
        flyby.locator("#flyby-mode").select_option("2d")
        expect(flyby.locator(".flyby-camera")).to_be_hidden()
        expect(flyby.locator("[data-flyby-earth]")).to_contain_text("38,011")
        expect(page.locator("#turnover")).to_be_hidden()

    def test_interactive_flyby_keeps_static_fallback(self):
        page = self.page()
        page.route("**/apophis-orbit-scales/ephemeris.json*", lambda route: route.abort())
        self.visit(page, "en", "orbit-scales")
        canvas = page.locator("#orbit-scales canvas")
        figure = page.locator("[data-flyby-static]")
        expect(figure).to_be_visible()
        expect(canvas).to_be_hidden()
        figure.scroll_into_view_if_needed()
        image = figure.locator("img")
        expect(image).to_have_js_property("complete", True)
        self.assertGreater(image.evaluate("(img) => img.naturalWidth"), 0)

    def test_research_figures_and_tables_without_javascript(self):
        page = self.page(java_script_enabled=False)
        for filename, image_count in (("optical", 2), ("returns", 1), ("validation", 1)):
            with self.subTest(page=filename):
                response = page.goto(f"{self.base_url}{filename}.html")
                self.assertEqual(response.status, 200)
                figures = page.locator("main figure")
                expect(figures).to_have_count(image_count)
                expect(page.locator("main table tbody tr").first).to_be_visible()
                for item in figures.all():
                    img = item.locator("img")
                    expect(img).to_have_js_property("complete", True)
                    self.assertGreater(img.evaluate("img => img.naturalWidth"), 0)
                    href = item.locator("figcaption a").get_attribute("href")
                    dataset = page.request.get(self.base_url + href)
                    self.assertEqual(dataset.status, 200)
                    self.assertGreater(len(dataset.text().splitlines()), 1)

    def test_photometry_comparison_and_calculation_review(self):
        page = self.page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        for lang in LANGS:
            response = page.goto(f"{self.base_url}log.html?lang={lang}")
            self.assertEqual(response.status, 200)
            release = page.locator("#calculation-review")
            expect(release).to_be_visible()
            release.locator('a[href^="uncertainty.html"]').click()
            comparison = page.locator("#photometry-and-yorp")
            expect(comparison.locator("tbody tr")).to_have_count(3)
            figure = comparison.locator("img")
            expect(figure).to_be_visible()
            expect(figure).not_to_have_attribute("alt", "")
            expect(figure).to_have_js_property("complete", True)
            self.assertGreater(figure.evaluate("(img) => img.naturalWidth"), 0)
            if lang != "en":
                expect(comparison.locator("h2")).not_to_have_text("Apophis thermal sensitivity")
                expect(comparison.locator("tbody td").first).to_have_text("5,469")
            else:
                expect(comparison.locator("h2")).to_have_text("Apophis thermal sensitivity")
                expect(comparison.locator("tbody td").first).to_have_text("5.469")
            dataset = page.request.get(f"{self.base_url}data/asteroid-closeout/apophis-yorp.csv")
            self.assertTrue(dataset.ok)
            self.assertEqual(len(dataset.text().splitlines()), 13)

    def test_home_asteroid_carousel_and_uncertainty(self):
        page = self.page()
        page.goto(f"{self.base_url}?lang=en#post-encounter")
        carousel = page.locator("#asteroid-carousel")
        slides = carousel.locator("figure")
        expect(slides).to_have_count(6)
        expect(carousel.locator("figure:visible a")).to_have_text("433 Eros")
        next_button = carousel.get_by_role("button", name="Next asteroid")
        next_button.click()
        expect(carousel.locator("figure:visible a")).to_have_attribute("href", "apophis.html")
        next_button.press("ArrowLeft")
        expect(next_button).to_be_focused()
        expect(carousel.locator("figure:visible a")).to_have_text("433 Eros")
        expect(page.locator("#turnover")).to_be_hidden()
        page.locator("#lang").select_option("de")
        uncertainty = page.locator("#post-encounter")
        expect(uncertainty.locator("img")).to_be_visible()
        uncertainty.get_by_role("heading").get_by_role("link").click()
        expect(page.locator("html")).to_have_attribute("lang", "de")
        expect(page.locator("figure img")).to_have_count(4)
        for img in page.locator("figure img").all():
            img.scroll_into_view_if_needed()
            expect(img).to_have_js_property("complete", True)
            self.assertGreater(img.evaluate("(img) => img.naturalWidth"), 0)
        for csv in page.locator('a[href$=".csv"]').all():
            self.assertTrue(page.request.get(csv.evaluate("(a) => a.href")).ok)
        page.locator("#lang").select_option("ru")
        expect(page.get_by_role("heading", level=1)).to_contain_text(re.compile(r"[\u0400-\u052f]"))
        replay = page.get_by_role("link", name=re.compile("DE442s.*JSON"))
        replay_data = page.request.get(replay.evaluate("(a) => a.href"))
        self.assertEqual(len(replay_data.json()["cases"]), 21)

    def test_apophis_radar_holdout(self):
        page = self.page()
        page.goto(f"{self.base_url}apophis.html?lang=en#radar-holdout")
        holdout = page.locator("#radar-holdout")
        expect(holdout.get_by_role("heading")).to_have_text("Apophis radar holdout")
        expect(holdout.get_by_text(re.compile("43.62 to 50.52 km"))).to_be_visible()
        expect(holdout.locator("img")).to_have_js_property("complete", True)
        for link in holdout.locator('a[href$=".csv"], a[href$="PROVENANCE.md"]').all():
            self.assertTrue(page.request.get(link.evaluate("(a) => a.href")).ok)
        page.locator("#lang").select_option("de")
        expect(holdout.get_by_role("heading")).to_have_text("Apophis im Radartest")

    def test_returning_to_english_restores_source_copy(self):
        page = self.page()
        for route in ("", "calculations.html", "asteroids.html", "optical.html", "returns.html", "validation.html", "encounters.html",
                      "methods.html", "archive.html", "data.html", "log.html",
                      "eros.html", "apophis.html", "2013-gm3.html", "2022-sx55.html", "2024-yr4.html", "2026-os.html"):
            with self.subTest(route=route):
                page.goto(f"{self.base_url}{route}?lang=en")
                if route in ("encounters.html", "methods.html", "archive.html", "data.html", "log.html"):
                    expect(page.locator("#library-content > :first-child")).not_to_have_attribute(
                        "data-library-status", ""
                    )
                capture = """() => ({
                    strings: Array.from(document.querySelectorAll('[data-wave-text]'), node => node.textContent),
                    alt: Array.from(document.querySelectorAll('[data-wave-alt]'), node => node.alt),
                    title: document.title
                })"""
                original = page.evaluate(capture)
                self.assertNotRegex(page.locator("body").inner_text(), r"[\u0400-\u052f]")
                for locale in ("ru", "de"):
                    page.locator("#lang").select_option(locale)
                    self.assertNotEqual(page.evaluate(capture)["strings"], original["strings"])
                    page.locator("#lang").select_option("en")
                    expect(page.locator("html")).to_have_attribute("lang", "en")
                    self.assertEqual(page.evaluate(capture), original)
                    self.assertNotRegex(page.locator("body").inner_text(), r"[\u0400-\u052f]")
        page.goto(f"{self.base_url}log.html?lang=en")
        entry = page.locator("#wave3-release")
        expect(entry.locator("time")).to_have_attribute("datetime", "2026-12-10")
        expect(entry.locator("a")).to_have_count(4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
