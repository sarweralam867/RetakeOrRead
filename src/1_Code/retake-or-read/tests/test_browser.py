"""The page in a real browser with a simulated camera.

Covers what can be automated of SRS IF-01, IF-05 to IF-07, FR-04 to FR-06, NFR-01, NFR-06
and SDD 6 and 7.3: keyboard operation, live-region announcements, focus, speech, session
handling, the inactivity warning and three-capture blur tracking. Screen-reader behaviour
itself (NVDA, TalkBack, VoiceOver) needs the manual tests in docs/ACCESSIBILITY_TESTING.md.

Skipped when Playwright or a Chromium-based browser is not installed
(``pip install playwright`` and ``playwright install chromium``).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from retake_or_read import constants  # noqa: E402
from retake_or_read.service.app import create_app  # noqa: E402
from retake_or_read.service.settings import PACKAGE_WEB_DIR, Settings  # noqa: E402

from .conftest import LiveServer, encode, jpeg_bytes, make_rgb, png_bytes  # noqa: E402

FAKE_CAMERA = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
SPY_ON_SPEECH = """
window.__spoken = [];
if (window.speechSynthesis) {
  const original = window.speechSynthesis.speak.bind(window.speechSynthesis);
  window.speechSynthesis.speak = (utterance) => { window.__spoken.push(utterance.text); try { original(utterance); } catch (e) {} };
}
"""


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as playwright:
        instance, problems = None, []
        for options in ({"channel": "chrome"}, {}):
            try:
                instance = playwright.chromium.launch(headless=True, args=FAKE_CAMERA, **options)
                break
            except Exception as error:  # any launch failure means: try the next browser
                problems.append(str(error).strip().splitlines()[0][:160])
        if instance is None:
            pytest.skip("no Chromium-based browser could be started: " + " | ".join(problems))
        yield instance
        instance.close()


@pytest.fixture(scope="module")
def site(demo_bundle, tmp_path_factory):
    """The service with an optional copy of axe-core next to the page (RR_AXE_PATH), served
    from the same origin so that the page's Content-Security-Policy is never relaxed."""
    web_dir = PACKAGE_WEB_DIR
    axe = os.environ.get("RR_AXE_PATH")
    if axe and Path(axe).is_file():
        web_dir = tmp_path_factory.mktemp("web") / "web"
        shutil.copytree(PACKAGE_WEB_DIR, web_dir)
        shutil.copyfile(axe, web_dir / "axe.min.js")
    app = create_app(
        Settings(
            bundle_dir=demo_bundle,
            spool_dir=tmp_path_factory.mktemp("spool"),
            web_dir=web_dir,
            log_level="WARNING",
        )
    )
    with LiveServer(app) as client:
        client.wait_until_ready()
        client.has_axe = web_dir is not PACKAGE_WEB_DIR
        yield client


@pytest.fixture()
def page(browser, site):
    context = browser.new_context(viewport={"width": 390, "height": 844}, permissions=["camera"])
    context.add_init_script(SPY_ON_SPEECH)
    tab = context.new_page()
    tab.problems = []
    tab.on("pageerror", lambda error: tab.problems.append(f"pageerror: {error}"))
    tab.on(
        "console",
        lambda message: (
            tab.problems.append(f"console: {message.text}")
            if message.type == "error" and "Failed to load resource" not in message.text
            else None
        ),
    )
    tab.goto(site.base_url + "/")
    tab.wait_for_load_state("networkidle")
    yield tab
    assert tab.problems == [], tab.problems  # no script errors and no Content-Security-Policy violations
    context.close()


def text(page, selector: str) -> str:
    return (page.locator(selector).text_content() or "").strip()


def disabled(page, selector: str) -> bool:
    return page.get_attribute(selector, "aria-disabled") == "true"


def focused(page) -> str:
    return page.evaluate("() => document.activeElement ? document.activeElement.id : ''")


def start_camera(page) -> None:
    page.click("#camera-toggle")
    page.locator("#viewfinder").wait_for(state="visible")
    page.wait_for_function("() => document.getElementById('camera').videoWidth > 0")
    page.locator("#status", has_text="Camera on").wait_for()


def press_capture(page) -> None:
    """Press Take photo and return once the page has sent the photo. The page clears the
    previous result and messages before it sends, so what is read afterwards is new."""
    with page.expect_request(lambda request: request.url.endswith("/api/v1/assess")):
        page.click("#capture")


def take_photo(page) -> None:
    press_capture(page)
    page.locator("#announcer", has_text="Result:").wait_for(timeout=20000)


def upload(page, data: bytes, name: str = "photo.jpg", mime: str = "image/jpeg") -> None:
    page.set_input_files("#file", {"name": name, "mimeType": mime, "buffer": data})


def result_body(decision: str, blur: float, advice: list[str]) -> str:
    return json.dumps(
        {
            "request_id": "req_test",
            "decision": decision,
            "scores": {"blur": blur, "darkness": 0.1, "unrecognizability": 0.5},
            "advice": advice,
            "model_version": "0.0.0-synthetic-demo",
        }
    )


def mock_assess(page, replies: list) -> None:
    """Answer the next assessments with the given (status, body) pairs, in order."""
    queue = list(replies)

    def handler(route):
        status, body = queue.pop(0)
        route.fulfill(status=status, content_type="application/json", body=body)

    page.route("**/api/v1/assess", handler)


# First paint
def test_caution_preserves_model_decision_and_resets(page):
    for decision, issues, dust, expected in [
        ("Continue", [], True, "Continue with caution"),
        ("Continue", [], False, "Continue"),
        ("Continue", ["blur"], False, "Continue with caution"),
        ("Unsure", [], True, "Unsure"),
        ("Retake", [], True, "Retake"),
    ]:
        body = json.loads(result_body(decision, 0.1, ["Model advice."]))
        body["issues"] = issues
        body["conditions"] = {"dust": {"confidence": 1.0 if dust else 0.1, "detected": dust}}
        body["detected_conditions"] = ["dust"] if dust else []
        mock_assess(page, [(200, json.dumps(body))])
        upload(page, jpeg_bytes())
        page.locator("#result").wait_for(state="visible")
        assert text(page, "#decision") == expected
        assert page.get_attribute("#verdict", "data-decision") == decision
        assert page.is_visible(".glyph--warning") == (expected != decision)
        page.locator("#announcer", has_text=f"Result: {expected}.").wait_for()
        assert text(page, "#advice li:last-child") in text(page, "#announcer")
        if dust and decision == "Continue":
            assert "Dust or haze" in text(page, "#advice")


def test_initial_state(page):
    assert page.title() == "Retake or Read: photo check" and page.get_attribute("html", "lang") == "en"
    assert page.is_hidden("#result") and text(page, "#status") == "" and text(page, "#alert") == ""
    assert disabled(page, "#capture") and disabled(page, "#end-session")
    assert not page.is_checked("#auto-speech")  # IF-07: off by default
    assert page.is_visible("#demo-banner")  # the test bundle is the synthetic demo model
    page.dispatch_event("#capture", "click")  # a disabled control explains itself instead of doing nothing
    page.locator("#status", has_text="Start the camera first").wait_for()


def test_camera_capture_announces_progress_and_result_without_moving_focus(page):
    start_camera(page)
    assert text(page, "#camera-toggle") == "Stop camera" and not disabled(page, "#capture")

    seen = {}

    def slow(route):  # hold the answer briefly so the processing state can be observed
        page.wait_for_timeout(400)
        seen["status"] = text(page, "#status")
        seen["capture_disabled"] = disabled(page, "#capture")
        seen["upload_disabled"] = disabled(page, "#upload")
        route.continue_()

    page.route("**/api/v1/assess", slow)
    page.focus("#capture")
    page.keyboard.press("Enter")
    page.locator("#result").wait_for(state="visible", timeout=20000)
    assert seen == {"status": "Assessing photo", "capture_disabled": True, "upload_disabled": True}

    decision = text(page, "#decision")
    model_decision = page.get_attribute("#verdict", "data-decision")
    assert model_decision in constants.DECISIONS
    assert decision == model_decision or (model_decision == "Continue" and decision == "Continue with caution")
    advice = [item.strip() for item in page.locator("#advice li").all_text_contents()]
    model_advice = advice[:-1] if decision != model_decision else advice
    assert model_advice and all(
        a
        in (
            constants.MSG_CONTINUE,
            constants.MSG_UNSURE,
            constants.MSG_RETAKE_BLUR,
            constants.MSG_RETAKE_DARK,
            constants.MSG_RETAKE_GENERAL,
        )
        for a in model_advice
    )
    page.locator("#announcer", has_text="Result:").wait_for()
    shown = [item.strip() for item in page.locator("#conditions-list li").all_text_contents()]
    if shown == ["None detected."]:
        spoken_conditions = "No image conditions detected."
    else:  # "Water on the lens: 82% confidence" is spoken as "Water on the lens, 82 percent confidence"
        spoken_conditions = (
            "Image conditions: "
            + "; ".join(
                item.replace(": ", ", ").replace("% confidence", " percent confidence") for item in shown
            )
            + "."
        )
    assert shown and not page.locator("#conditions").is_hidden()  # EXT-09: conditions with every result
    assert (
        text(page, "#announcer") == f"Result: {decision}. {' '.join(advice)} {spoken_conditions}"
    )  # FR-04: the same meaning as the text
    assert text(page, "#status") == ""  # the result is not printed twice
    assert focused(page) == "capture"  # SDD 7.3: focus is not moved
    assert (
        not disabled(page, "#capture")
        and not disabled(page, "#upload")
        and not disabled(page, "#end-session")
    )
    assert page.get_attribute("#preview", "src").startswith("blob:")
    assert page.evaluate("() => window.__spoken") == []  # nothing is spoken unless asked


def test_upload_flow_and_error_states_show_no_decision(page):
    upload(page, png_bytes(320, 240), "photo.png", "image/png")
    page.locator("#result").wait_for(state="visible", timeout=20000)
    assert text(page, "#decision") in (*constants.DECISIONS, "Continue with caution")

    requests = []
    page.on(
        "request", lambda request: requests.append(request.url) if request.url.endswith("/assess") else None
    )
    upload(
        page, encode(make_rgb(), "GIF"), "animation.gif", "image/gif"
    )  # refused in the browser, never sent
    page.locator("#alert.is-filled", has_text="not supported").wait_for()
    assert page.is_hidden("#result") and requests == []

    upload(page, jpeg_bytes(640, 480)[:3000])  # corrupted: the server answers 422
    page.locator("#alert.is-filled", has_text="could not be processed").wait_for(timeout=20000)
    assert page.is_hidden("#result") and text(page, "#decision") == "" and len(requests) == 1
    assert not disabled(page, "#upload") and not page.get_attribute(
        "#preview", "src"
    )  # retry is possible; the photo is released

    upload(page, jpeg_bytes(400, 300))  # and a new attempt works
    page.locator("#result").wait_for(state="visible", timeout=20000)
    assert text(page, "#alert") == ""


def test_whole_workflow_with_the_keyboard_only(page):
    order = []
    for _ in range(4):
        page.keyboard.press("Tab")
        order.append(page.evaluate("() => document.activeElement.id || document.activeElement.className"))
    assert order == ["skip-link", "camera-toggle", "capture", "upload"]
    page.focus("#camera-toggle")
    page.keyboard.press("Enter")
    page.locator("#status", has_text="Camera on").wait_for()
    page.wait_for_function("() => document.getElementById('camera').videoWidth > 0")
    page.keyboard.press("Tab")
    assert focused(page) == "capture"
    page.keyboard.press("Space")
    page.locator("#result").wait_for(state="visible", timeout=20000)
    reached = []
    for _ in range(3):
        page.keyboard.press("Tab")
        reached.append(focused(page))
    assert reached == ["upload", "retake", "use"]
    page.keyboard.press("Enter")
    page.locator("#accepted").wait_for(state="visible")
    assert page.locator(":focus-visible").count() == 1  # the focused control shows a focus indicator


def test_fr05_use_this_photo_and_retake_work_after_every_result(page):
    for decision, advice in (
        ("Continue", [constants.MSG_CONTINUE]),
        ("Unsure", [constants.MSG_UNSURE]),
        ("Retake", [constants.MSG_RETAKE_GENERAL]),
    ):
        page.unroute_all()
        mock_assess(page, [(200, result_body(decision, 0.0, advice))])
        upload(page, jpeg_bytes(seed=len(decision)))
        page.locator("#decision", has_text=decision).wait_for()
        assert page.is_visible("#retake") and page.is_visible("#use") and page.is_visible("#speak")
        assert page.is_hidden("#accepted")
        page.click("#use")
        page.locator("#accepted").wait_for(state="visible")
        page.locator("#status", has_text="selected for use").wait_for()
    # Retake after a camera photo returns to the camera and puts focus on the shutter.
    page.unroute_all()
    start_camera(page)
    take_photo(page)
    page.click("#camera-toggle")  # camera off
    page.click("#retake")
    page.locator("#status", has_text="Press Take photo when ready").wait_for()
    assert focused(page) == "capture" and page.is_visible("#viewfinder")


def test_if06_if07_speak_result_and_optional_auto_speech(page):
    upload(page, jpeg_bytes())
    page.locator("#announcer", has_text="Result:").wait_for(timeout=20000)
    spoken_text = text(page, "#announcer").removeprefix("Result: ")
    assert page.evaluate("() => window.__spoken") == []
    page.click("#speak")
    assert page.evaluate("() => window.__spoken") == [spoken_text]  # repeats the latest decision
    page.locator(".switch__track").click()  # the visible switch
    assert page.is_checked("#auto-speech")
    upload(page, jpeg_bytes(seed=2))
    page.locator("#announcer", has_text="Result:").wait_for(timeout=20000)
    spoken = page.evaluate("() => window.__spoken")
    assert (
        spoken[1] == "Results will be spoken automatically."
        and len(spoken) == 3
        and spoken[2].split(".")[0] == text(page, "#decision")
    )
    page.keyboard.press("Tab")
    page.focus("#auto-speech")
    page.keyboard.press("Space")  # the switch works from the keyboard
    assert not page.is_checked("#auto-speech")
    upload(page, jpeg_bytes(seed=3))
    page.locator("#result").wait_for(state="visible", timeout=20000)
    page.wait_for_timeout(300)
    assert len(page.evaluate("() => window.__spoken")) == 3  # nothing more is spoken once it is off


def test_fr06_server_and_network_failures_never_show_a_decision(page):
    start_camera(page)
    message = "The service is busy. Please try again in a few seconds."
    mock_assess(
        page,
        [
            (503, json.dumps({"request_id": "req_x", "error": {"code": "QUEUE_FULL", "message": message}})),
            (200, "this is not json"),
            (200, json.dumps({"decision": "Maybe", "scores": {}, "advice": []})),
        ],
    )
    for expected in (message, "could not be checked", "could not be checked"):
        press_capture(page)
        page.locator("#alert.is-filled", has_text=expected).wait_for()
        assert page.is_hidden("#result") and text(page, "#decision") == "" and text(page, "#announcer") == ""
        assert not disabled(page, "#capture") and not disabled(page, "#upload")
    page.unroute_all()
    page.route("**/api/v1/assess", lambda route: route.abort())
    press_capture(page)
    page.locator("#alert.is-filled", has_text="Could not reach").wait_for()
    assert page.is_hidden("#result") and not disabled(page, "#capture")


def test_ext06_repeated_blur_feedback_only_with_retake_and_only_for_camera_captures(page, site):
    config = site.get("/api/v1/config").json()
    blurry, sharp = min(1.0, config["thresholds"]["TB"] + 0.01), max(0.0, config["thresholds"]["TB"] - 0.01)
    retake = (200, result_body("Retake", blurry, [constants.MSG_RETAKE_BLUR]))
    start_camera(page)

    def capture(reply, source="camera"):
        page.unroute_all()
        mock_assess(page, [reply])
        if source == "camera":
            press_capture(page)
        else:
            upload(page, jpeg_bytes())
        if reply[0] == 200:
            page.locator("#announcer", has_text="Result:").wait_for()
        else:
            page.locator("#alert.is-filled", has_text="Something went wrong.").wait_for()
        return page.is_visible("#repeated-blur")

    assert capture(retake) is False and capture(retake) is False
    assert capture(retake) is True  # the third blurry capture in a row
    assert text(page, "#repeated-blur") == config["repeated_blur"]["message"] == constants.MSG_REPEATED_BLUR
    assert config["repeated_blur"]["message"] in text(page, "#announcer")
    # A recognizable photo carries no flaw feedback, even if its blur score is high (SRS FR-03).
    assert capture((200, result_body("Continue", blurry, [constants.MSG_CONTINUE]))) is False
    assert capture(retake) is True  # the run continued: this is the fifth
    assert capture(retake, source="upload") is False  # uploads do not count...
    assert capture(retake) is True  # ...and do not reset the run
    assert (
        capture(
            (
                500,
                json.dumps(
                    {
                        "request_id": "r",
                        "error": {"code": "INFERENCE_FAILED", "message": "Something went wrong."},
                    }
                ),
            )
        )
        is False
    )
    assert capture(retake) is False  # a failed camera assessment reset the counter
    assert (
        capture((200, result_body("Retake", sharp, [constants.MSG_RETAKE_GENERAL]))) is False
    )  # a sharp capture resets it too
    assert capture(retake) is False and capture(retake) is False and capture(retake) is True


def test_end_session_clears_the_photo_result_camera_and_speech_setting(page):
    start_camera(page)
    take_photo(page)
    page.locator(".switch__track").click()
    assert page.is_checked("#auto-speech")
    page.click("#end-session")
    page.locator("#status", has_text="Session ended. The photo was cleared.").wait_for()
    assert (
        page.is_hidden("#result")
        and not page.get_attribute("#preview", "src")
        and text(page, "#decision") == ""
    )
    assert (
        page.is_hidden("#viewfinder")
        and text(page, "#camera-toggle") == "Start camera"
        and disabled(page, "#capture")
    )
    assert not page.is_checked("#auto-speech") and disabled(page, "#end-session")
    assert page.evaluate("() => document.getElementById('camera').srcObject") is None


def test_inactivity_warning_can_be_extended_and_then_ends_the_session(browser, site):
    """NFR-06 with WCAG 2.2 SC 2.2.1: warn first, let the user keep the session, then end it."""
    context = browser.new_context(viewport={"width": 390, "height": 844})
    page = context.new_page()

    def short_session(route):  # the same page, with the 15-minute limit shortened for the test
        body = route.fetch().json()
        body["session"] = {"inactivity_seconds": 4, "warning_seconds": 3}
        route.fulfill(json=body)

    page.route("**/api/v1/config", short_session)
    page.goto(site.base_url + "/")
    page.wait_for_load_state("networkidle")
    upload(page, jpeg_bytes())
    page.locator("#result").wait_for(state="visible", timeout=20000)
    page.focus("#use")

    dialog = page.locator("#timeout-dialog")
    dialog.wait_for(state="visible", timeout=5000)  # the warning comes before the limit
    assert page.get_attribute("#timeout-dialog", "role") == "alertdialog" and focused(page) == "keep-session"
    page.keyboard.press("Enter")  # one simple action keeps the session
    dialog.wait_for(state="hidden")
    page.locator("#status", has_text="Session kept.").wait_for()
    assert focused(page) == "use" and page.is_visible("#result")  # focus returns to where it was

    dialog.wait_for(state="visible", timeout=5000)
    page.keyboard.press("Escape")  # Escape also keeps it
    dialog.wait_for(state="hidden")
    assert page.is_visible("#result")

    dialog.wait_for(state="visible", timeout=5000)  # it can be extended again and again; now let it run out
    page.locator("#alert.is-filled", has_text="without activity").wait_for(timeout=8000)
    assert (
        page.is_hidden("#timeout-dialog")
        and page.is_hidden("#result")
        and not page.get_attribute("#preview", "src")
    )
    context.close()


def test_nfr06_nothing_is_kept_in_browser_storage(page, browser):
    start_camera(page)
    take_photo(page)
    upload(page, jpeg_bytes())
    page.locator("#announcer", has_text="Result:").wait_for(timeout=20000)
    stored = page.evaluate(
        """async () => ({
            local: window.localStorage.length,
            session: window.sessionStorage.length,
            cookies: document.cookie,
            databases: indexedDB.databases ? (await indexedDB.databases()).length : 0,
            caches: (await caches.keys()).length,
            workers: (await navigator.serviceWorker.getRegistrations()).length,
        })"""
    )
    assert stored == {"local": 0, "session": 0, "cookies": "", "databases": 0, "caches": 0, "workers": 0}
    assert page.context.cookies() == []


def test_reflow_at_320_pixels_and_touch_target_sizes(browser, site):
    context = browser.new_context(viewport={"width": 320, "height": 640}, permissions=["camera"])
    page = context.new_page()
    page.goto(site.base_url + "/")
    page.wait_for_load_state("networkidle")
    start_camera(page)
    take_photo(page)
    page.wait_for_timeout(600)
    overflow = page.evaluate(
        "() => document.scrollingElement.scrollWidth - document.scrollingElement.clientWidth"
    )
    assert overflow <= 0  # no horizontal scrolling at 320 CSS pixels (WCAG 1.4.10)
    heights = page.evaluate(
        "() => Array.from(document.querySelectorAll('button')).filter(b => b.offsetParent).map(b => Math.round(b.getBoundingClientRect().height))"
    )
    assert heights and min(heights) >= 44  # well above the 24-pixel minimum of WCAG 2.5.8
    context.close()


MEASURE_COLOURS = """(selectors) => {
    const parse = (value) => {
        const parts = value.match(/[\\d.]+/g).map(Number);
        return { rgb: parts.slice(0, 3), alpha: parts.length > 3 ? parts[3] : 1 };
    };
    const background = (node) => {  // the first painted background behind the text
        for (let n = node; n; n = n.parentElement) {
            const colour = parse(getComputedStyle(n).backgroundColor);
            if (colour.alpha > 0) return colour.rgb;
        }
        return [255, 255, 255];
    };
    const pairs = {};
    for (const [name, selector] of Object.entries(selectors)) {
        const node = document.querySelector(selector);
        pairs[name] = [parse(getComputedStyle(node).color).rgb, background(node)];
    }
    return pairs;
}"""


def test_colour_schemes_keep_text_contrast(browser, site):
    """Contrast of the text in both colour schemes, computed from the rendered colours.
    WCAG 1.4.3 (AA) asks for 4.5:1. The page is built for low-vision readers, so it is held
    to 7:1, the enhanced level of 1.4.6, and disabled controls are held to it as well
    although WCAG exempts them: a user still has to read what a disabled button is."""

    def luminance(rgb):
        channel = [c / 255 for c in rgb]
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channel]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    def ratio(a, b):
        la, lb = sorted((luminance(a), luminance(b)), reverse=True)
        return (la + 0.05) / (lb + 0.05)

    def check(page, scheme, state, selectors):
        for name, (foreground, background) in page.evaluate(MEASURE_COLOURS, selectors).items():
            assert ratio(foreground, background) >= 7.0, (
                scheme,
                state,
                name,
                foreground,
                background,
                ratio(foreground, background),
            )

    seen = {}
    for scheme in ("light", "dark"):
        context = browser.new_context(viewport={"width": 390, "height": 844}, color_scheme=scheme)
        page = context.new_page()
        page.goto(site.base_url + "/")
        page.wait_for_load_state("networkidle")
        seen[scheme] = page.evaluate(MEASURE_COLOURS, {"body": "body"})["body"]
        check(
            page,
            scheme,
            "start",
            {
                "body": "body",
                "lede": ".lede",
                "hint": ".hint",
                "button": "#upload",
                "disabled": "#capture",
                "banner": "#demo-banner",
                "footer": ".footnote p",
                "switch": ".switch__label",
            },
        )
        for decision in constants.DECISIONS:
            page.unroute_all()
            mock_assess(page, [(200, result_body(decision, 0.0, ["Text"]))])
            upload(page, jpeg_bytes())
            page.locator("#decision", has_text=decision).wait_for()
            check(
                page,
                scheme,
                decision,
                {
                    "verdict": "#decision",
                    "advice": "#advice li",
                    "primary": "#retake",
                    "secondary": "#use",
                    "table": ".details th",
                },
            )
        page.click("#use")
        page.locator("#status.is-filled").wait_for()
        check(page, scheme, "accepted", {"note": "#accepted", "status": "#status"})
        page.unroute_all()
        mock_assess(
            page,
            [
                (
                    422,
                    json.dumps(
                        {
                            "request_id": "r",
                            "error": {
                                "code": "INVALID_IMAGE",
                                "message": "The selected image could not be processed.",
                            },
                        }
                    ),
                )
            ],
        )
        upload(page, jpeg_bytes())
        page.locator("#alert.is-filled", has_text="could not be processed").wait_for()
        check(page, scheme, "alert", {"alert": "#alert"})
        context.close()
    assert seen["light"] != seen["dark"]  # the dark scheme really is applied


def test_automated_accessibility_rules(page, site):
    """axe-core, WCAG 2.0 to 2.2 A and AA. Runs when RR_AXE_PATH points at axe.min.js."""
    if not site.has_axe:
        pytest.skip("set RR_AXE_PATH to an axe.min.js file to run the axe-core rules")
    tags = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"]

    def violations() -> list[str]:
        page.add_script_tag(url="/axe.min.js")
        result = page.evaluate(
            "(tags) => axe.run(document, { runOnly: { type: 'tag', values: tags } })", tags
        )
        return [f"{v['id']}: {v['help']} {[n['target'] for n in v['nodes']]}" for v in result["violations"]]

    assert violations() == []
    start_camera(page)
    take_photo(page)
    page.locator("details.details summary").click()
    assert violations() == []
    upload(page, jpeg_bytes()[:3000])
    page.locator("#alert.is-filled").wait_for(timeout=20000)
    assert violations() == []
