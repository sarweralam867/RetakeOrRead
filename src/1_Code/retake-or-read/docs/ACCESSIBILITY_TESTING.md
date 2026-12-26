# Accessibility testing

SRS IF-05 and NFR-01 are accepted by manual tests with three screen readers. NFR-02 asks
for a documented assessment against WCAG 2.2 Level AA. This file holds the scripts, the
checklist and the place to record results.

**What is already checked automatically** (`tests/test_browser.py`, headless Chrome with a
simulated camera): the whole workflow by keyboard, what each live region announces and
when, that focus stays put when a result arrives, the session warning, contrast in both
colour schemes, reflow at 320 CSS pixels, target sizes, no browser storage, and the
axe-core rule set for WCAG 2.0 to 2.2 A and AA with no violations.

**What no automated test can show:** what a screen reader actually says, in what order,
and whether a blind user can complete the task. That is what the scripts below are for.
None of them has been run yet.

## Before testing

1. Serve the page over HTTPS with the frozen model (`README.md`, Running the service).
   The camera needs a secure page.
2. Record for each run: date, tester, device, operating system, browser, screen reader
   and their versions, and the `model_version` shown under "Scores and thresholds".
3. Leave "Speak results automatically" off unless a step says otherwise. With a screen
   reader running, two voices would talk over each other.
4. Have three things to photograph: a clear printed page, the same page shot while
   moving the phone, and the same page in a dark room.

| Platform (SRS IF-05) | Browser | Screen reader |
| --- | --- | --- |
| Windows | Chrome or Edge | NVDA |
| Android | Chrome | TalkBack |
| iOS | Safari | VoiceOver |
| Any desktop | Any | none, keyboard only |

## Script A: take a photo and act on the result

Run on every platform. "Expected" is what must be heard or seen. Record Pass or Fail and
what was actually spoken.

| Step | Action | Expected |
| --- | --- | --- |
| A1 | Open the page | The title "Retake or Read: photo check" is read. No sound or speech starts by itself |
| A2 | Move through the page by headings | "Retake or Read" (level 1), "Take or choose a photo", "Settings" (level 2). "Result" is absent until there is a result |
| A3 | Move to the first control | "Skip to photo controls" link, then "Start camera" button |
| A4 | Activate "Start camera" and allow the camera | "Camera on. Aim at the object, then press Take photo." The button now reads "Stop camera" |
| A5 | Move to "Take photo" and activate it | "Assessing photo" is announced once. Focus stays on "Take photo" |
| A6 | Wait | "Result:" followed by the decision and the advice, for example "Result: Retake. Hold the phone steady and try again." Focus has not moved |
| A7 | Move by headings to "Result" | The decision word, the advice, then "Retake photo", "Use this photo", "Speak result" |
| A8 | Activate "Speak result" | The browser speaks the same decision and advice |
| A9 | Activate "Use this photo" | "This photo is selected for use." |
| A10 | Activate "Retake photo" | "Camera on. Press Take photo when ready." Focus is on "Take photo" |
| A11 | Open "Scores and thresholds" | A table with three rows is read with its row and column headers |
| A12 | Activate "End session" | "Session ended. The photo was cleared." The result is gone and the camera is off |

Repeat A5 to A6 with the three prepared scenes and note the decision for each. The
decisions depend on the model; the script only checks that each one is announced.

## Script B: upload

| Step | Action | Expected |
| --- | --- | --- |
| B1 | Activate "Upload photo" and choose a JPEG | "Assessing photo", then "Result:" as in A6 |
| B2 | Choose a file that is not a photo, for example a PDF | An alert: "This file type is not supported. Use a JPEG or PNG photo." No result is shown or read |
| B3 | Choose a JPEG larger than 10 MB | An alert that the file is larger than 10 MB. No result |
| B4 | Activate "Retake photo" after an upload | The file chooser opens again |

## Script C: when things go wrong

| Step | Action | Expected |
| --- | --- | --- |
| C1 | Deny camera permission, then activate "Start camera" | "Camera permission was denied. You can still upload a photo." "Upload photo" still works |
| C2 | Turn the network off and take or upload a photo | "Could not reach the photo check service. Check the connection and try again." No decision. The buttons work again |
| C3 | Activate "Take photo" before starting the camera | "Start the camera first, or upload a photo." |
| C4 | Start the service with `RR_BUNDLE_DIR` set to an empty folder and open the page | "The photo check service is starting. This can take a minute." Taking a photo gives an alert that the service is not ready, and no decision |

## Script D: session time limit

Set `RR_SESSION_INACTIVITY_S=120` and `RR_SESSION_WARNING_S=60` on the server for this
script, so that the wait is two minutes instead of fifteen.

| Step | Action | Expected |
| --- | --- | --- |
| D1 | Get a result, then do nothing for one minute | A dialog is announced: "Session about to end". Focus is on "Keep session" |
| D2 | Activate "Keep session" | "Session kept." Focus returns to where it was. The result is still there |
| D3 | Wait for the dialog again and press Escape (keyboard) | Same as D2 |
| D4 | Wait for the dialog and do nothing for one more minute | An alert: the session ended without activity and the photo was cleared |
| D5 | With a screen reader, read the result slowly for more than a minute without pressing a key the page can see | The dialog still appears and can be answered. Reading alone must not lose the photo without warning |

## Script E: automatic speech

| Step | Action | Expected |
| --- | --- | --- |
| E1 | Without a screen reader, switch on "Speak results automatically" | The browser says "Results will be spoken automatically." |
| E2 | Take a photo | The decision and advice are spoken without pressing "Speak result" |
| E3 | Switch it off and take another photo | Nothing is spoken |
| E4 | iOS Safari only: repeat E1 and E2 | Speech plays. iOS blocks speech that was not started by a tap; E1 provides that tap |

## Script F: three blurry captures

Only if the feature is kept (`docs/DECISIONS.md`, D-06 and D-07).

| Step | Action | Expected |
| --- | --- | --- |
| F1 | Take three photos in a row while moving the phone, each giving Retake | After the third, the extra sentence about three blurry photos is shown and included in the announcement |
| F2 | Read the sentence | It says nothing about the phone being damaged or faulty |
| F3 | Take a steady photo | The sentence is gone |

## WCAG 2.2 Level A and AA checklist

"Automated" names the test that fails if the criterion breaks. "Manual" needs a person;
fill in the result column. Criteria that cannot apply to this page are listed at the end.

| Criterion | How the page meets it | Check | Result |
| --- | --- | --- | --- |
| 1.1.1 Non-text content | The preview has a text alternative; decorative glyphs are hidden from assistive technology; the camera preview is labelled | Automated: axe-core | pass |
| 1.3.1 Info and relationships | Landmarks, headings, table headers, labelled switch | Automated: axe-core. Manual: A2, A11 | |
| 1.3.2 Meaningful sequence | Source order is reading order | Manual: A7 | |
| 1.3.3 Sensory characteristics | No instruction relies on colour, shape or position | Manual: read every message | |
| 1.3.4 Orientation | Layout works in portrait and landscape | Manual: rotate the phone | |
| 1.4.1 Use of colour | Each decision has a word, a symbol and its own border style | Manual: view in greyscale | |
| 1.4.3 Contrast, minimum | Text is at least 7:1 in both schemes, disabled buttons included | Automated: `test_colour_schemes_keep_text_contrast` | pass |
| 1.4.4 Resize text | Sizes are relative | Manual: zoom to 200% | |
| 1.4.10 Reflow | One column on narrow screens, no sideways scrolling | Automated: `test_reflow_at_320_pixels_and_touch_target_sizes` | pass |
| 1.4.11 Non-text contrast | Control borders and the focus ring use the text colour | Manual: inspect borders and focus ring in both schemes | |
| 1.4.12 Text spacing | No fixed heights on text containers | Manual: apply the WCAG text-spacing values | |
| 2.1.1 Keyboard | Every function is a native button, switch or dialog | Automated: `test_whole_workflow_with_the_keyboard_only` | pass |
| 2.1.2 No keyboard trap | The only modal closes with its buttons or Escape | Automated: `test_inactivity_warning_can_be_extended_and_then_ends_the_session` | pass |
| 2.2.1 Timing adjustable | Warning one minute before the limit; extendable without limit | Automated: same test. Manual: D1 to D5 | |
| 2.2.2 Pause, stop, hide | The only motion is the progress bar while a photo is assessed; it stops under "reduce motion" | Manual: turn on reduced motion | |
| 2.4.1 Bypass blocks | Skip link | Manual: A3 | |
| 2.4.2 Page titled | "Retake or Read: photo check" | Automated: `test_initial_state` | pass |
| 2.4.3 Focus order | Start camera, Take photo, Upload photo, then the result actions | Automated: keyboard test. Manual: A3 to A7 | |
| 2.4.6 Headings and labels | Each section has a heading; each control a visible label | Automated: axe-core | pass |
| 2.4.7 Focus visible | Thick outline with a yellow halo | Manual: tab through in both schemes | |
| 2.4.11 Focus not obscured | Nothing is fixed over the content except the modal dialog | Manual: tab through on a small screen | |
| 2.5.3 Label in name | Accessible names are the visible labels | Automated: axe-core | pass |
| 2.5.8 Target size, minimum | Every button is at least 44 CSS pixels high | Automated: reflow and target test | pass |
| 3.1.1 Language of page | `lang="en"` | Automated: `test_page_language_title_and_single_h1` | pass |
| 3.2.1 On focus, 3.2.2 On input | Focus changes nothing. Choosing a file starts the check, as the button says | Manual: B1 | |
| 3.3.1 Error identification | Errors are text in an alert region | Automated: `test_upload_flow_and_error_states_show_no_decision`. Manual: B2, C1, C2 | |
| 3.3.2 Labels or instructions | A hint sits under the controls it explains | Manual: read the page top to bottom | |
| 3.3.3 Error suggestion | Each message says what to do next | Manual: B2, B3, C1, C2 | |
| 4.1.2 Name, role, value | Native elements; the switch exposes its state; busy buttons stay focusable with `aria-disabled` | Automated: axe-core. Manual: A4, E1 | |
| 4.1.3 Status messages | Progress and results go to polite status regions, errors to an alert region; focus is not moved | Automated: `test_camera_capture_announces_progress_and_result_without_moving_focus`. Manual: A5, A6 | |

Not applicable to this page: 1.2.x (no recorded media; the camera preview is the user's
own live video without sound), 1.3.5, 1.4.2, 1.4.5, 1.4.13, 2.1.4, 2.3.1, 2.4.4 beyond the
skip link, 2.4.5, 2.5.1, 2.5.2, 2.5.4, 2.5.7, 3.1.2, 3.2.3, 3.2.4, 3.2.6, 3.3.4, 3.3.7, 3.3.8.

"pass" above means the automated check passed in headless Chrome. It is evidence for the
criterion, not a conformance claim; a claim needs the manual column filled in as well.

## Record

| Date | Tester | Device and OS | Browser | Screen reader | Model version | Scripts run | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | |
