# Rendered browser verification — 2026-12-12

Vista was tested with Playwright 1.66.0 against the installed Microsoft Edge in
headless mode, using isolated temporary browser contexts. No desktop-app setup or
ChatGPT browser extension was needed. Screenshots use the real local API and
recorded footage; responses and model metrics are not mocked.

## Verified scope

Four browser tests pass: a complete page/theme audit and an interaction test for
each of two viewport projects. The audit covers all eight workspace pages in
light and dark themes: **32 rendered views** at desktop 1440x960 and emulated
mobile 390x844. Selected overview and research screenshots were visually reviewed.

For those views, tests verify headings, completed lazy loading, loaded fonts,
absence of page-wide horizontal overflow and uncaught JavaScript errors.
axe-core 4.14.1, with WCAG 2 A/AA and WCAG 2.1 A/AA tags, detects **zero violations**
across the 32 final audits. The review dialog is additionally audited when open.
This is scoped automated evidence, not full accessibility certification.

The interaction tests verify real navigation, server-backed library filtering,
opening recorded footage, decoded video readiness and advancing playback time.
They open incident history, inspect the decision field and close the native
dialog using both Cancel and Escape. They do not save a review or impersonate a
human reviewer. Separate API rehearsal completed two new real-model jobs with
five score windows each, readable incident clips and report exports.

## Corrections found during testing

On 2026-12-13, the four browser tests pass again. Eight additional live research
views cover both transfer models, both themes and both viewports with completed
AIRTLab evidence. They verify exact equality between local recorded reports, API
responses and JSON downloads, actual rendered percentages, preserved validation
metadata, no root overflow, no JavaScript errors and no detected axe violations.
Selected desktop-light and mobile-dark cards were visually reviewed. Local
captures and the verification JSON remain in `data/reports/browser/airtlab120/`.

- The page index's opacity lowered actual light-theme contrast below the static
  token check; removing that opacity corrects the rendered contrast.
- The brand and footage cards had accessible names that omitted visible text.
  They now derive names from their rendered contents.
- The model pipeline and trial table can scroll on mobile; both are keyboard
  focusable regions with visible focus styling.
- The review decision field now has an explicit accessible name.
- Statistical chart animations are disabled so the displayed curve is complete
  immediately and respects the intended reduced-motion behaviour.
- Screenshot tests now wait for actual experiment evidence, rather than capturing
  a lazy-loading placeholder and treating it as a completed research page.

## Run in Git Bash

The local stack must be running on 8082 with the real model registry and prepared
demonstration uploads. From the Vista root:

```bash
cd frontend
npm ci
npm run test:e2e
```

The configuration uses installed Edge on Windows, installed Chrome otherwise.
Override with `VISTA_BROWSER_CHANNEL=chrome npm run test:e2e` if appropriate.
`VISTA_BASE_URL` overrides the local base URL. The test suite does not install a
browser or connect to a personal browser profile. An empty checkout without the
local experiment artifacts cannot satisfy the seeded-workspace evidence checks;
the ordinary frontend unit/build CI remains separate.

Screenshots, complete axe reports, HTML reports and failure traces are stored in
ignored `data/reports/browser/`. They can contain footage previews and must stay
out of Git. This is one browser engine with mobile emulation; native iOS/Android,
screen-reader use and exhaustive manual interaction are not claimed.
