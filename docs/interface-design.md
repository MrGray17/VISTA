# Interface design

The overview starts with a usable three-step route: upload a recording, run
analysis and review the results. Each action opens the corresponding control or
page. Recent recordings follow the guide, with workspace counts and runtime
information lower on the page.

## Design rules

- Slate and blue surfaces separate the navigation, workflow actions and
  information panels. Light is the default. The user's theme choice is saved
  locally.
- Self-hosted variable Manrope for interface text and Space Grotesk for titles, figures and metadata. Font assets and their OFL licenses live in frontend/public/fonts; no runtime Google Fonts request is made.
- The Vista mark combines a viewfinder with the V letterform. Type scale and
  compact metric tiles keep the primary actions visually distinct.
- A restrained accent identifies navigation, links and processing progress. Red is reserved for errors and flagged intervals.
- Tables expose detector, status and actions in consistent columns. Status always has a text label as well as a color indicator.
- An uploaded video opens in the inspector. The primary action runs the
  selected detector and follows the new job until its results are available.
  Detector and threshold settings expand on demand. Flagged clips appear
  before the optional scores and timeline, and play inside the review dialog.
- Recent footage uses actual uploaded MP4 streams with filename, duration,
  dimensions and a preview fallback. Mobile shows the latest preview first
  and the other recent videos in compact rows.
- Experimental and synthetic results remain explicitly identified. Counts and charts use backend records.
- The Experiments workspace provides a selectable experiment ledger, six measured evaluation figures, architecture stages, real loss curves, confusion matrix, data partitions, selection trials and downloadable JSON evidence. Validation-only results have an explicit scope notice. Missing evidence is shown as missing, never filled with example measurements.
- Loading, empty and error states explain the next action. Buttons do not advertise unavailable functions.
- All navigation destinations are visible in a compact mobile grid. Wide
  data tables scroll within their panels.
- Keyboard focus indicators, chart accessibility layers, table headers, accessible action labels and reduced-motion handling are included.

## Verification

Frontend lint, client tests and production build pass. Eight Playwright browser tests
pass against the actual Docker application: eight pages, two themes and two
viewports produce 32 screenshots and 32 axe audits with zero detected violations.
The tests verify the home actions, library filtering, recorded-video playback
and review-dialog Cancel/Escape. A mobile check also uploaded a temporary video,
ran a synthetic analysis and played its flagged clip directly in the dialog.
The temporary upload was deleted. Selected rendered screenshots were visually inspected. See
[the full report and reproduction commands](browser-verification.md).

Earlier static checks cover 36 selected text/surface, semantic-state, sidebar and
primary-button combinations (minimum 4.75:1), recorded locally in
`data/reports/vista-design-contrast.json`. Rendered testing additionally found and
corrected page-index opacity, accessible-name mismatches and mobile scroll-region
focus. Static tokens alone had not detected these issues.

Screenshots and browser traces stay in ignored `data/reports/browser/`, because
footage previews can appear in them. This verifies headless Edge and mobile
emulation; it is not full accessibility certification or a native-mobile audit.
