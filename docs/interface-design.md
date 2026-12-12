# Interface design

The interface prioritizes footage review and analysis state. The overview contains workspace counts, recent activity, runtime status, analysis rows and review notifications. It does not contain a promotional hero or decorative surveillance imagery.

## Design rules

- Vista Emerald & Tangerine identity: ivory canvas, forest navigation, green actions and a restrained orange brand mark. The source is Figma's [Emerald Tangerine Morning palette](https://www.figma.com/color-palettes/) (#EBEBDC, #28694B, #6E6E73, #FF5F2D). Surface and text variants are adjusted for contrast; this is an implemented interpretation, not a Figma design file. The dark theme uses deep green surfaces. Light is the default; the user's choice is saved locally.
- Self-hosted variable Manrope for interface text and Space Grotesk for titles, figures and metadata. Font assets and their OFL licenses live in frontend/public/fonts; no runtime Google Fonts request is made.
- A bespoke SVG mark combines a viewfinder with the V letterform. Page indices, type scale, separated metric tiles, larger working surfaces and consistent corner radii establish the visual identity across the workspace.
- A restrained accent identifies navigation, links and processing progress. Red is reserved for errors and flagged intervals.
- Tables expose detector, status and actions in consistent columns. Status always has a text label as well as a color indicator.
- The video inspector keeps playback, detector selection, history, scores, timeline and review actions together.
- Recent footage uses metadata-seeking previews from real uploaded MP4 streams. Cards open their video inspector, include actual filename/duration/dimensions, and have a visible error fallback. Mobile cards form a horizontally scrollable strip; no fabricated surveillance image is used.
- Experimental and synthetic results remain explicitly identified. Counts and charts use backend records.
- The Experiments workspace provides a selectable experiment ledger, six measured evaluation figures, architecture stages, real loss curves, confusion matrix, data partitions, selection trials and downloadable JSON evidence. Validation-only results have an explicit scope notice. Missing evidence is shown as missing, never filled with example measurements.
- Loading, empty and error states explain the next action. Buttons do not advertise unavailable functions.
- Side navigation becomes horizontally scrollable on small screens; wide data tables scroll inside their panels rather than widening the page.
- Keyboard focus indicators, chart accessibility layers, table headers, accessible action labels and reduced-motion handling are included.

## Verification

Frontend lint, client tests and production build pass. Four Playwright browser tests
pass against the actual Docker application: eight pages, two themes and two
viewports produce 32 screenshots and 32 axe audits with zero detected violations.
Real library filtering, recorded-video playback and review-dialog Cancel/Escape
are verified. Selected rendered screenshots were visually inspected. See
[the full report and reproduction commands](browser-verification.md).

Earlier static checks cover 36 selected text/surface, semantic-state, sidebar and
primary-button combinations (minimum 4.75:1), recorded locally in
`data/reports/vista-design-contrast.json`. Rendered testing additionally found and
corrected page-index opacity, accessible-name mismatches and mobile scroll-region
focus. Static tokens alone had not detected these issues.

Screenshots and browser traces stay in ignored `data/reports/browser/`, because
footage previews can appear in them. This verifies headless Edge and mobile
emulation; it is not full accessibility certification or a native-mobile audit.
