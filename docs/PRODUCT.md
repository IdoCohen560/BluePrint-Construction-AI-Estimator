# Product context

register: product

## Product purpose

BluePrint turns construction drawings (PDF, PNG, JPG, DXF, vector JSON, ZIPs, or whole folders) into a first-pass wall takeoff and a priced material suggestion. It detects walls with computer vision, reads each sheet's drawing scale from the title block (PDF text, then OCR, then defaults, each with a confidence score), converts wall runs to linear feet and wall area, and ranks one catalog SKU per trade with tree-based models. Exports: wall-overlay PNG/PDF, an Excel estimate, and a populated stucco bid spreadsheet.

Built for CSUN Introduction to Machine Learning (Fall 2026) by Ido Cohen and Sannia Jean.

## Users

- Estimators and small contractors (stucco, drywall, framing) preparing bids from architectural plan sets. They work at a desk in an office, in daylight, on a laptop or a single monitor, and switch between the plan PDF, the tool, and a spreadsheet.
- Course reviewers and recruiters checking that the ML pipeline runs end to end.

They need to trust numbers enough to review them, see where a number came from (which sheet, which scale, which walls), and choose which sheets count toward the bid.

## Tone

Plain, precise, trade vocabulary (takeoff, linear feet, sheet, trade, bid). No hype, no AI theatrics. Every number shows its unit and source.

## Strategic principles

1. Show the evidence: the wall overlay sits next to the input, and scale method plus confidence sit next to every sheet.
2. The user decides: the floor-plan classifier is a hint, never a gate; the "include in bid" toggle is the source of truth for totals.
3. One accent, used for the primary action; everything else is neutral so drawings and numbers stay the loudest things on screen.
4. Light theme: drawings are black line work on white paper, and estimators compare against printed or PDF sheets.

## Anti-references

- Dark "AI dashboard" styling with neon accents or gradients.
- Emoji as status icons.
- Hero metrics with big decorative numbers detached from their sheet.
- Hiding the scale assumption behind a single total.
