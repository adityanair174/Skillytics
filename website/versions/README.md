# Skillytics website versions

Each direction lives in its own folder so the visual language can evolve without losing the work that came before it.

Run the dev server from `website/`, then open:

- `/versions/` — visual version shelf
- `/` — the live homepage (V8, "Find yourself in the game")

## Live directions

- `/versions/v1-matchbook/` — preserved snapshot of the Matchbook direction ("Your last game is a clue")
- `/versions/v2-field-report/` — the physical-to-digital Field Report direction
- `/versions/v3-floodlight/` — the FLOODLIGHT story-first direction ("See the player you're becoming"), including its full creative spec in `FLOODLIGHT.md` and 3 passing tests

## Past homepages

- `/versions/v7-your-game-stays/` — the V7 homepage, live at skillytics.pro from 4 October 2026 (night) until V8 (the root page, "Find yourself in the game") replaced it on 5 October
- `/versions/v6-your-next-chapter/` — the V6 homepage, live at skillytics.pro from 4 October 2026 until V7 ("Your game stays") replaced it

## Archive

Superseded, kept for lineage:

- `/versions/v8-find-yourself/` — the first cut of V8 as a shelf candidate, before the reworked version became the root page
- `/versions/archive-2026-07-12-liquid-glass/` — the lime/cyan liquid-glass build
- `/versions/archive-2026-05-06-original/` — the earliest single-file homepage

The versions reuse the website's sample pipeline assets through relative paths. That keeps each page easy to compare while leaving the root site and source data untouched.

## Provenance note

Before 2026-09-05 the directions were scattered: two lived only as untracked
working-tree edits, one lived only in a separate git worktree, and two were
excluded from git entirely by the `website/design-backup-*/` ignore rule. None
were committed. They are now all folders under this directory and all tracked.
