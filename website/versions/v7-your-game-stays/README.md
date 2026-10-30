# V7: Your game stays

The homepage that was live at skillytics.pro from the night of 4 October 2026 (with the
iPhone fixes of PR #10) until V8 ("Find yourself in the game") replaced it on 5 October.
A snapshot from commit `8c30adb`: its own copy of the page, script and styles. Its
script uses the root modules (`../../../src/modules/...`); the changes V8 made to them
(`card.js`, `scenes.js`, `territory.js`, `timeline.js`) keep V7's behaviour, except the
hero now keeps moving on phones while the page scrolls.

Hero "How good can you still become?", "Every week" (an ordinary game fading away: *Your
game shouldn't.*), the real pilot match replayed from above until one player's path is
left, "The next game" (three small pitches: see one thing, try it once, see it show up),
"Your card" filling in its zones from Match 01 to 20, then the early-pilot invitation
and FAQ.

Preview: `npm run dev` in `website/`, then `/versions/v7-your-game-stays/`.
