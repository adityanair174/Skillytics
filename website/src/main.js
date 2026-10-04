import "./styles/main.css";
import { initStory } from "./modules/story.js";
import { initNav } from "./modules/nav.js";
import { mountTerritoryHero } from "./modules/territory.js";
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
if (!reducedMotion.matches) {
  initStory();
  requestAnimationFrame(() => document.querySelector("[data-hero-story]").classList.add("story-ready"));
} else document.querySelectorAll("[data-thought]").forEach((thought, index) => thought.setAttribute("aria-hidden", String(index !== 3)));
initNav();
const canvas = document.querySelector("[data-hero-pitch]");
if (canvas) mountTerritoryHero(canvas, "/data/territory_hero.json");
if ("IntersectionObserver" in window) {
  const reveals = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add("is-visible");
      reveals.unobserve(entry.target);
    });
  }, { threshold: 0.08 });
  document.querySelectorAll("[data-reveal]").forEach((element) => reveals.observe(element));
  document.documentElement.classList.add("js-ready");
}
const progress = document.querySelector(".scroll-progress i");
let progressFrame = null;
function updateProgress() {
  if (progressFrame !== null) return;
  progressFrame = requestAnimationFrame(() => {
    progressFrame = null;
    const distance = document.documentElement.scrollHeight - window.innerHeight;
    progress.style.transform = `scaleX(${distance > 0 ? Math.min(1, Math.max(0, window.scrollY / distance)) : 0})`;
  });
}
window.addEventListener("scroll", updateProgress, { passive: true });
window.addEventListener("resize", updateProgress, { passive: true });
updateProgress();
const slider = document.querySelector("#reveal-range");
const comparison = document.querySelector("[data-compare-stage]");
slider.addEventListener("input", () => comparison.style.setProperty("--split", `${slider.value}%`));
const journey = {
  1: { matches: "01", distance: "3.2", milestones: "01", label: "01 / A starting point", copy: "You can finally see the work you put in. Your first match becomes your baseline.", footer: "THE STORY HAS STARTED" },
  10: { matches: "10", distance: "3.8", milestones: "02", label: "10 / Finding your pattern", copy: "The runs you keep making. The spaces you keep finding. Individual matches start to reveal your playing identity.", footer: "FINDING YOUR OWN GAME" },
  20: { matches: "20", distance: "4.1", milestones: "03", label: "20 / Look how far you\u2019ve come", copy: "A growing record of showing up. You have more than a memory of your progress. You have a story to take forward.", footer: "STILL BECOMING. ALWAYS." }
};
let selectedMatch = 1;
const matchButtons = document.querySelectorAll("[data-match]");
const cardStats = Object.fromEntries(["matches", "distance", "milestones"].map((key) => [key, document.querySelector(`[data-card-${key}]`)]));
const journeyLabel = document.querySelector("[data-journey-label]");
const journeyCopy = document.querySelector("[data-journey-copy]");
const cardFooter = document.querySelector(".card-footer span");
matchButtons.forEach((button) => {
  button.addEventListener("click", () => {
    const nextMatch = Number(button.dataset.match);
    if (selectedMatch === nextMatch) return;
    selectedMatch = nextMatch;
    const entry = journey[selectedMatch];
    matchButtons.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    Object.entries(cardStats).forEach(([key, element]) => {
      element.textContent = entry[key];
    });
    journeyLabel.textContent = entry.label;
    journeyCopy.textContent = entry.copy;
    cardFooter.textContent = entry.footer;
  });
});
const dialog = document.querySelector("#access-dialog");
const form = document.querySelector("[data-access-form]");
const result = document.querySelector("[data-access-result]");
document.querySelector("[data-open-access]").addEventListener("click", () => dialog.showModal());
document.querySelector("[data-close-access]").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => {
  const rect = dialog.getBoundingClientRect();
  if (event.target === dialog && (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom)) dialog.close();
});
dialog.addEventListener("close", () => {
  form.reset();
  form.hidden = false;
  result.hidden = true;
  result.replaceChildren();
  form.querySelectorAll("input").forEach((input) => input.setCustomValidity(""));
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  const values = new FormData(form);
  const name = String(values.get("name")).trim();
  const city = String(values.get("city")).trim();
  if (!name || !city) {
    const input = form.elements.namedItem(!name ? "name" : "city");
    input.setCustomValidity("Please enter more than spaces.");
    input.reportValidity();
    return;
  }
  const heading = document.createElement("strong");
  heading.textContent = `${name}, let’s start a conversation.`;
  const message = document.createElement("p");
  message.textContent = "Open your email draft below, then send it to register your interest in the pilot.";
  const email = document.createElement("a");
  email.className = "button";
  email.textContent = "Open email draft ↗";
  const body = `Hi Skillytics,\n\nI'm ${name} and I play football in ${city}. I'd like to hear about the early pilot.\n\nThanks,\n${name}`;
  email.href = `mailto:nairaditya281994@gmail.com?subject=${encodeURIComponent("Skillytics early pilot enquiry")}&body=${encodeURIComponent(body)}`;
  const note = document.createElement("small");
  note.textContent = "Nothing is sent until you send the email. You can also write directly to nairaditya281994@gmail.com. Pilot availability will be confirmed by email.";
  result.replaceChildren(heading, message, email, note);
  result.hidden = false;
  form.hidden = true;
});
form.addEventListener("input", (event) => event.target.setCustomValidity?.(""));
const saveButton = document.querySelector("[data-save-card]");
const saveStatus = document.querySelector("[data-save-status]");
saveButton.addEventListener("click", async () => {
  saveButton.disabled = true;
  saveStatus.textContent = "Preparing your concept card\u2026";
  try {
    const entry = journey[selectedMatch];
    const photo = new Image();
    photo.src = "/assets/media/home-campaign.jpg";
    await photo.decode();
    await document.fonts.ready;
    const output = document.createElement("canvas");
    output.width = 800;
    output.height = 1160;
    const ctx = output.getContext("2d");
    ctx.fillStyle = "#18231b";
    ctx.fillRect(0, 0, 800, 1160);
    ctx.fillStyle = "#eeeee5";
    ctx.font = 'bold 34px "Space Grotesk", sans-serif';
    ctx.fillText("skillytics\xAE", 44, 65);
    ctx.font = '15px "DM Mono", monospace';
    ctx.fillText("PLAYER ID / 0007", 555, 61);
    ctx.drawImage(photo, 660, 60, 740, 850, 18, 100, 764, 565);
    const fade = ctx.createLinearGradient(0, 490, 0, 690);
    fade.addColorStop(0, "#18231b00");
    fade.addColorStop(1, "#18231b");
    ctx.fillStyle = fade;
    ctx.fillRect(18, 490, 764, 200);
    ctx.fillStyle = "#cbfa73";
    ctx.font = '180px "Space Grotesk", sans-serif';
    ctx.fillText("07", 40, 300);
    ctx.font = '15px "DM Mono", monospace';
    ctx.fillText("YOUR PLAYING IDENTITY", 44, 705);
    ctx.fillStyle = "#eeeee5";
    ctx.font = '64px "Space Grotesk", sans-serif';
    ctx.fillText(document.querySelector(".card-info h3").textContent, 44, 785);
    ctx.font = '22px "Manrope", sans-serif';
    ctx.fillText(document.querySelector(".card-info > p").textContent, 44, 828);
    ctx.strokeStyle = "#60734f";
    ctx.beginPath();
    ctx.moveTo(44, 870);
    ctx.lineTo(756, 870);
    ctx.stroke();
    [[entry.matches, "MATCHES"], [entry.distance, "KM / MATCH"], [entry.milestones, "MILESTONES"]].forEach(([value, label], index) => {
      const x = 44 + index * 245;
      ctx.fillStyle = "#cbfa73";
      ctx.font = '62px "Space Grotesk", sans-serif';
      ctx.fillText(value, x, 952);
      ctx.fillStyle = "#bacaaf";
      ctx.font = '14px "DM Mono", monospace';
      ctx.fillText(label, x, 987);
    });
    ctx.fillStyle = "#eeeee5";
    ctx.font = '15px "DM Mono", monospace';
    ctx.fillText(entry.footer, 44, 1065);
    ctx.fillStyle = "#bacaaf";
    ctx.font = '13px "DM Mono", monospace';
    ctx.fillText("CONCEPT PREVIEW / ILLUSTRATIVE PLAYER & METRICS", 44, 1115);
    const blob = await new Promise((resolve) => output.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("Card export unavailable");
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `skillytics-player-07-match-${entry.matches}-concept.png`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1e4);
    saveStatus.textContent = "Your concept card is ready. Check your downloads.";
  } catch {
    saveStatus.textContent = "The card couldn\u2019t be prepared. Please try again.";
  } finally {
    saveButton.disabled = false;
  }
});
