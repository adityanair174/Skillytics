// Simple pages (privacy): the site's styles and footer year, none of the homepage's motion.
import "./styles/main.css";

const year = document.querySelector("[data-current-year]");
if (year) year.textContent = String(new Date().getFullYear());
