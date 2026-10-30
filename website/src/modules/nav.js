// Header, responsive stadium navigation, FAQ accordion and footer year.

export function initNav() {
  const header = document.querySelector('[data-site-header]');
  const toggle = document.querySelector('[data-menu-toggle]');
  const links = document.querySelector('[data-nav-links]');

  if (header) {
    // Read the scroll once per frame and touch the page only when the state changes:
    // reading scrollY straight from every scroll event made Chrome lay the page out mid-scroll.
    // Past the hero (whose own button has scrolled away), the header offers Join: the hero's
    // end is measured on load and resize, never during a scroll.
    let scrolled = null;
    let past = null;
    let frame = null;
    let heroEnd = Infinity;
    const hero = document.querySelector?.('[data-hero-story]');
    const measureHero = () => {
      heroEnd = hero ? hero.offsetTop + hero.offsetHeight - window.innerHeight * 0.6 : Infinity;
    };
    const sync = () => {
      frame = null;
      const now = window.scrollY > 24;
      if (now !== scrolled) {
        scrolled = now;
        header.classList.toggle('is-scrolled', now);
        document.documentElement?.classList.toggle('has-scrolled', now);
      }
      const beyond = window.scrollY > heroEnd;
      if (beyond !== past) {
        past = beyond;
        document.documentElement?.classList.toggle('past-hero', beyond);
      }
    };
    const request = () => { if (frame === null) frame = requestAnimationFrame(sync); };
    window.addEventListener('scroll', request, { passive: true });
    window.addEventListener('resize', () => { measureHero(); request(); }, { passive: true });
    window.addEventListener('load', () => { measureHero(); request(); });
    measureHero();
    sync();
  }

  if (toggle && links) {
    const menuLinks = links.querySelectorAll('a');
    const stadium = Boolean(document.querySelector('[data-stadium-nav]'));
    let discovered = false;
    try { discovered = window.sessionStorage?.getItem('skillytics-menu-discovered') === '1'; } catch { /* Private browsing still works. */ }
    if (stadium && !discovered) toggle.classList.add('is-undiscovered');
    const mobileQuery = window.matchMedia('(max-width: 680px)');
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let rollAnimations = [];
    const stopRoll = () => {
      rollAnimations.forEach((animation) => animation.cancel());
      rollAnimations = [];
    };
    const rollFromGate = () => {
      stopRoll();
      if (!stadium || reducedMotion.matches) return;
      const gate = toggle.querySelector('.stadium-icon__entry');
      if (!gate || !menuLinks[0]?.animate) return;
      // Measure the actual entrance, so every ticket starts at the same gate
      // on desktop and phones. Layout is read only when opening the menu.
      const entrance = gate.getBoundingClientRect();
      const layouts = [...menuLinks].map((link) => link.getBoundingClientRect());
      rollAnimations = [...menuLinks].map((link, index) => {
        const rect = layouts[index];
        const dx = entrance.left + entrance.width / 2 - rect.left - rect.width / 2;
        const dy = entrance.bottom - rect.top;
        return link.animate([
          { transform: `translate(${dx}px, ${dy}px) rotateX(-42deg) scale(.07, .35)`, opacity: 0 },
          { transform: `translate(${dx * .72}px, ${dy * .72}px) rotateX(-20deg) scale(.4, .82)`, opacity: .55, offset: .28 },
          { transform: `translate(${dx * .1}px, ${dy * .1}px) rotateX(-5deg) scale(.94, 1)`, opacity: .95, offset: .72 },
          { transform: 'translate(0, 0) rotateX(0deg) scale(1)', opacity: 1 },
        ], { duration: 540, delay: 140 + index * 70, easing: 'cubic-bezier(.22,.61,.36,1)', fill: 'backwards' });
      });
    };
    reducedMotion.addEventListener?.('change', () => { if (reducedMotion.matches) stopRoll(); });

    const syncMobileVisibility = (closed) => {
      if (!stadium && !mobileQuery.matches) {
        links.removeAttribute('aria-hidden');
        menuLinks.forEach((link) => link.removeAttribute('tabindex'));
        return;
      }
      if (stadium) links.inert = closed;
      links.setAttribute('aria-hidden', closed);
      menuLinks.forEach((link) => link.setAttribute('tabindex', closed ? '-1' : '0'));
    };

    const close = ({ restoreFocus = false } = {}) => {
      toggle.setAttribute('aria-expanded', 'false');
      toggle.setAttribute('aria-label', 'Open navigation');
      stopRoll();
      links.classList.remove('is-open');
      toggle.classList.remove('is-open');
      syncMobileVisibility(true);
      if (restoreFocus) toggle.focus({ preventScroll: true });
    };

    const open = () => {
      toggle.setAttribute('aria-expanded', 'true');
      toggle.setAttribute('aria-label', 'Close navigation');
      links.classList.add('is-open');
      toggle.classList.add('is-open');
      toggle.classList.remove('is-undiscovered');
      if (stadium) {
        try { window.sessionStorage?.setItem('skillytics-menu-discovered', '1'); } catch { /* The hint still stops for this page. */ }
      }
      syncMobileVisibility(false);
      rollFromGate();
    };

    toggle.addEventListener('click', () => {
      const isOpen = toggle.getAttribute('aria-expanded') === 'true';
      if (isOpen) close();
      else open();
    });
    menuLinks.forEach((link) => link.addEventListener('click', () => {
      close({ restoreFocus: stadium || mobileQuery.matches });
    }));
    window.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
        close({ restoreFocus: true });
      }
    });
    if (stadium) {
      toggle.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowDown') return;
        event.preventDefault();
        open();
        menuLinks[0]?.focus({ preventScroll: true });
      });
      document.addEventListener('click', (event) => {
        if (!header.contains(event.target)) close();
      });
      document.addEventListener('focusin', (event) => {
        if (!header.contains(event.target)) close();
      });
    }
    mobileQuery.addEventListener?.('change', () => close());
    close();
  }

  const faq = document.querySelector('[data-faq]');
  if (faq) {
    faq.querySelectorAll('details').forEach((item) => {
      item.addEventListener('toggle', () => {
        if (!item.open) return;
        faq.querySelectorAll('details[open]').forEach((other) => {
          if (other !== item) other.open = false;
        });
      });
    });
  }

  const year = document.querySelector('[data-current-year]');
  if (year) year.textContent = String(new Date().getFullYear());
}
