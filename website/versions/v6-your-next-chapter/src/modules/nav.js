// Header condensation, mobile menu, exclusive FAQ accordion, footer year.

export function initNav() {
  const header = document.querySelector('[data-site-header]');
  const toggle = document.querySelector('[data-menu-toggle]');
  const links = document.querySelector('[data-nav-links]');

  if (header) {
    const onScroll = () => header.classList.toggle('is-scrolled', window.scrollY > 24);
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  if (toggle && links) {
    const menuLinks = links.querySelectorAll('a');
    const mobileQuery = window.matchMedia('(max-width: 680px)');

    const syncMobileVisibility = (closed) => {
      if (!mobileQuery.matches) {
        links.removeAttribute('aria-hidden');
        menuLinks.forEach((link) => link.removeAttribute('tabindex'));
        return;
      }
      links.setAttribute('aria-hidden', closed);
      menuLinks.forEach((link) => link.setAttribute('tabindex', closed ? '-1' : '0'));
    };

    const close = ({ restoreFocus = false } = {}) => {
      toggle.setAttribute('aria-expanded', 'false');
      toggle.setAttribute('aria-label', 'Open navigation');
      links.classList.remove('is-open');
      syncMobileVisibility(true);
      if (restoreFocus) toggle.focus({ preventScroll: true });
    };

    const open = () => {
      toggle.setAttribute('aria-expanded', 'true');
      toggle.setAttribute('aria-label', 'Close navigation');
      links.classList.add('is-open');
      syncMobileVisibility(false);
    };

    toggle.addEventListener('click', () => {
      const isOpen = toggle.getAttribute('aria-expanded') === 'true';
      if (isOpen) close();
      else open();
    });
    menuLinks.forEach((link) => link.addEventListener('click', () => {
      close({ restoreFocus: mobileQuery.matches });
    }));
    window.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
        close({ restoreFocus: true });
      }
    });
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
