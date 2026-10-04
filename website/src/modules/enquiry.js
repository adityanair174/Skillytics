const CONTACT_EMAIL = 'nairaditya281994@gmail.com';

function copyButton(label, text, confirmation, status) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'copy-button';
  button.textContent = label;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = confirmation;
    } catch {
      status.textContent = `Copy did not work here. The address is ${CONTACT_EMAIL}.`;
    }
  });
  return button;
}

export function initEnquiry() {
  const dialog = document.querySelector('#access-dialog');
  const form = document.querySelector('[data-access-form]');
  const result = document.querySelector('[data-access-result]');
  if (!dialog || !form || !result) return;

  document.querySelectorAll('[data-open-access]').forEach((trigger) => {
    trigger.addEventListener('click', (event) => {
      event.preventDefault();
      dialog.showModal();
    });
  });
  dialog.querySelector('[data-close-access]').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (event) => {
    const rect = dialog.getBoundingClientRect();
    const outside = event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom;
    if (event.target === dialog && outside) dialog.close();
  });
  dialog.addEventListener('close', () => {
    form.reset();
    form.hidden = false;
    result.hidden = true;
    result.replaceChildren();
  });
  form.addEventListener('input', (event) => event.target.setCustomValidity?.(''));
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const values = new FormData(form);
    const name = String(values.get('name')).trim();
    const city = String(values.get('city')).trim();
    if (!name || !city) {
      const input = form.elements.namedItem(!name ? 'name' : 'city');
      input.setCustomValidity('Please enter more than spaces.');
      input.reportValidity();
      return;
    }

    const subject = 'Skillytics early pilot enquiry';
    const body = `Hi Skillytics,\n\nI'm ${name} and I play football in ${city}. I'd like to hear about the early pilot.\n\nThanks,\n${name}`;
    const heading = document.createElement('strong');
    heading.textContent = `${name}, let’s start a conversation.`;
    const message = document.createElement('p');
    message.textContent = 'Open the email draft below, then send it to register your interest.';
    const email = document.createElement('a');
    email.className = 'button';
    email.textContent = 'Open email draft ↗';
    email.href = `mailto:${CONTACT_EMAIL}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
    const fallback = document.createElement('div');
    fallback.className = 'copy-fallback';
    const address = document.createElement('p');
    address.className = 'copy-address';
    address.textContent = `No email app? Send it from anywhere to ${CONTACT_EMAIL}.`;
    const copied = document.createElement('span');
    copied.setAttribute('role', 'status');
    fallback.append(
      address,
      copyButton('Copy the address', CONTACT_EMAIL, 'Address copied.', copied),
      copyButton('Copy the message', `${subject}\n\n${body}`, 'Message copied. Paste it into any email.', copied),
      copied,
    );
    const note = document.createElement('small');
    note.textContent = 'Nothing is sent until you send the email. Pilot availability will be confirmed by email.';
    result.replaceChildren(heading, message, email, fallback, note);
    result.hidden = false;
    form.hidden = true;
  });
}
