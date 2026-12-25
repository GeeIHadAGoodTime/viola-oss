// @vitest-environment node
/** The real player page (ui/static/webviews/youtube_iframe_v3.html), run as a browser would. */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { JSDOM, VirtualConsole } from 'jsdom';
import { expect, it } from 'vitest';

const PAGE = fileURLToPath(new URL('../../../static/webviews/youtube_iframe_v3.html', import.meta.url));

it('shows the reason the app gives instead of a player error code', async () => {
  const { window } = new JSDOM(readFileSync(PAGE, 'utf8'), {
    url: 'http://localhost:8756/static/webviews/youtube_iframe_v3.html?video=abc',
    runScripts: 'dangerously',
    virtualConsole: new VirtualConsole(),
  });
  await new Promise((resolve) => { window.addEventListener('load', resolve); });
  const error = window.document.getElementById('error-message');
  error.textContent = 'HTML5 player error';

  window.dispatchEvent(new window.MessageEvent('message', {
    data: { type: 'control', command: 'showError', text: 'This PC is missing WebView2.' },
  }));

  expect(error.textContent).toBe('This PC is missing WebView2.');
  expect(error.style.display).toBe('block');
  window.close();
});
