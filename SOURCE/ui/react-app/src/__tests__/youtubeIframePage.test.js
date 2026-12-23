/**
 * ui/static/webviews/youtube_iframe_v3.html talks to whoever hosts it: the
 * React page around its <iframe>, or the desktop's WebView2 control.
 */
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { describe, expect, it, vi } from 'vitest';

const html = readFileSync(
  resolve(dirname(fileURLToPath(import.meta.url)), '../../../static/webviews/youtube_iframe_v3.html'), 'utf8',
);
const script = html.split('<script>')[1].split('</script>')[0];

function load({ native = false, framed = true } = {}) {
  const handlers = [];
  const hostHandlers = [];
  const parent = { postMessage: vi.fn() };
  const host = { postMessage: vi.fn(), addEventListener: (_type, fn) => hostHandlers.push(fn) };
  const window = {
    location: { search: '?video=abc&autoplay=1', origin: 'http://localhost:8756', href: '', protocol: 'http:', host: '' },
    addEventListener: (type, fn) => { if (type === 'message') handlers.push(fn); },
    postMessage: vi.fn(),
  };
  window.parent = framed ? parent : window;
  if (native) window.chrome = { webview: host };
  const context = {
    window, URLSearchParams, setTimeout: vi.fn(), setInterval: vi.fn(), navigator: { userAgent: '' },
    console: { log() {}, warn() {}, error() {} },
    document: { referrer: '', readyState: 'complete', getElementById: () => null, querySelector: () => null },
  };
  vm.runInNewContext(script, context);
  const player = { pauseVideo: vi.fn(), playVideo: vi.fn(), setVolume: vi.fn() };
  window.violaYoutube._player = player;
  return {
    window, parent, host, hostHandlers, player,
    post: (type, payload) => context.postState(type, payload),
    fromWindow: (data, source) => handlers.forEach((fn) => fn({ data, source })),
  };
}

const PAUSE = { type: 'control', command: 'pause' };

describe('in an iframe', () => {
  it.each([false, true])('posts to the parent and obeys it (inside WebView2: %s)', (native) => {
    const page = load({ native });
    page.post('yt_iframe_state', { state: 1 });
    expect(page.parent.postMessage).toHaveBeenCalledWith({ type: 'yt_iframe_state', payload: { state: 1 } }, '*');
    page.fromWindow(PAUSE, page.parent);
    expect(page.player.pauseVideo).toHaveBeenCalledTimes(1);
    expect(page.hostHandlers).toHaveLength(0);
  });
});

describe('hosted by the native control', () => {
  it('posts each message once, to the host only', () => {
    const page = load({ native: true, framed: false });
    page.post('yt_iframe_state', { state: 1 });
    page.window.violaDiagnostics.sendToParent();
    expect(page.host.postMessage.mock.calls.map(([m]) => m.type)).toEqual(['yt_iframe_state', 'yt_diagnostics']);
    expect(page.window.postMessage).not.toHaveBeenCalled();
  });

  it('obeys the host, and not a frame inside the page', () => {
    const page = load({ native: true, framed: false });
    page.hostHandlers.forEach((fn) => fn({ data: { type: 'control', command: 'setVolume', level: 30 } }));
    expect(page.player.setVolume).toHaveBeenCalledWith(30);
    page.fromWindow(PAUSE, { name: 'youtube frame' });
    expect(page.player.pauseVideo).not.toHaveBeenCalled();
  });
});
