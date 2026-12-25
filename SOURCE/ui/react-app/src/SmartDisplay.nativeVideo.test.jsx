/**
 * The hub's YouTube player in the desktop's native WebView2 control
 * (utils/nativeVideo.js). YouTube stops playback after ~45 s in the browser
 * this page runs in, so on Windows the shell lays a native player over the
 * video area. These tests drive SmartDisplay with a fake desktop bridge and
 * check which player it picks, what it tells the shell, and that a player that
 * YouTube stopped does not stand at "loading" for ever.
 */
import { act, render, screen, waitFor, cleanup, fireEvent } from './test/test-utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import SmartDisplay from './SmartDisplay';
import { resetNativeVideoForTest } from './utils/nativeVideo';

const harness = vi.hoisted(() => ({ overlay: null, chatResponse: null, player: null }));

vi.mock('./hooks/usePlayerState', () => ({
  usePlayerState: () => harness.player,
}));
vi.mock('./hooks/useSettings', () => ({ useSettings: () => ({
  settings: { voice_mode: 'push_to_talk' }, loading: false, hasSettingsSnapshot: true, voiceStatus: null,
  updateSetting: vi.fn(), refreshSettings: vi.fn(),
}) }));
vi.mock('./components/auth/cloudSurface', () => ({ isCloudSurface: () => false, isSpokeRoute: () => false }));
vi.mock('./hooks/useAuth', () => ({ useAuth: () => ({ user: null, status: 'signedOut' }) }));
vi.mock('./hooks/useVoiceOnboarding', () => ({ useVoiceOnboarding: () => ({ isActive: false }) }));
vi.mock('./hooks/useHandsFreeWake', () => ({ useHandsFreeWake: () => [false, vi.fn()] }));
vi.mock('./hooks/useBrowserWakeWord', () => ({ useBrowserWakeWord: () => ({ status: 'off' }) }));
vi.mock('./sentryClient', () => ({ syncSentrySettings: vi.fn(), openSentryUserFeedback: vi.fn() }));
vi.mock('./components/SettingsModal', () => ({
  default: ({ isOpen }) => (isOpen ? <div role="dialog" aria-label="Settings" /> : null),
}));

const VIDEO = 'OqqCctAhISQ';
const noop = () => {};

function makePlayer(extra = {}) {
  return {
    is_playing: true,
    now_playing: { id: 't1', title: 'November', artist: 'Tyler', video_id: VIDEO, provider: 'youtube_iframe' },
    queue: [],
    hasQueueSnapshot: true,
    volume: 80,
    position: 10,
    duration: 200,
    position_percentage: 5,
    yt_hub_muted: false,
    hub_local_playback_active: false,
    cef_active: false,
    connected: true,
    connectCount: 1,
    send: vi.fn(),
    setLocalIsPlaying: noop,
    setDiagnosticRequestCallback: noop,
    setErrorCallback: noop,
    setSpokeMessageCallback: noop,
    setOverlayCallback: (cb) => { harness.overlay = cb; },
    setAgentProgressCallback: noop,
    setDisplayPriorityCallback: noop,
    setAgentFrameCallback: noop,
    setPlaybackCommandCallback: noop,
    setChatResponseCallback: noop,
    setCalendarUpdateCallback: noop,
    setDisconnectCallback: noop,
    getWsDebug: () => ({}),
    ...extra,
  };
}

function signal() {
  const listeners = new Set();
  return {
    connect: (fn) => listeners.add(fn),
    disconnect: (fn) => listeners.delete(fn),
    emit: (value) => [...listeners].forEach((fn) => fn(value)),
  };
}

function makeBridge(answer = (callback) => callback(true)) {
  return {
    hideBrowserOverlay: vi.fn(),
    showBrowserOverlay: vi.fn(),
    setBrowserOverlayBounds: vi.fn(),
    setBrowserSurfaceActive: vi.fn(),
    openExternalUrl: vi.fn(),
    setVideoFullscreen: vi.fn(),
    nativeVideoAvailable: vi.fn(answer),
    openNativeVideo: vi.fn(),
    postNativeVideoMessage: vi.fn(),
    setNativeVideoBounds: vi.fn(),
    closeNativeVideo: vi.fn(),
    nativeVideoMessage: signal(),
    nativeVideoFailed: signal(),
    nativeVideoAdded: signal(),
  };
}

const VIDEO_RECT = { x: 100, y: 200, width: 480, height: 270 };
let videoRect;
// jsdom has no layout: what the page would show on top of a point.
let onTop;

beforeEach(() => {
  resetNativeVideoForTest();
  harness.player = makePlayer();
  harness.overlay = null;
  window.viola = makeBridge();
  videoRect = VIDEO_RECT;
  onTop = () => screen.queryByTestId('native-video-surface');
  document.elementFromPoint = (x, y) => onTop(x, y);
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function rect() {
    const { x, y, width, height } = this.dataset?.testid === 'native-video-surface'
      ? videoRect
      : { x: 0, y: 0, width: window.innerWidth, height: window.innerHeight };
    return { x, y, width, height, left: x, top: y, right: x + width, bottom: y + height };
  });
  localStorage.clear();
  vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.resolve({
    ok: true, json: async () => ({ completed: true, settings: {}, data: {}, threads: [] }),
  }));
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  delete window.viola;
  delete document.elementFromPoint;
  vi.restoreAllMocks();
});

async function mount(props) {
  let view;
  await act(async () => { view = render(<SmartDisplay {...props} />); });
  return view;
}
async function show(view, player) {
  harness.player = player;
  await act(async () => { view.rerender(<SmartDisplay />); });
}
const iframe = () => screen.queryByTitle('YouTube video player');
const surface = () => screen.queryByTestId('native-video-surface');
const lastBounds = () => window.viola.setNativeVideoBounds.mock.calls.at(-1);
const isVisible = () => lastBounds()?.[4];
const fromPlayer = (type, payload) => act(async () => {
  window.viola.nativeVideoMessage.emit(JSON.stringify({ type, payload: { videoId: VIDEO, ...payload } }));
});
const sentTo = (action) => harness.player.send.mock.calls.map(([m]) => m).filter((m) => m.action === action);

describe('which player the hub uses', () => {
  it('opens the native player and never mounts the iframe', async () => {
    const view = await mount();

    expect(surface()).toBeInTheDocument();
    expect(iframe()).toBeNull();
    expect(window.viola.openNativeVideo).toHaveBeenCalledTimes(1);
    const [url] = window.viola.openNativeVideo.mock.calls[0];
    expect(url).toMatch(/^\/static\/webviews\/youtube_iframe_v3\.html\?/);
    expect(url).toContain(`video=${VIDEO}`);
    expect(lastBounds()).toEqual([100, 200, 480, 270, true]);

    view.unmount();
    expect(window.viola.closeNativeVideo).toHaveBeenCalledTimes(1);
  });

  it('opens the next song in the native player', async () => {
    const view = await mount();
    await show(view, makePlayer({ now_playing: { id: 't2', title: 'Next', video_id: 'next-video', provider: 'youtube_iframe' } }));

    expect(window.viola.openNativeVideo).toHaveBeenCalledTimes(2);
    expect(window.viola.openNativeVideo.mock.calls[1][0]).toContain('video=next-video');
    expect(iframe()).toBeNull();
  });

  it('waits for the real bridge behind the placeholder', async () => {
    const bridge = window.viola;
    window.viola = { __pending: true };
    await mount();
    expect(iframe()).toBeNull();

    window.viola = bridge;
    await act(async () => { window.dispatchEvent(new Event('viola-bridge-ready')); });
    expect(surface()).toBeInTheDocument();
    expect(iframe()).toBeNull();
  });

  it.each([
    ['the shell has no native player method', () => { delete window.viola.nativeVideoAvailable; }],
    ['the shell answers false', () => { window.viola.nativeVideoAvailable = (callback) => callback(false); }],
    ['asking throws', () => { window.viola.nativeVideoAvailable = () => { throw new Error('gone'); }; }],
    ['there is no desktop shell', () => { delete window.viola; }],
  ])('uses the iframe when %s', async (_name, prepare) => {
    const { openNativeVideo } = window.viola;
    prepare();
    await mount();

    expect(iframe()).toBeInTheDocument();
    expect(surface()).toBeNull();
    expect(openNativeVideo).not.toHaveBeenCalled();
  });

  it('uses the iframe when no answer comes, and a late yes only counts for the next song', async () => {
    vi.useFakeTimers();
    let answer;
    window.viola.nativeVideoAvailable = (callback) => { answer = callback; };
    const view = await mount();
    expect(iframe()).toBeNull();

    await act(async () => { await vi.advanceTimersByTimeAsync(1600); });
    expect(iframe()).toBeInTheDocument();

    await act(async () => { answer(true); });
    expect(iframe()).toBeInTheDocument();
    expect(window.viola.openNativeVideo).not.toHaveBeenCalled();

    await show(view, makePlayer({ now_playing: { id: 't2', title: 'Next', video_id: 'next-video', provider: 'youtube_iframe' } }));
    expect(iframe()).toBeNull();
    expect(window.viola.openNativeVideo).toHaveBeenCalledTimes(1);
  });

  it('plays the next song in WebView2 once the shell has added it, and leaves the current one alone', async () => {
    window.viola.nativeVideoAvailable = (callback) => callback(false);
    const view = await mount();
    expect(iframe()).toBeInTheDocument();

    await act(async () => { window.viola.nativeVideoAdded.emit(); });
    expect(iframe()).toBeInTheDocument();

    await show(view, makePlayer({ now_playing: { id: 't2', title: 'Next', video_id: 'next-video', provider: 'youtube_iframe' } }));
    expect(iframe()).toBeNull();
    expect(window.viola.openNativeVideo).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['nativeVideoFailed fires', () => window.viola.nativeVideoFailed.emit('process exited')],
    ['the shell refuses to open the page', () => window.viola.openNativeVideo.mock.calls[0][1](false)],
  ])('falls back to the iframe for the rest of the session when %s', async (_name, fail) => {
    const view = await mount();
    await act(async () => { fail(); });

    expect(surface()).toBeNull();
    expect(iframe()).toBeInTheDocument();
    expect(window.viola.closeNativeVideo).toHaveBeenCalledTimes(1);

    await show(view, makePlayer({ now_playing: { id: 't2', title: 'Next', video_id: 'next-video', provider: 'youtube_iframe' } }));
    expect(iframe()).toBeInTheDocument();
    expect(window.viola.openNativeVideo).toHaveBeenCalledTimes(1);
  });

  it('a speaker keeps its own iframe', async () => {
    await mount({ isSpoke: true });
    expect(iframe()).toBeInTheDocument();
    expect(window.viola.nativeVideoAvailable).not.toHaveBeenCalled();
  });
});

describe('messages', () => {
  it('sends commands to the native player and handles what it posts', async () => {
    const view = await mount();
    await show(view, { ...harness.player, volume: 35 });
    expect(window.viola.postNativeVideoMessage.mock.calls.map(([json]) => JSON.parse(json)))
      .toContainEqual({ type: 'control', command: 'setVolume', level: 35 });

    await fromPlayer('yt_iframe_state', { state: 1 });
    expect(sentTo('youtube_state').at(-1).payload).toMatchObject({ state: 'PLAYING', video_id: VIDEO });
    await fromPlayer('yt_iframe_time', { currentTime: 42, duration: 200, state: 1 });
    expect(sentTo('position_update').at(-1).payload).toMatchObject({ position: 42, video_id: VIDEO });
  });

  it('ignores a page frame that speaks for the native player, the previous video and garbage', async () => {
    await mount();
    await act(async () => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'yt_iframe_state', payload: { state: 0, videoId: VIDEO } }, origin: window.location.origin,
      }));
      window.viola.nativeVideoMessage.emit('not json');
      window.viola.nativeVideoMessage.emit('null');
    });
    await fromPlayer('yt_iframe_time', { currentTime: 43, duration: 200, state: 1, videoId: 'previous' });

    expect(sentTo('youtube_state')).toHaveLength(0);
    expect(sentTo('position_update')).toHaveLength(0);
  });
});

describe('the native player never covers what belongs on top', () => {
  const waitForVisible = (visible) => waitFor(() => expect(isVisible()).toBe(visible));

  it('is parked while the Ctrl+K palette is open and comes back after', async () => {
    await mount();
    await act(async () => { fireEvent.keyDown(document, { key: 'k', ctrlKey: true }); });
    const palette = await screen.findByRole('dialog', { name: 'Command palette' });
    // Parked at the same size, so the player does not resize.
    expect(lastBounds()).toEqual([100, 200, 480, 270, false]);

    await act(async () => { fireEvent.keyDown(palette, { key: 'Escape' }); });
    await waitForVisible(true);
    expect(window.viola.closeNativeVideo).not.toHaveBeenCalled();
  });

  it('is parked behind Settings', async () => {
    await mount();
    await act(async () => {
      window.dispatchEvent(new CustomEvent('viola:ui-action', { detail: { action: 'open_settings', payload: {} } }));
    });
    await screen.findByRole('dialog', { name: 'Settings' });
    expect(isVisible()).toBe(false);
  });

  it('is parked on another stage, and keeps playing', async () => {
    await mount();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /Open chat mode/i })); });
    await waitForVisible(false);
    expect(window.viola.closeNativeVideo).not.toHaveBeenCalled();

    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /Open music mode/i })); });
    await waitForVisible(true);
  });

  it('is parked while the agent browser is on the stage', async () => {
    await mount();
    await act(async () => {
      harness.overlay({
        type: 'browser_overlay_state', visible: true, mode: 'agentic', url: 'https://example.org', agent_busy: true,
        agent_task: { description: 'x', status: 'working', phase: 'acting' },
      });
    });
    await waitForVisible(false);
  });

  it('is parked while anything the page draws overlaps it, such as a toast', async () => {
    await mount();
    // A toast over the bottom right corner only.
    onTop = (x, y) => (x > 500 && y > 420 ? document.body : surface());
    await waitForVisible(false);
    onTop = () => surface();
    await waitForVisible(true);
  });

  it('is parked under a full-window overlay that lets clicks through', async () => {
    await mount();
    const overlay = document.createElement('div');
    overlay.dataset.coversVideo = 'true';
    document.body.appendChild(overlay);
    try {
      await waitForVisible(false);
      // Full screen video hides the rest of the page, overlays included.
      overlay.style.visibility = 'hidden';
      await waitForVisible(true);
    } finally {
      overlay.remove();
    }
  });

  it('follows the video area and is parked once it is scrolled away', async () => {
    await mount();
    videoRect = { ...VIDEO_RECT, y: 150 };
    await act(async () => { window.dispatchEvent(new Event('resize')); });
    expect(lastBounds()).toEqual([100, 150, 480, 270, true]);

    videoRect = { ...VIDEO_RECT, y: -60 };
    await act(async () => { document.dispatchEvent(new Event('scroll')); });
    expect(lastBounds()).toEqual([100, 0, 480, 210, true]);

    videoRect = { ...VIDEO_RECT, y: -200 };
    await act(async () => { document.dispatchEvent(new Event('scroll')); });
    expect(isVisible()).toBe(false);
  });
});

describe('error 5 in the page player when WebView2 is the reason', () => {
  async function stopInIframe(problem) {
    vi.useFakeTimers();
    window.viola.nativeVideoAvailable = (callback) => callback(false);
    if (problem !== undefined) window.viola.nativeVideoRuntimeProblem = (callback) => callback(problem);
    await mount();
    const post = vi.spyOn(iframe().contentWindow, 'postMessage');
    await act(async () => {
      window.dispatchEvent(new MessageEvent('message', {
        origin: window.location.origin,
        data: { type: 'yt_iframe_error', payload: { error: 5, fatal: false, videoId: VIDEO } },
      }));
      await vi.advanceTimersByTimeAsync(5100);
    });
    return post.mock.calls.map(([m]) => m).find((m) => m.command === 'showError')?.text;
  }

  it.each([
    ['missing', /this PC is missing Microsoft Edge WebView2 Runtime\. Install it from/],
    ['outdated', /WebView2 Runtime on this PC is too old\. Install the current version from/],
  ])('says what is wrong and what to do when it is %s', async (problem, text) => {
    expect(await stopInIframe(problem)).toMatch(text);
    expect(screen.getByText(text)).toBeInTheDocument();
  });

  it('says Viola is adding it while that is still going on', async () => {
    const text = /Viola is adding a Microsoft component that music needs\. The song goes on when it is ready\./;
    expect(await stopInIframe('installing')).toMatch(text);
    expect(screen.getByText(text)).toBeInTheDocument();
  });

  it('asks again when the song stops, because adding it can fail after the page opened', async () => {
    const answers = ['installing', 'missing'];
    window.viola.nativeVideoRuntimeProblem = (callback) => callback(answers.length > 1 ? answers.shift() : answers[0]);
    expect(await stopInIframe()).toMatch(/Install it from/);
    expect(screen.queryByText(/Viola is adding/)).toBeNull();
  });

  it.each([['another reason', ''], ['a shell that cannot say', undefined]])('does not blame WebView2 for %s', async (_name, problem) => {
    expect(await stopInIframe(problem)).toBeUndefined();
    expect(screen.queryByText(/WebView2/)).toBeNull();
    expect(screen.getByText(/YouTube stopped this song\./)).toBeInTheDocument();
  });
});

describe('a song YouTube stopped in the page player goes on in WebView2', () => {
  const wait = (ms) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
  const fromPage = (type, payload) => act(async () => {
    window.dispatchEvent(new MessageEvent('message', {
      origin: window.location.origin, data: { type, payload: { videoId: VIDEO, ...payload } },
    }));
  });
  const commands = () => window.viola.postNativeVideoMessage.mock.calls.map(([json]) => JSON.parse(json));
  const added = () => act(async () => { window.viola.nativeVideoAdded.emit(); });

  async function playInPage() {
    vi.useFakeTimers();
    window.viola.nativeVideoAvailable = (callback) => callback(false);
    window.viola.nativeVideoRuntimeProblem = (callback) => callback('installing');
    const view = await mount();
    await fromPage('yt_iframe_state', { state: 1 });
    await fromPage('yt_iframe_time', { currentTime: 36, duration: 312, state: 1 });
    return view;
  }

  it('where it stopped and at the right volume, once Viola has added it', async () => {
    await playInPage();
    // What the test PC's player said: unstarted, then paused just before the error.
    await fromPage('yt_iframe_error', { error: 5, fatal: false });
    await fromPage('yt_iframe_state', { state: -1 });
    await fromPage('yt_iframe_state', { state: 2 });
    await fromPage('yt_iframe_time', { currentTime: 35.5, duration: 312, state: 2 });
    await wait(5100);
    expect(iframe()).toBeInTheDocument();
    expect(screen.getByText(/Viola is adding a Microsoft component/)).toBeInTheDocument();
    expect(sentTo('youtube_state').at(-1).payload.state).toBe('PAUSED');

    await added();
    expect(iframe()).toBeNull();
    expect(window.viola.openNativeVideo).toHaveBeenCalledTimes(1);

    await fromPlayer('yt_iframe_ready', { ready: true });
    expect(commands()).toContainEqual({ type: 'control', command: 'seekTo', seconds: 36 });
    expect(commands()).toContainEqual({ type: 'control', command: 'setVolume', level: 80 });
    await fromPlayer('yt_iframe_state', { state: 1 });
    expect(sentTo('youtube_state').at(-1).payload.state).toBe('PLAYING');

    // Only once: a later "ready" must not throw the listener back.
    await fromPlayer('yt_iframe_ready', { ready: true });
    expect(commands().filter((m) => m.command === 'seekTo')).toHaveLength(1);
  });

  it('without a message when WebView2 was ready before the song stopped', async () => {
    await playInPage();
    await added();
    expect(iframe()).toBeInTheDocument();

    await fromPage('yt_iframe_error', { error: 5, fatal: false });
    await wait(5100);
    expect(surface()).toBeInTheDocument();
    expect(screen.queryByText(/YouTube stopped/)).toBeNull();
  });

  it('but not a song the user has already left', async () => {
    const view = await playInPage();
    await fromPage('yt_iframe_error', { error: 5, fatal: false });
    await wait(5100);
    await show(view, makePlayer({ now_playing: { id: 't2', title: 'Next', video_id: 'next-video', provider: 'youtube_iframe' } }));
    await added();
    expect(iframe()).toBeInTheDocument();
    expect(window.viola.openNativeVideo).not.toHaveBeenCalled();
  });

  it('and back to the page player when WebView2 then fails', async () => {
    await playInPage();
    await fromPage('yt_iframe_error', { error: 5, fatal: false });
    await wait(5100);
    await added();
    await act(async () => { window.viola.nativeVideoFailed.emit('process exited'); });
    expect(surface()).toBeNull();
    expect(iframe()).toBeInTheDocument();
  });
});

describe("YouTube's error 5 in the middle of a song", () => {
  const STOPPED = /YouTube stopped this song\./;
  const youtubeStates = () => sentTo('youtube_state').map((m) => m.payload.state);
  const commands = () => window.viola.postNativeVideoMessage.mock.calls.map(([json]) => JSON.parse(json).command);
  const wait = (ms) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

  async function playThenError() {
    vi.useFakeTimers();
    const view = await mount();
    await fromPlayer('yt_iframe_state', { state: 1 });
    await fromPlayer('yt_iframe_time', { currentTime: 45, duration: 200, state: 1 });
    await fromPlayer('yt_iframe_error', { error: 5, fatal: false });
    await fromPlayer('yt_iframe_state', { state: -1 });
    return view;
  }

  it('ends loading and says so once when the song does not come back', async () => {
    await playThenError();
    expect(screen.queryByText(STOPPED)).toBeNull();

    await fromPlayer('yt_iframe_error', { error: 5, fatal: false });
    await wait(5100);
    expect(screen.getAllByText(STOPPED)).toHaveLength(1);
    expect(youtubeStates().at(-1)).toBe('PAUSED');
    expect(commands().at(-1)).toBe('pause');

    // The player's own "unstarted" must not put it back to loading.
    await fromPlayer('yt_iframe_state', { state: -1 });
    await wait(20000);
    expect(youtubeStates().at(-1)).toBe('PAUSED');
    // No reload and no skip.
    expect(window.viola.openNativeVideo).toHaveBeenCalledTimes(1);
    expect(globalThis.fetch.mock.calls.some(([url]) => String(url).includes('skip'))).toBe(false);
  });

  it('says nothing when the song plays on', async () => {
    await playThenError();
    await fromPlayer('yt_iframe_state', { state: 1 });
    await fromPlayer('yt_iframe_time', { currentTime: 46, duration: 200, state: 1 });
    await wait(6000);

    expect(screen.queryByText(STOPPED)).toBeNull();
    expect(youtubeStates().at(-1)).toBe('PLAYING');
  });

  it('says nothing when the user pauses the song after it played on', async () => {
    await playThenError();
    await fromPlayer('yt_iframe_state', { state: 1 });
    await fromPlayer('yt_iframe_time', { currentTime: 47, duration: 200, state: 1 });
    await fromPlayer('yt_iframe_state', { state: 2 });
    await wait(6000);
    expect(screen.queryByText(STOPPED)).toBeNull();
  });

  it('does not blame the next song', async () => {
    const view = await playThenError();
    await show(view, makePlayer({ now_playing: { id: 't2', title: 'Next', video_id: 'next-video', provider: 'youtube_iframe' } }));
    await wait(6000);
    expect(screen.queryByText(STOPPED)).toBeNull();
  });

  it('says it again when Play does not bring the song back', async () => {
    const view = await playThenError();
    await wait(5100);
    const player = harness.player;
    await show(view, { ...player, is_playing: false });
    await wait(15000);
    expect(screen.queryByText(STOPPED)).toBeNull();

    await show(view, { ...player, is_playing: true });
    await wait(5100);
    expect(screen.getByText(STOPPED)).toBeInTheDocument();
    expect(youtubeStates().at(-1)).toBe('PAUSED');
  });
});
