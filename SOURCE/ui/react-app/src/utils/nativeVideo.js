/**
 * The hub's YouTube player in a native WebView2 control (Windows desktop).
 *
 * YouTube stops playback after about 45 s in the QtWebEngine browser this page
 * runs in, so on Windows the shell can host the same player page
 * (youtube_iframe_v3.html) in the WebView2 control the OS provides, laid over
 * this page. Everywhere else (older shell, macOS/Linux, plain browser), or once
 * the native player has failed, the local <iframe> is the player.
 *
 * Like the agent's browser (nativeBrowserView.js) the control always paints
 * above the page: no z-index puts React on top of it. So this file also works
 * out where it may sit and when it must be parked off screen. Parked, the
 * sound keeps playing.
 */
import { createContext, useRef, useSyncExternalStore } from 'react';

const ANSWER_TIMEOUT_MS = 1500;
const COVER_CHECK_COLUMNS = 10;
const COVER_CHECK_ROWS = 8;

// 'unasked' -> 'pending' -> 'native' | 'iframe'. 'failed' is final for the
// session. A "yes" that comes after the timeout moves 'iframe' to 'native'.
let support = 'unasked';
let answerTimer = null;
// 'missing' | 'outdated' | 'installing' when Windows' WebView2 is why there is no native player.
let runtimeProblem = '';
// The song YouTube stopped in the iframe and that goes on in the native player.
let continuedVideo = null;
const addedListeners = new Set();
const supportListeners = new Set();
const messageListeners = new Set();

function setSupport(next) {
  if (support === next || support === 'failed') return;
  support = next;
  supportListeners.forEach((listener) => listener());
}

function handleBridgeMessage(json) {
  if (support !== 'native') return;
  let message;
  try {
    message = JSON.parse(json);
  } catch {
    return;
  }
  if (!message || typeof message !== 'object') return;
  [...messageListeners].forEach((listener) => listener(message));
}

/** The native player cannot be used: every video goes back to the iframe for this session. */
export function failNativeVideo(reason) {
  console.error('[NativeVideo] Native player failed, using the page player:', reason);
  setSupport('failed');
}

function askBridge() {
  const bridge = window.viola;
  if (typeof bridge?.nativeVideoAvailable !== 'function') {
    setSupport('iframe');
    return;
  }
  try {
    bridge.nativeVideoMessage.connect(handleBridgeMessage);
    bridge.nativeVideoFailed.connect(failNativeVideo);
    // WebView2 was missing and the shell has added it: the next video plays
    // there, and so does a song that YouTube had stopped here.
    bridge.nativeVideoAdded?.connect(() => {
      runtimeProblem = '';
      setSupport('native');
      [...addedListeners].forEach((listener) => listener());
    });
    bridge.nativeVideoAvailable((available) => {
      setSupport(available === true ? 'native' : 'iframe');
      if (available !== true) bridge.nativeVideoRuntimeProblem?.((problem) => { runtimeProblem = problem; });
    });
  } catch (err) {
    console.error('[NativeVideo] Could not ask the desktop shell:', err);
    setSupport('iframe');
  }
}

/** Ask the desktop shell, once per page, whether it can host the player. */
export function askForNativeVideo() {
  if (support !== 'unasked' || !window.viola) return;
  support = 'pending';
  answerTimer = setTimeout(() => { if (support === 'pending') setSupport('iframe'); }, ANSWER_TIMEOUT_MS);
  // The real bridge replaces a placeholder shortly after the page loads.
  if (window.viola.__pending) window.addEventListener('viola-bridge-ready', askBridge, { once: true });
  else askBridge();
}

/** Ask the shell again: Viola may be adding WebView2, or have failed to, since the page opened. */
export function refreshWebView2Problem(onAnswer) {
  window.viola?.nativeVideoRuntimeProblem?.((problem) => {
    runtimeProblem = problem;
    onAnswer?.();
  });
}

/** What to tell the user when YouTube stops because of this PC's WebView2, or ''. */
export function webView2ProblemMessage() {
  if (runtimeProblem === 'installing') {
    return 'YouTube stopped: Viola is adding a Microsoft component that music needs. The song goes on when it is ready.';
  }
  const fix = 'Install it from developer.microsoft.com/microsoft-edge/webview2, then restart Viola.';
  if (runtimeProblem === 'missing') {
    return `YouTube cannot play here: this PC is missing Microsoft Edge WebView2 Runtime. ${fix}`;
  }
  if (runtimeProblem === 'outdated') {
    return `YouTube cannot play here: Microsoft Edge WebView2 Runtime on this PC is too old. ${fix.replace('Install it', 'Install the current version')}`;
  }
  return '';
}

/** Called when the shell has added WebView2 while this page was open. */
export function onNativeVideoAdded(listener) {
  addedListeners.add(listener);
  return () => addedListeners.delete(listener);
}

/** Move a song that YouTube stopped in the iframe to the native player. False when there is none. */
export function continueInNativeVideo(videoId) {
  if (support !== 'native' || !videoId) return false;
  continuedVideo = videoId;
  supportListeners.forEach((listener) => listener());
  return true;
}

/** Every message the native player page posts, already parsed. */
export function onNativeVideoMessage(listener) {
  messageListeners.add(listener);
  return () => messageListeners.delete(listener);
}

function subscribeSupport(listener) {
  supportListeners.add(listener);
  return () => supportListeners.delete(listener);
}

function currentSupport() {
  if (support !== 'unasked') return support;
  const bridge = window.viola;
  return bridge && (bridge.__pending || typeof bridge.nativeVideoAvailable === 'function') ? 'pending' : 'iframe';
}

/**
 * Which player one video embed uses: 'pending' (mount nothing yet), 'native'
 * or 'iframe'. An embed that got the iframe keeps it: swapping players in the
 * middle of a song would play it twice. Only a song that YouTube has stopped
 * there moves over (continueInNativeVideo). The next video decides afresh.
 */
export function useNativeVideoPlayer(enabled, videoId) {
  const latest = useSyncExternalStore(subscribeSupport, currentSupport);
  const continued = useSyncExternalStore(subscribeSupport, () => continuedVideo);
  const chosenRef = useRef('pending');
  if (!enabled) return 'iframe';
  if (latest === 'native' && continued === videoId) chosenRef.current = 'native';
  if (chosenRef.current !== 'iframe') chosenRef.current = latest === 'failed' ? 'iframe' : latest;
  return chosenRef.current;
}

/** True while SmartDisplay knows the music stage is hidden or covered. */
export const NativeVideoCoveredContext = createContext(false);

/** The part of the video area that is really on screen, or null if too little is. */
function visibleBounds(node) {
  const rect = node.getBoundingClientRect();
  let left = Math.max(rect.left, 0);
  let top = Math.max(rect.top, 0);
  let right = Math.min(rect.right, window.innerWidth);
  let bottom = Math.min(rect.bottom, window.innerHeight);
  // Scroll containers clip the page, not the native control.
  for (let el = node.parentElement; el && el !== document.body; el = el.parentElement) {
    const style = window.getComputedStyle(el);
    if (style.overflow && style.overflow !== 'visible') {
      const clip = el.getBoundingClientRect();
      left = Math.max(left, clip.left);
      top = Math.max(top, clip.top);
      right = Math.min(right, clip.right);
      bottom = Math.min(bottom, clip.bottom);
    }
    // Full screen video: what is outside a fixed element does not clip it.
    if (style.position === 'fixed') break;
  }
  const width = right - left;
  const height = bottom - top;
  if (width <= 0 || height <= 0 || width < rect.width / 2 || height < rect.height / 2) return null;
  return { x: left, y: top, width, height };
}

/**
 * Is anything drawn over these bounds? Asking the page what is on top finds
 * every toast, card, menu and dialog without a list to keep up to date.
 * Full-window overlays that let clicks through are invisible to that question,
 * so those carry data-covers-video.
 */
function isCovered(node, bounds) {
  const clickThrough = [...document.querySelectorAll('[data-covers-video="true"]')];
  if (clickThrough.some((el) => window.getComputedStyle(el).visibility !== 'hidden')) return true;
  if (typeof document.elementFromPoint !== 'function') return false;
  for (let row = 0; row < COVER_CHECK_ROWS; row += 1) {
    for (let column = 0; column < COVER_CHECK_COLUMNS; column += 1) {
      const top = document.elementFromPoint(
        bounds.x + ((column + 0.5) / COVER_CHECK_COLUMNS) * bounds.width,
        bounds.y + ((row + 0.5) / COVER_CHECK_ROWS) * bounds.height,
      );
      if (!top || !node.contains(top)) return true;
    }
  }
  return false;
}

export function roundedBounds({ x, y, width, height }) {
  return { x: Math.round(x), y: Math.round(y), width: Math.round(width), height: Math.round(height) };
}

/** Where the native control may sit now, or null when it must be parked. */
export function nativeVideoPlacement(node, covered = false) {
  if (covered) return null;
  const bounds = visibleBounds(node);
  if (!bounds || isCovered(node, bounds)) return null;
  return roundedBounds(bounds);
}

export function resetNativeVideoForTest() {
  clearTimeout(answerTimer);
  window.removeEventListener('viola-bridge-ready', askBridge);
  support = 'unasked';
  runtimeProblem = '';
  continuedVideo = null;
}
