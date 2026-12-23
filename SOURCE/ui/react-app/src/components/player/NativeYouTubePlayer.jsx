/**
 * NativeYouTubePlayer — the space in the page that the desktop's native
 * YouTube player sits on (see utils/nativeVideo.js). Mounting opens the player,
 * unmounting closes it.
 */
import { useContext, useLayoutEffect, useRef } from 'react';
import PropTypes from 'prop-types';
import { NativeVideoCoveredContext, failNativeVideo, nativeVideoPlacement, roundedBounds } from '../../utils/nativeVideo';

// Catches what fires no event of its own: a toast appearing, a panel opening,
// the start of a layout animation.
const PLACEMENT_CHECK_MS = 200;

const NativeYouTubePlayer = ({ src, iframeRef }) => {
  const surfaceRef = useRef(null);
  const covered = useContext(NativeVideoCoveredContext);

  useLayoutEffect(() => {
    // Same shape as an <iframe>, so callers send commands the same way.
    const player = {
      isNativeVideo: true,
      contentWindow: {
        postMessage: (message) => window.viola?.postNativeVideoMessage(JSON.stringify(message)),
      },
    };
    window.viola?.openNativeVideo(src, (opened) => { if (opened === false) failNativeVideo('open refused'); });
    if (iframeRef) iframeRef.current = player;
    return () => {
      if (iframeRef?.current === player) iframeRef.current = null;
      window.viola?.closeNativeVideo();
    };
  }, [src, iframeRef]);

  const lastBoundsRef = useRef(null);
  useLayoutEffect(() => {
    let lastSent = '';
    let frame = 0;
    // Returns true when something changed since the last call.
    const publish = () => {
      const surface = surfaceRef.current;
      const placement = nativeVideoPlacement(surface, covered);
      // Parked, the control keeps its size: only `visible` changes.
      if (placement) lastBoundsRef.current = placement;
      else if (!lastBoundsRef.current) lastBoundsRef.current = roundedBounds(surface.getBoundingClientRect());
      const { x, y, width, height } = lastBoundsRef.current;
      const key = [x, y, width, height, Boolean(placement)].join(':');
      if (key === lastSent) return false;
      lastSent = key;
      window.viola?.setNativeVideoBounds(x, y, width, height, Boolean(placement));
      return true;
    };
    // While the area moves (scroll, resize, animation) follow it every frame.
    const follow = () => {
      cancelAnimationFrame(frame);
      if (publish()) frame = requestAnimationFrame(follow);
    };
    follow();
    const timer = setInterval(follow, PLACEMENT_CHECK_MS);
    window.addEventListener('resize', follow);
    window.addEventListener('scroll', follow, true);
    return () => {
      clearInterval(timer);
      cancelAnimationFrame(frame);
      window.removeEventListener('resize', follow);
      window.removeEventListener('scroll', follow, true);
    };
  }, [covered, src]);

  return (
    <div
      ref={surfaceRef}
      data-testid="native-video-surface"
      style={{ width: '100%', height: '100%', backgroundColor: '#000', borderRadius: '16px' }}
    />
  );
};

NativeYouTubePlayer.propTypes = {
  src: PropTypes.string.isRequired,
  iframeRef: PropTypes.object,
};

export default NativeYouTubePlayer;
