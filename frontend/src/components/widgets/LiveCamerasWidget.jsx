/* Frame replay, scrubbed against the prediction.

   Only dataset races can show pictures: /races/{tag}/frames/{file} serves the
   extracted JPEGs, and an uploaded clip has none on the server -- it is scored in
   memory and the file is deleted when the job ends. So this says that plainly for
   uploads instead of autoplaying an empty grey box.

   It also no longer returns null on an empty result, which used to punch a hole
   in the grid and shift every widget after it. */

import { useEffect, useRef, useState } from 'react';
import { Pause, Play, Film } from 'lucide-react';
import { frameUrl } from '../../api';
import { stateColor } from './ConditionsWidget';

export default function LiveCamerasWidget({ tag, frames, framesAvailable = true }) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(true);
  const bar = useRef(null);

  // The playhead used to be reset here in an effect, which meant one render
  // showed the old frame index against the new source before correcting itself.
  // Dashboard passes a `key` instead, so the component remounts -- React's own
  // answer to "reset all state when a prop changes".

  useEffect(() => {
    if (!playing || !frames?.length) return;
    const id = setInterval(() => setI((p) => (p + 1) % frames.length), 200);
    return () => clearInterval(id);
  }, [playing, frames]);

  // A public deployment ships the embeddings but not the JPEGs -- they are F1
  // broadcast stills. The analysis is unaffected; only the pictures are gone,
  // and saying so is better than 218 broken image icons.
  if (tag && !framesAvailable) {
    return (
      <div className="widget h-full">
        <div className="widget-header"><span>Frame replay</span></div>
        <div className="widget-empty">
          <Film size={22} className="text-dim" />
          <p className="text-sm">Frames not redistributed.</p>
          <p className="text-xs text-dim">
            This deployment ships the DINOv2 embeddings and the tyre-derived
            labels, but not the extracted stills — those are F1 broadcast frames.
            Every number on this page was computed from the cached vectors; only
            the pictures are missing. Run it locally against{' '}
            <code>data/frames/</code> to see them.
          </p>
        </div>
      </div>
    );
  }

  if (!tag) {
    return (
      <div className="widget h-full">
        <div className="widget-header"><span>Frame replay</span></div>
        <div className="widget-empty">
          <Film size={22} className="text-dim" />
          <p className="text-sm">No frames to replay.</p>
          <p className="text-xs text-dim">
            Uploaded clips are scored in memory and the file is deleted when the
            job finishes, so there is nothing left on the server to show. Pick a
            dataset race to watch the prediction move against the picture.
          </p>
        </div>
      </div>
    );
  }

  const f = frames[i] ?? {};
  const url = f.file ? frameUrl(tag, f.file) : null;
  const w = f.W_smooth ?? f.W_pred ?? 0;
  const color = stateColor(f.state);
  const pct = frames.length > 1 ? (i / (frames.length - 1)) * 100 : 0;

  // Broadcast cuts to crowds, garages and graphics. Those frames are still
  // scored -- the model reads a grandstand as readily as tarmac -- so the number
  // is shown but marked, rather than hidden or silently trusted. On 2021
  // Belgian, the wettest race in the set, a poncho-filled grandstand scores 0.00.
  const junk = f.quality === 'no_track' || f.quality === 'audited_out';
  const withTrack = frames.some((x) => x.quality)
    ? frames.filter((x) => x.quality === 'ok').length
    : null;

  function scrub(e) {
    const rect = bar.current.getBoundingClientRect();
    const p = Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 1);
    setI(Math.round(p * (frames.length - 1)));
  }

  return (
    <div className="widget h-full">
      <div className="widget-header">
        <span>Frame replay</span>
        <div className="flex items-center gap-2">
          {withTrack != null && withTrack < frames.length && (
            <span className="text-xs font-mono text-dim"
                  title="Frames where track surface is actually visible">
              {withTrack}/{frames.length} show track
            </span>
          )}
          <button
            className="icon-btn"
            onClick={() => setPlaying((p) => !p)}
            aria-label={playing ? 'Pause' : 'Play'}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />}
          </button>
        </div>
      </div>

      <div
        className="camera-feed"
        style={{
          backgroundImage: url ? `url(${url})` : 'linear-gradient(135deg,#1f2937,#111827)',
          backgroundSize: 'cover',
          backgroundPosition: 'center',
          flex: 1,
          minHeight: '200px',
        }}
      >
        <div className="camera-overlay">
          <div className="flex justify-between items-center w-full">
            <span className="camera-name font-mono">
              {i + 1} / {frames.length} · t={f.video_time_s?.toFixed(0) ?? '?'}s
            </span>
            {junk ? (
              <span className="camera-condition" style={{ color: 'var(--amber)' }}>
                NO TRACK IN SHOT
              </span>
            ) : f.state && (
              <span className="camera-condition" style={{ color }}>
                {f.state.toUpperCase()}
              </span>
            )}
          </div>
          <div className="camera-readout">
            <span
              className="font-mono"
              style={{ color: junk ? 'var(--text-dim)' : color,
                       textDecoration: junk ? 'line-through' : 'none' }}
            >
              W {w.toFixed(2)}
            </span>
            {f.W_true != null && !junk && (
              <span className="text-xs text-muted font-mono">true {f.W_true.toFixed(2)}</span>
            )}
            {junk && (
              <span className="text-xs font-mono" style={{ color: 'var(--amber)' }}>
                {f.quality === 'audited_out' ? 'rejected by audit' : 'shot filter'}
              </span>
            )}
          </div>
        </div>
      </div>

      <div className="scrub" ref={bar} onClick={scrub} role="presentation">
        <div className="scrub-fill" style={{ width: `${pct}%` }} />
        <div className="scrub-knob" style={{ left: `${pct}%` }} />
      </div>
    </div>
  );
}
