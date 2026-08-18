/* Current reading.

   The four tiles at the bottom used to show 18°C air, 16°C track, 89% humidity
   and 14 km/h wind. Every one of those was a literal typed into this file. They
   now show what the analysis actually produced.

   The real weather -- FastF1's Rainfall, TrackTemp, AirTemp and Humidity, which
   exist for 41 of the 42 races -- is now served by GET /races/{tag}/weather and
   rendered by WeatherWidget, next to this one. It stays in its own widget rather
   than coming back into these tiles, because it is SESSION-level context and
   everything here is per-frame model output. Mixing the two is what made the old
   tiles read as measurements of this clip.

   "Grip Level" and "Water Coverage" have gone too. Both were 100−W and W with a
   new name on them, which read as three independent measurements when there was
   only ever one. */

import { CloudRain, Clock, Film, TrendingUp, TrendingDown, Minus } from 'lucide-react';

export function stateColor(state) {
  switch ((state ?? '').toLowerCase()) {
    case 'wet': return 'var(--red)';
    case 'wetting': return 'var(--orange)';
    case 'damp': return 'var(--amber)';
    case 'drying': return 'var(--blue)';
    case 'dry': return 'var(--green)';
    default: return 'var(--text-muted)';
  }
}

export default function ConditionsWidget({ lastFrame, summary }) {
  const w = lastFrame.W_smooth ?? lastFrame.W_pred ?? 0;
  const state = lastFrame.state ?? null;
  const slope = lastFrame.slope;
  const color = stateColor(state);

  const Trend = slope == null ? Minus : slope > 0.002 ? TrendingUp : slope < -0.002 ? TrendingDown : Minus;
  const trendWord = slope == null ? 'no trend' : slope > 0.002 ? 'getting wetter' : slope < -0.002 ? 'drying' : 'holding steady';

  return (
    <div className="widget">
      <div className="widget-header">
        <span>Latest reading</span>
        {state && (
          <span className="text-xs font-mono" style={{ color, textTransform: 'uppercase' }}>
            {state}
          </span>
        )}
      </div>

      <div className="cond-main">
        <CloudRain size={40} color={color} />
        <div className="flex-col">
          <div className="cond-w font-mono" style={{ color }}>{w.toFixed(2)}</div>
          <div className="text-xs text-muted">
            Wetness score — 0 is dry, 1 is standing water
          </div>
        </div>
      </div>

      <div className="progress-bar-bg" style={{ height: '8px' }}>
        <div className="progress-bar-fill" style={{ width: `${w * 100}%`, background: color }} />
      </div>
      <div className="cond-scale text-xs text-dim">
        <span>0.0 dry</span><span>0.5 damp</span><span>1.0 wet</span>
      </div>

      <div className="cond-tiles">
        <div className="tile">
          <div className="tile-label"><Trend size={13} /> Direction</div>
          <div className="tile-value" style={{ fontSize: '0.95rem' }}>{trendWord}</div>
          {slope != null && (
            <div className="text-xs text-dim font-mono">{slope >= 0 ? '+' : ''}{slope.toFixed(4)} /s</div>
          )}
        </div>
        <div className="tile">
          <div className="tile-label"><Film size={13} /> Frames</div>
          <div className="tile-value">{summary.n_frames}</div>
          <div className="text-xs text-dim">every {summary.interval_s}s</div>
        </div>
        <div className="tile">
          <div className="tile-label"><Clock size={13} /> Span</div>
          <div className="tile-value">{summary.duration_s.toFixed(0)}s</div>
          <div className="text-xs text-dim">of footage</div>
        </div>
        <div className="tile">
          <div className="tile-label">Range</div>
          <div className="tile-value font-mono" style={{ fontSize: '0.95rem' }}>
            {summary.W_min.toFixed(2)}–{summary.W_max.toFixed(2)}
          </div>
          <div className="text-xs text-dim">mean {summary.W_mean.toFixed(2)}</div>
        </div>
      </div>
    </div>
  );
}
