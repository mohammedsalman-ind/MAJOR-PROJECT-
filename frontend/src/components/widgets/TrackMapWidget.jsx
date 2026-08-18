/* The circuit outline, tinted by the current reading.

   The "Grip 40% / Water 60%" pair under the map is gone. Both were arithmetic on
   W with a different label on top -- one number wearing three hats, which made
   the panel look like it had three sensors behind it.

   In raw mode there is no state at all, and the old default of 'dry' meant an
   uploaded clip drew a confident green circuit no matter what was in it. */

import { TRACKS } from './tracks';
import { stateColor } from './ConditionsWidget';

export default function TrackMapWidget({ lastFrame, tag }) {
  const w = lastFrame?.W_smooth ?? lastFrame?.W_pred ?? 0;
  const state = lastFrame?.state ?? null;
  const color = state ? stateColor(state) : 'var(--text-muted)';

  const country = tag ? tag.split('_')[1] : null;
  const track = (country && TRACKS[country]) || TRACKS.default;

  return (
    <div className="widget h-full">
      <div className="widget-header">
        <span>Circuit</span>
        <span className="text-xs" style={{ color: 'var(--text)', textTransform: 'none', letterSpacing: 0 }}>
          {tag ? track.name : 'unknown — uploaded clip'}
        </span>
      </div>

      <div className="map-wrap">
        <svg
          viewBox="-50 -50 612 612"
          width="100%"
          height="100%"
          preserveAspectRatio="xMidYMid meet"
          style={{ filter: `drop-shadow(0 0 10px ${color})` }}
        >
          <path
            d={track.path}
            fill="none"
            stroke={color}
            strokeWidth="8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </div>

      <div className="map-foot">
        <div className="flex-col">
          <span className="text-xs text-muted">Latest state</span>
          <span className="text-sm font-bold" style={{ color }}>
            {state ? state.toUpperCase() : 'NOT DERIVED'}
          </span>
        </div>
        <div className="flex-col" style={{ alignItems: 'flex-end' }}>
          <span className="text-xs text-muted">Wetness</span>
          <span className="text-sm font-bold font-mono">{w.toFixed(2)}</span>
        </div>
      </div>

      <div className="map-legend">
        {['dry', 'damp', 'drying', 'wetting', 'wet'].map((s) => (
          <span key={s} className="flex items-center gap-1">
            <span className="status-dot" style={{ background: stateColor(s) }} /> {s}
          </span>
        ))}
      </div>
    </div>
  );
}
