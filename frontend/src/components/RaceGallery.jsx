/* The bundled dataset, as the primary way in.

   With no auth there is no "your recent analyses" and no saved workspace, so the
   dataset itself is the home page's content. Each card is one already-extracted
   race that /predict/frames can score, and the card shows what the race actually
   contains -- frame count, the range of ground-truth wetness, and the state mix
   -- so someone with no context can tell a dry Bahrain from a soaked Spa before
   spending a minute of compute on it. */

import { useMemo, useState } from 'react';
import { Search, Play, CheckCircle2 } from 'lucide-react';

const STATE_COLOR = {
  dry: 'var(--green)',
  damp: 'var(--amber)',
  drying: 'var(--blue)',
  wetting: 'var(--orange)',
  wet: 'var(--red)',
};

const STATE_ORDER = ['dry', 'damp', 'drying', 'wetting', 'wet'];

export function prettyTag(tag) {
  const [year, ...rest] = tag.replace(/_R$/, '').split('_');
  const name = rest.join(' ').replace(/([a-z])([A-Z])/g, '$1 $2');
  return { year, name };
}

function StateMix({ states, total }) {
  const known = STATE_ORDER.filter((s) => states[s]);
  if (!known.length) return null;
  return (
    <div className="state-mix" title={known.map((s) => `${s} ${states[s]}`).join(' · ')}>
      {known.map((s) => (
        <span
          key={s}
          style={{ width: `${(states[s] / total) * 100}%`, background: STATE_COLOR[s] }}
        />
      ))}
    </div>
  );
}

export default function RaceGallery({ races, error, onPick }) {
  const [q, setQ] = useState('');

  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    if (!needle) return races;
    return races.filter((r) => r.tag.toLowerCase().replace(/_/g, ' ').includes(needle));
  }, [races, q]);

  return (
    <div className="widget entry-card">
      <div className="widget-header">
        <span>Analyse a race from the dataset</span>
        <span className="text-xs text-dim" style={{ textTransform: 'none', letterSpacing: 0 }}>
          {races.length} extracted
        </span>
      </div>

      <p className="entry-lede">
        Pre-extracted broadcast footage with tyre-derived ground truth, so you can
        see the prediction and the answer on the same axis.
      </p>

      <div className="search">
        <Search size={14} className="text-dim" />
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Filter by year or circuit…"
          aria-label="Filter races"
        />
      </div>

      {error && <div className="text-xs" style={{ color: 'var(--red)' }}>{error}</div>}

      {!error && races.length === 0 && (
        <div className="empty">No extracted races found on the server.</div>
      )}

      <div className="race-grid">
        {filtered.map((r) => {
          const { year, name } = prettyTag(r.tag);
          const total = Object.values(r.states ?? {}).reduce((a, b) => a + b, 0) || r.n_frames;
          return (
            <button key={r.tag} className="race-card" onClick={() => onPick(r.tag)}>
              <div className="race-card-top">
                <span className="race-year">{year}</span>
                {r.has_truth && (
                  <span className="race-truth" title="Has tyre-derived ground truth">
                    <CheckCircle2 size={11} /> truth
                  </span>
                )}
              </div>
              <div className="race-name">{name}</div>
              <StateMix states={r.states ?? {}} total={total} />
              <div className="race-meta">
                <span>{r.n_frames} frames</span>
                {r.W_max != null && (
                  <span className="font-mono">
                    W {r.W_min?.toFixed(2)}–{r.W_max?.toFixed(2)}
                  </span>
                )}
              </div>
              <span className="race-go"><Play size={11} /> Analyse</span>
            </button>
          );
        })}
      </div>

      {filtered.length === 0 && races.length > 0 && (
        <div className="empty">Nothing matches “{q}”.</div>
      )}
    </div>
  );
}
