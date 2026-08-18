/* Which compound the call implies.

   This used to work out the tyre by lowercasing the advice text and searching it
   for the words "wet", "inter" and "slick" -- which meant "Intermediates will
   aquaplane" matched both wet AND intermediate, and lit up two cards at once.

   The backend has been returning `advice.tyre` as a proper enum the whole time
   ('wet' | 'intermediate' | 'slick' | null). model/advice.py exists precisely so
   this decision is made in one place; re-deriving it in JavaScript was the thing
   that file's own docstring warns against. */

import { useEffect, useState } from 'react';
import { getTyres } from '../../api';

const TYRES = [
  { key: 'slick', label: 'Slicks', blurb: 'Dry line. Fastest, and useless the moment it rains.' },
  { key: 'intermediate', label: 'Intermediates', blurb: 'Damp to wet. The compromise that covers the crossover.' },
  { key: 'wet', label: 'Full wets', blurb: 'Standing water. Clears the most, costs the most pace.' },
];

/* The cards above are the MODEL's call: wet / intermediate / slick, from W and
   its slope. The block below is a different thing and must not be mistaken for
   it -- it is what the field actually ran, read off FastF1.

   Nothing in this repo predicts a dry compound. Soft vs hard is a degradation
   and strategy question driven by surface abrasiveness and load, and the wetness
   model has no view on it. So this is labelled as history, not advice.

   It is also not comparable between circuits: Pirelli nominates three of C1-C5
   per event and FastF1 reports them as SOFT/MEDIUM/HARD relative to THAT
   nomination, so a Monza HARD and a Monaco SOFT are different rubber. */
const COMPOUND_COLOR = {
  HYPERSOFT: 'var(--pink, #f472b6)', ULTRASOFT: 'var(--purple, #a78bfa)',
  SUPERSOFT: 'var(--red)', SOFT: 'var(--red)', MEDIUM: 'var(--amber)',
  HARD: 'var(--text-muted)', INTERMEDIATE: 'var(--green)', WET: 'var(--blue)',
};

function CircuitHistory({ data }) {
  if (!data) return null;
  const dry = data.compounds.filter((c) => !c.wet_weather);
  const wet = data.compounds.filter((c) => c.wet_weather);

  return (
    <div className="tyre-history">
      <div className="widget-header" style={{ marginTop: '0.9rem' }}>
        <span>What the field ran here</span>
        <span className="text-xs text-dim">
          {data.circuit}
          {data.circuit_events > 1 && ` · ${data.circuit_events} events in the set`}
        </span>
      </div>

      <div className="progress-bar-bg" style={{ height: '8px' }}>
        <div className="progress-bar-fill"
             style={{ width: `${(data.slick_share ?? 0) * 100}%`, background: 'var(--amber)' }} />
        <div className="progress-bar-fill"
             style={{ width: `${(data.wet_share ?? 0) * 100}%`, background: 'var(--blue)' }} />
      </div>
      <div className="cond-scale text-xs text-dim">
        <span>{Math.round((data.slick_share ?? 0) * 100)}% slick laps</span>
        <span>{Math.round((data.wet_share ?? 0) * 100)}% wet-weather laps</span>
      </div>

      {[['Dry compounds', dry], ['Wet-weather', wet]].map(([title, list]) =>
        list.length === 0 ? null : (
          <div key={title} style={{ marginTop: '0.6rem' }}>
            <div className="text-xs text-dim" style={{ marginBottom: '0.25rem' }}>{title}</div>
            {list.map((c) => (
              <div key={c.name} className="tyre-hist-row">
                <span className="tyre-hist-dot" style={{ background: COMPOUND_COLOR[c.name] }} />
                <span className="tyre-hist-name">{c.name}</span>
                <span className="tyre-hist-share font-mono">{Math.round(c.lap_share * 100)}%</span>
                <span className="text-xs text-dim">
                  {c.stints} stint{c.stints === 1 ? '' : 's'}
                  {c.median_stint_laps != null && ` · median ${c.median_stint_laps} laps`}
                </span>
              </div>
            ))}
          </div>
        ))}

      <p className="text-xs text-dim" style={{ marginTop: '0.6rem', marginBottom: 0 }}>
        History, not a recommendation — nothing here predicts a dry compound.
        SOFT/MEDIUM/HARD are relative to each event’s Pirelli nomination, so they
        do not compare between circuits.
        {data.unknown_share > 0.01 &&
          ` ${Math.round(data.unknown_share * 100)}% of laps have no compound recorded.`}
      </p>
    </div>
  );
}

export default function TyreWidget({ advice, tag }) {
  const picked = advice?.tyre ?? null;
  // Stamped with its tag, so a response for a previous race is never `fresh`
  // and never renders. Clearing state inside the effect instead meant one render
  // showed the last race's tyre history under this race's heading.
  const [res, setRes] = useState({ tag: null, data: null });

  useEffect(() => {
    if (!tag) return;
    let live = true;
    getTyres(tag)
      .then((d) => { if (live) setRes({ tag, data: d }); })
      .catch(() => { if (live) setRes({ tag, data: null }); });
    return () => { live = false; };
  }, [tag]);

  const history = res.tag === tag ? res.data : null;

  return (
    <div className="widget h-full">
      <div className="widget-header">
        <span>Tyre call</span>
      </div>

      {!advice && (
        <p className="text-xs text-dim" style={{ marginTop: 0 }}>
          No call — a tyre choice needs a trend, and this was analysed per frame.
        </p>
      )}
      {advice && !picked && (
        <p className="text-xs text-dim" style={{ marginTop: 0 }}>
          No change implied. Hold what you are on.
        </p>
      )}

      <div className="tyre-row">
        {TYRES.map((t) => {
          const sel = picked === t.key;
          return (
            <div key={t.key} className={`tyre-card ${sel ? 'selected' : ''}`}>
              <div className="tyre-name" style={{ color: sel ? 'var(--green)' : 'var(--text-muted)' }}>
                {t.label}
              </div>
              <div className="tyre-img" style={{ borderColor: sel ? 'var(--green)' : '#333' }} />
              <div className="tyre-verdict" style={{ color: sel ? 'var(--green)' : 'var(--text-dim)' }}>
                {sel ? 'Recommended' : '—'}
              </div>
              <p className="tyre-blurb">{t.blurb}</p>
            </div>
          );
        })}
      </div>

      <CircuitHistory data={history} />
    </div>
  );
}
