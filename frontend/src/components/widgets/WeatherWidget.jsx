/* FastF1 session weather.

   This data has been sitting in data/labels/labels_*.csv since build_labels.py
   was written -- Rainfall, TrackTemp, AirTemp, Humidity, for 41 of the 42 races --
   and until now nothing read it. The brief lists weather as an optional input, so
   here it is.

   It is deliberately SESSION-level, not per-frame. The weather stream is on the
   session clock; the video is an edited highlight, and for the 22 flat races the
   session time is a linear fiction over cut footage. A per-frame temperature would
   look precise and mean nothing, so this shows the range across the race and says
   that is what it is.

   Nothing here feeds the model. It is context for the reader: the same wetness
   score means something different on a 26°C track than on a 14°C one. */

import { useEffect, useState } from 'react';
import { CloudRain, Droplets, Sun, Thermometer } from 'lucide-react';
import { getWeather } from '../../api';

const one = (v, unit, dp = 1) =>
  v == null ? '—' : `${v.toFixed(dp)}${unit}`;

function Tile({ icon: Icon, label, value, sub }) {
  return (
    <div className="tile">
      <div className="tile-label"><Icon size={13} /> {label}</div>
      <div className="tile-value font-mono" style={{ fontSize: '0.95rem' }}>{value}</div>
      {sub && <div className="text-xs text-dim">{sub}</div>}
    </div>
  );
}

export default function WeatherWidget({ tag }) {
  // The response is stamped with the tag it belongs to, so anything fetched for
  // a previous race is simply not `fresh` and never renders. The old version
  // cleared state inside the effect instead, which meant the first render after
  // a tag change still showed the previous race's weather.
  const [res, setRes] = useState({ tag: null, data: null, error: null });

  useEffect(() => {
    if (!tag) return;
    let live = true;
    getWeather(tag)
      .then((d) => { if (live) setRes({ tag, data: d, error: null }); })
      .catch((e) => { if (live) setRes({ tag, data: null, error: e.message }); });
    return () => { live = false; };
  }, [tag]);

  const fresh = res.tag === tag;
  const data = fresh ? res.data : null;
  const error = fresh ? res.error : null;

  if (!tag) {
    return (
      <div className="widget h-full">
        <div className="widget-header"><span>Session weather</span></div>
        <div className="widget-empty">
          <p>No weather for an uploaded clip.</p>
          <p className="text-xs text-dim">
            Track and air temperature come from the FastF1 timing feed for a known
            session. An uploaded file has no session attached, so there is nothing
            to look up.
          </p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="widget h-full">
        <div className="widget-header"><span>Session weather</span></div>
        <p className="text-xs text-dim" style={{ marginTop: 0 }}>Could not load — {error}</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="widget h-full">
        <div className="widget-header"><span>Session weather</span></div>
        <p className="text-xs text-dim" style={{ marginTop: 0 }}>Loading…</p>
      </div>
    );
  }

  const { rained, rainfall_frac: frac, track_temp_c: tt, air_temp_c: at, humidity_pct: hu } = data;
  const rainPct = frac == null ? null : Math.round(frac * 100);
  const warm = tt?.mean != null && tt.mean >= 25;

  return (
    <div className="widget h-full">
      <div className="widget-header">
        <span>Session weather</span>
        <span className="text-xs text-dim">FastF1</span>
      </div>

      <div className="cond-main">
        {rained ? <CloudRain size={34} color="var(--blue)" /> : <Sun size={34} color="var(--amber)" />}
        <div className="flex-col">
          <div style={{ fontSize: '1.05rem', fontWeight: 600 }}>
            {rained == null ? 'Rainfall unknown' : rained ? 'Rain recorded' : 'No rain recorded'}
          </div>
          <div className="text-xs text-muted">
            {rainPct == null
              ? 'FastF1 had no rainfall flag for this session'
              : rained
                ? `flagged for ${rainPct}% of the session`
                : 'dry for the whole session'}
          </div>
        </div>
      </div>

      <div className="cond-tiles">
        <Tile icon={Thermometer} label="Track"
              value={one(tt?.mean, '°C')}
              sub={tt ? `${one(tt.min, '')}–${one(tt.max, '°C')}` : 'not recorded'} />
        <Tile icon={Thermometer} label="Air"
              value={one(at?.mean, '°C')}
              sub={at ? `${one(at.min, '')}–${one(at.max, '°C')}` : 'not recorded'} />
        <Tile icon={Droplets} label="Humidity"
              value={one(hu?.mean, '%', 0)}
              sub={hu ? `${one(hu.min, '', 0)}–${one(hu.max, '%', 0)}` : 'not recorded'} />
      </div>

      <p className="text-xs text-dim" style={{ marginTop: '0.6rem', marginBottom: 0 }}>
        Whole session, not just the analysed clip — the weather feed runs on the
        session clock and the footage is an edit of it.
        {/* Only meaningful if there was water to shed. Saying "wetness lingers
            after the rain stops" on a session that never saw rain reads as a
            reading of the track rather than what it is -- a general remark. */}
        {rained && tt?.mean != null && (warm
          ? ' A track this warm sheds water quickly, so a wet reading should fall fast.'
          : ' A cool track holds water, so wetness lingers well after the rain stops.')}
        {' '}Context only — none of this reaches the model.
      </p>
    </div>
  );
}
