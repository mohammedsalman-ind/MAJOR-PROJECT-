/* The decision view — the default result screen.

   The other view (Dashboard) is the audit readout: MAE, R², error by band, which
   head ran. Right for someone interrogating the model, wrong for someone who
   wants to know which tyre to fit. This answers that first and justifies itself
   underneath.

   LAYOUT RULES, and they are the difference between this reading as software and
   reading as a template:

   - Left-aligned, always. Centred hero text is a landing page; instruments are
     read down a left edge.
   - Hairline rules, not floating cards. A grid of equally-weighted rounded boxes
     gives every element the same importance, which is the same as giving none.
   - Colour is semantic and rationed. Exactly one thing on screen is allowed to
     be saturated: the current condition. Everything else is neutral.
   - Numbers are tabular and right-aligned in the strip, so the eye can scan a
     column rather than re-reading each cell.

   HONESTY RULES, which outrank the layout ones:

   - The reliability note is sized to the reading. The model is genuinely weak at
     the wet extreme and that gets said louder exactly when it matters.
   - When the backend says the timeline is a fiction, no live call is shown. See
     the `timelineFiction` block below for the case that forced this.

   Nothing here re-derives a decision. model/advice.py owns the call. */

import { useState } from 'react';
import {
  AlertTriangle, ArrowUpRight, ChevronRight,
  Minus, TrendingDown, TrendingUp,
} from 'lucide-react';

const TYRE = {
  wet: { label: 'Full wets', accent: 'var(--red)', sub: 'Built for standing water' },
  intermediate: { label: 'Intermediates', accent: 'var(--amber)', sub: 'Damp to wet, covers the crossover' },
  slick: { label: 'Slicks', accent: 'var(--green)', sub: 'Dry line only' },
};

const URGENCY = {
  critical: { word: 'Act now', accent: 'var(--red)' },
  warning: { word: 'Act soon', accent: 'var(--amber)' },
  info: { word: 'Monitor', accent: 'var(--blue)' },
  stable: { word: 'Steady', accent: 'var(--text-muted)' },
};

/* 0.30 / 0.70 are the state machine's own THRESH_DAMP / THRESH_WET, so the words
   here cannot contradict the tyre call. */
function surface(w) {
  if (w == null) return { word: 'Unknown', accent: 'var(--text-muted)' };
  if (w < 0.15) return { word: 'Dry', accent: 'var(--green)' };
  if (w < 0.30) return { word: 'Barely damp', accent: 'var(--green)' };
  if (w < 0.50) return { word: 'Damp', accent: 'var(--amber)' };
  if (w < 0.70) return { word: 'Very damp', accent: 'var(--orange)' };
  return { word: 'Standing water', accent: 'var(--red)' };
}

function trendOf(slope) {
  if (slope == null) return { word: 'Indeterminate', Icon: Minus, accent: 'var(--text-muted)' };
  if (slope > 0.0025) return { word: 'Wetting fast', Icon: TrendingUp, accent: 'var(--red)' };
  if (slope > 0.00025) return { word: 'Wetting', Icon: TrendingUp, accent: 'var(--amber)' };
  if (slope < -0.0025) return { word: 'Drying fast', Icon: TrendingDown, accent: 'var(--green)' };
  if (slope < -0.00025) return { word: 'Drying', Icon: TrendingDown, accent: 'var(--blue)' };
  return { word: 'Stable', Icon: Minus, accent: 'var(--text-muted)' };
}

const clock = (s) => {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.round(s % 60)).padStart(2, '0')}`;
};

/* Threshold lines and a time axis, because a line with no reference is a doodle.
   The two dashed rules are the exact values the tyre call switches on. */
function Chart({ frames }) {
  const pts = frames
    .map((f) => ({ t: f.video_time_s, v: f.W_smooth ?? f.W_pred }))
    .filter((p) => p.v != null);
  if (pts.length < 2) return null;

  const W = 1000, H = 180, PAD_L = 4, PAD_B = 18;
  const t0 = pts[0].t, t1 = pts[pts.length - 1].t;
  const x = (t) => PAD_L + ((t - t0) / Math.max(t1 - t0, 1e-9)) * (W - PAD_L);
  const y = (v) => (1 - Math.max(0, Math.min(1, v))) * (H - PAD_B);
  const line = pts.map((p) => `${x(p.t)},${y(p.v)}`).join(' ');
  const area = `${line} ${x(t1)},${H - PAD_B} ${x(t0)},${H - PAD_B}`;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => t0 + f * (t1 - t0));

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="dv-chart" preserveAspectRatio="none"
         role="img" aria-label="Track wetness across the analysed footage">
      {[0.30, 0.70].map((v) => (
        <g key={v}>
          <line x1={PAD_L} x2={W} y1={y(v)} y2={y(v)} stroke="var(--line-2)"
                strokeDasharray="3 4" vectorEffect="non-scaling-stroke" />
        </g>
      ))}
      <polygon points={area} fill="url(#dvfill)" />
      <polyline points={line} fill="none" stroke="var(--text)" strokeWidth="1.75"
                vectorEffect="non-scaling-stroke" />
      <defs>
        <linearGradient id="dvfill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="rgba(243,244,246,0.16)" />
          <stop offset="100%" stopColor="rgba(243,244,246,0)" />
        </linearGradient>
      </defs>
      {ticks.map((t) => (
        <text key={t} x={x(t)} y={H - 4} className="dv-tick"
              textAnchor={t === ticks[0] ? 'start' : t === ticks[ticks.length - 1] ? 'end' : 'middle'}>
          {clock(t)}
        </text>
      ))}
    </svg>
  );
}

function Reliability({ head, wet }) {
  const [open, setOpen] = useState(false);
  const shaky = wet != null && wet >= 0.5;

  return (
    <section className="dv-block">
      <div className="dv-block-head">
        <h2 className="dv-h2">Reliability</h2>
        <button className="dv-link" onClick={() => setOpen(!open)}>
          {open ? 'Hide measurements' : 'Show measurements'}
          <ChevronRight size={13} style={{ transform: open ? 'rotate(90deg)' : 'none' }} />
        </button>
      </div>

      <div className={`dv-note ${shaky ? 'warn' : ''}`}>
        {shaky && <AlertTriangle size={15} className="dv-note-icon" />}
        <p>
          {shaky
            ? <>This reading sits in the range the model is <b>weakest</b> at. It has seen
               very little heavy rain and consistently under-calls it — if it says wet,
               assume wetter.</>
            : <>This reading sits in the range the model handles <b>best</b>. On dry and
               lightly damp track it agrees with the tyres teams actually fitted about
               three times in four.</>}
        </p>
      </div>

      {open && head && (
        <dl className="dv-metrics">
          <div><dt>Typical error</dt><dd className="font-mono">{head.mae?.toFixed(3)}</dd>
            <span>on a 0–1 wetness scale</span></div>
          {head.band_accuracy != null && (
            <div><dt>Dry / damp / wet correct</dt>
              <dd className="font-mono">{(head.band_accuracy * 100).toFixed(0)}%</dd>
              <span>of frames</span></div>)}
          {head.high_w_recall != null && (
            <div><dt>Soaking track noticed</dt>
              <dd className="font-mono">{(head.high_w_recall * 100).toFixed(0)}%</dd>
              <span>rated at least damp</span></div>)}
          {head.dry_false_positive_rate != null && (
            <div><dt>Dry called damp or wetter</dt>
              <dd className="font-mono">{(head.dry_false_positive_rate * 100).toFixed(0)}%</dd>
              <span>false alarms</span></div>)}
          <p className="dv-metrics-foot">
            Measured on races the model had never seen, using {head.label.toLowerCase()}.
          </p>
        </dl>
      )}
    </section>
  );
}

export default function Decision({ result, source, onShowDetail }) {
  const { frames, summary, advice, warnings, mode, head } = result;
  const last = frames[frames.length - 1] ?? {};

  /* Edited highlights are CUTS, and the backend says so in `warnings`.
     2021 Belgian forced this: a race run start to finish on full wets in
     torrential rain, whose clip ends on five seconds of the FIA race control room
     and the Red Bull garage. The model scores those 0.00 -- correctly, there is no
     track in them -- the smoother drags the trailing value to 0.18, and the first
     draft of this screen announced SLICKS in letters an inch tall. */
  const timelineFiction = (warnings ?? []).some((w) =>
    /cuts, not continuous|illustrative only/i.test(w));

  const vals = frames.map((f) => f.W_smooth ?? f.W_pred).filter((v) => v != null);
  const sorted = [...vals].sort((a, b) => a - b);
  const median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
  const peak = sorted.length ? sorted[sorted.length - 1] : null;
  const peakFrame = frames.find((f) => (f.W_smooth ?? f.W_pred) === peak);

  const live = !timelineFiction && mode !== 'raw';
  const wet = live ? (last.W_smooth ?? last.W_pred ?? summary.W_mean) : median;
  const tyre = advice?.tyre ? TYRE[advice.tyre] : null;
  const urg = URGENCY[advice?.level ?? 'stable'] ?? URGENCY.stable;
  const cond = surface(wet);
  const trend = trendOf(live ? last.slope : null);
  const { Icon } = trend;

  return (
    <div className="dv max-w-5xl mx-auto px-4 sm:px-6 pb-12 flex flex-col gap-6">
      <header className="dv-head flex flex-col sm:flex-row sm:items-start justify-between gap-4 pb-4 border-b border-[var(--line)]">
        <div>
          <h1 className="dv-title text-xl sm:text-2xl font-bold tracking-tight">{source?.label ?? result.source}</h1>
          <p className="dv-meta font-mono text-xs text-[var(--text-dim)] mt-1.5">
            {summary.n_frames} frames · {clock(summary.duration_s)} · {summary.interval_s}s sampling
          </p>
        </div>
        <button className="dv-ghost self-start shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-[var(--line-2)] hover:bg-[var(--panel)] transition-colors text-xs" onClick={onShowDetail}>
          Technical view <ArrowUpRight size={14} />
        </button>
      </header>

      {/* ---------- the recommendation ---------- */}
      <section className={`dv-call ${live ? '' : 'muted'} flex flex-col md:flex-row md:items-start justify-between gap-6 p-5 sm:p-6 bg-[var(--panel)] border border-[var(--line)] border-l-4 rounded-lg`}
               style={{ '--accent': live && tyre ? tyre.accent : 'var(--line-2)' }}>
        <div className="dv-call-body flex-1 min-w-0">
          <span className="dv-label text-[0.66rem] font-semibold tracking-wider uppercase text-[var(--text-dim)]">{live ? 'Recommendation' : 'Assessment'}</span>
          {live && tyre ? (
            <>
              <div className="dv-answer text-2xl sm:text-3xl md:text-4xl font-extrabold tracking-tight my-2.5 leading-tight">{tyre.label}</div>
              <p className="dv-because text-base sm:text-lg text-[var(--text)] max-w-[60ch]">{advice.headline}</p>
              <p className="dv-sub text-xs sm:text-sm text-[var(--text-muted)] max-w-[66ch] mt-2 leading-relaxed">{tyre.sub}</p>
            </>
          ) : tyre ? (
            <>
              <div className="dv-answer text-2xl sm:text-3xl md:text-4xl font-extrabold tracking-tight my-2.5 leading-tight" style={{ color: cond.accent }}>{cond.word}</div>
              <p className="dv-because text-base sm:text-lg text-[var(--text)] max-w-[60ch]">
                Typical across this clip, peaking at {surface(peak).word.toLowerCase()}.
              </p>
              <p className="dv-sub text-xs sm:text-sm text-[var(--text-muted)] max-w-[66ch] mt-2 leading-relaxed">
                Highlights jump between moments, so there is no single “now” to read.
                Fit for the wettest you expect, not for where the clip stops. At the very
                end the call was <b>{tyre.label.toLowerCase()}</b> — but the last seconds of
                an edit are usually a garage or a replay, not the track.
              </p>
            </>
          ) : (
            <>
              <div className="dv-answer muted-text text-2xl sm:text-3xl font-bold my-2.5">No call</div>
              <p className="dv-because text-base text-[var(--text-muted)]">
                {mode === 'raw'
                  ? 'Analysed frame by frame. A tyre call needs one unbroken stretch of time.'
                  : 'Not enough signal to judge the surface.'}
              </p>
            </>
          )}
        </div>
        {live && tyre && (
          <div className="dv-urgency inline-flex items-center gap-2 shrink-0 text-xs font-semibold uppercase tracking-wider pt-1">
            <span className="dv-pip w-1.5 h-1.5 rounded-full" style={{ background: urg.accent }} />
            <span style={{ color: urg.accent }}>{urg.word}</span>
          </div>
        )}
      </section>

      {/* ---------- the strip ---------- */}
      <section className="dv-strip grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 border border-[var(--line)] rounded-lg bg-[var(--panel)] overflow-hidden">
        <div className="dv-cell p-4 border-b sm:border-b-0 sm:border-r border-[var(--line)]">
          <span className="dv-label text-[0.66rem] font-semibold tracking-wider uppercase text-[var(--text-dim)]">{live ? 'Surface now' : 'Typical surface'}</span>
          <span className="dv-cell-v flex items-center gap-2 mt-2 text-lg font-semibold" style={{ color: cond.accent }}>{cond.word}</span>
          <span className="dv-cell-s font-mono text-xs text-[var(--text-dim)] mt-1 block">{wet != null ? wet.toFixed(2) : '—'} of 1.00</span>
        </div>
        <div className="dv-cell">
          <span className="dv-label">Direction</span>
          <span className="dv-cell-v" style={{ color: trend.accent }}>
            <Icon size={17} /> {trend.word}
          </span>
          <span className="dv-cell-s">{live ? 'across this footage' : 'needs continuous footage'}</span>
        </div>
        <div className="dv-cell">
          <span className="dv-label">Wettest point</span>
          <span className="dv-cell-v" style={{ color: surface(peak).accent }}>{surface(peak).word}</span>
          <span className="dv-cell-s font-mono">
            {peakFrame ? `at ${clock(peakFrame.video_time_s)}` : '—'}
          </span>
        </div>
        <div className="dv-cell">
          <span className="dv-label">Model</span>
          <span className="dv-cell-v">{head?.used_weather ? 'Weather-aware' : 'Vision only'}</span>
          <span className="dv-cell-s font-mono">±{head?.mae?.toFixed(2) ?? '—'} typical error</span>
        </div>
      </section>

      {/* ---------- the chart ---------- */}
      <section className="dv-block">
        <div className="dv-block-head">
          <h2 className="dv-h2">Wetness across the clip</h2>
          <span className="dv-legend">
            <i /> dashed lines mark where the tyre call changes
          </span>
        </div>
        <Chart frames={frames} />
      </section>

      <Reliability head={head} wet={wet} />

      {warnings?.length > 0 && (
        <details className="dv-caveats">
          <summary>Caveats on this run ({warnings.length})</summary>
          <ul>{warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
        </details>
      )}
    </div>
  );
}
