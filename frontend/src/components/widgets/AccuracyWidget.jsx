/* Replaces the old PredictionWidget, which drew a "next 15 minutes" forecast by
   subtracting 10, 25 and 40 from the current value. Nothing in this project
   forecasts -- the model scores the frame in front of it -- so that chart was a
   drawing, not an output.

   What the backend actually gives us on a dataset race is the far more useful
   thing: the tyre-derived truth alongside the prediction. So this shows the
   error, split by how wet the track really was, which is where the model's known
   weakness lives and where a viewer should be looking. */

/* Band edges come from the server (summary.thresholds), not literals here.
   They used to be 0.25/0.70 while the state machine switched at 0.30/0.70, so
   frames with true W between 0.25 and 0.30 were charted as "damp" errors while
   the model itself called them dry. */
function buckets(th) {
  const damp = th?.damp ?? 0.30;
  const wet = th?.wet ?? 0.70;
  return [
    { key: 'dry', label: 'Dry', test: (w) => w < damp, color: 'var(--green)' },
    { key: 'damp', label: 'Damp', test: (w) => w >= damp && w < wet, color: 'var(--amber)' },
    { key: 'wet', label: 'Wet', test: (w) => w >= wet, color: 'var(--red)' },
  ];
}

function HeadNote({ head }) {
  if (!head) return null;
  const pct = (v) => (v == null ? null : `${(v * 100).toFixed(0)}%`);
  const extra = [
    // Worded to survive "caught how, exactly?". high_w_recall counts a
    // soaking frame as a hit at 0.4, which is the DAMP band -- it says the
    // model noticed water, not that it graded it. dry_fpr's threshold is
    // damp too, so "called wet" would overstate it.
    head.dry_false_positive_rate != null &&
      `${pct(head.dry_false_positive_rate)} of dry frames wrongly called damp or wetter`,
    head.high_w_recall != null &&
      `${pct(head.high_w_recall)} of genuinely wet frames flagged at least damp`,
  ].filter(Boolean);

  return (
    <div className="head-note">
      <div className="head-note-row">
        <span className={`head-badge ${head.used_weather ? 'weather' : ''}`}>
          {head.label}
        </span>
        <span className="text-xs text-dim">
          on races it has never seen: MAE <b className="font-mono">{head.mae?.toFixed(4)}</b>
          {head.r2 != null && <> · R² <b className="font-mono">{head.r2.toFixed(3)}</b></>}
        </span>
      </div>
      <p className="text-xs text-dim" style={{ margin: '0.35rem 0 0' }}>
        {head.detail}
        {extra.length > 0 && ` Cross-validated: ${extra.join(', ')}.`}
      </p>
    </div>
  );
}

export default function AccuracyWidget({ frames, summary, head }) {
  const scored = frames.filter((f) => f.W_true != null);

  if (!scored.length) {
    return (
      <div className="widget h-full">
        <div className="widget-header"><span>Accuracy</span></div>
        <div className="widget-empty">
          <p>No ground truth for this source.</p>
          <p className="text-xs text-dim">
            Error can only be measured on the bundled races, where tyre choice
            gives a per-frame answer to compare against. An uploaded clip has
            nothing to check the prediction with.
          </p>
        </div>
      </div>
    );
  }

  const rows = buckets(summary?.thresholds).map((b) => {
    const inB = scored.filter((f) => b.test(f.W_true));
    if (!inB.length) return { ...b, n: 0 };
    const err = inB.reduce((a, f) => a + Math.abs((f.W_smooth ?? f.W_pred) - f.W_true), 0) / inB.length;
    const pred = inB.reduce((a, f) => a + (f.W_smooth ?? f.W_pred), 0) / inB.length;
    const truth = inB.reduce((a, f) => a + f.W_true, 0) / inB.length;
    return { ...b, n: inB.length, err, pred, truth };
  });

  return (
    <div className="widget h-full">
      <div className="widget-header">
        <span>Accuracy vs ground truth</span>
        <span className="text-xs font-mono" style={{ color: 'var(--text)' }}>
          MAE {summary.mae_vs_truth?.toFixed(3) ?? '—'}
        </span>
      </div>

      <p className="text-xs text-dim" style={{ marginTop: 0, marginBottom: '0.75rem' }}>
        Mean absolute error over {scored.length} frames, split by how wet the
        track really was.
      </p>

      {/* Which head produced these numbers, and ITS OWN cross-validated error.
          The two heads differ by a wide margin, so the figure quoted here has to
          be the one belonging to the head that actually ran -- otherwise the
          panel says 0.168 under predictions a 0.123 model made. */}
      <HeadNote head={head} />

      <div className="acc-rows">
        {rows.map((r) => (
          <div key={r.key} className="acc-row">
            <div className="acc-head">
              <span className="flex items-center gap-2">
                <span className="status-dot" style={{ background: r.color }} />
                {r.label}
              </span>
              <span className="text-xs text-dim">
                {r.n ? `${r.n} frames` : 'none in this race'}
              </span>
            </div>
            {r.n > 0 && (
              <>
                <div className="acc-bars">
                  <div className="acc-bar">
                    <span className="acc-bar-label">true</span>
                    <div className="progress-bar-bg" style={{ height: '8px', margin: 0 }}>
                      <div className="progress-bar-fill" style={{ width: `${r.truth * 100}%`, background: r.color }} />
                    </div>
                    <span className="acc-bar-num font-mono">{r.truth.toFixed(2)}</span>
                  </div>
                  <div className="acc-bar">
                    <span className="acc-bar-label">pred</span>
                    <div className="progress-bar-bg" style={{ height: '8px', margin: 0 }}>
                      <div className="progress-bar-fill" style={{ width: `${r.pred * 100}%`, background: 'var(--text-muted)' }} />
                    </div>
                    <span className="acc-bar-num font-mono">{r.pred.toFixed(2)}</span>
                  </div>
                </div>
                <div className="acc-err text-xs">
                  error <b className="font-mono">{r.err.toFixed(3)}</b>
                </div>
              </>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
