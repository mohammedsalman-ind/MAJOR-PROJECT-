/* The call itself, in the words model/advice.py chose.

   The decorative 100px "dial" that used to sit beside the text is gone -- it was
   three nested circles that never moved and encoded nothing. The urgency is in
   the level, and the level is now a border and a word. */

const LEVELS = {
  critical: { color: 'var(--red)', word: 'Critical' },
  warning: { color: 'var(--amber)', word: 'Warning' },
  info: { color: 'var(--blue)', word: 'Info' },
  stable: { color: 'var(--green)', word: 'Stable' },
};

export default function RecommendationWidget({ advice }) {
  if (!advice) {
    return (
      <div className="widget" style={{ flex: 1 }}>
        <div className="widget-header"><span>Call</span></div>
        <div className="widget-empty">
          <p className="text-sm">No call on this run.</p>
          <p className="text-xs text-dim">
            A tyre call needs the direction W is moving, and direction needs one
            unbroken timeline. Analyse continuous footage to get one.
          </p>
        </div>
      </div>
    );
  }

  const lv = LEVELS[advice.level] ?? LEVELS.info;

  return (
    <div className="widget rec" style={{ flex: 1, borderLeft: `3px solid ${lv.color}` }}>
      <div className="widget-header">
        <span>Call</span>
        <span className="text-xs font-bold" style={{ color: lv.color }}>{lv.word}</span>
      </div>
      <div className="rec-headline">{advice.headline}</div>
      <p className="rec-detail">{advice.detail}</p>
    </div>
  );
}
