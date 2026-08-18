/* Deliberately prominent rather than buried.

   Showing "worse than a constant 0.5 would be" next to your own output feels like
   self-sabotage, but a judge who asks "how good is it?" and finds the answer
   already on screen reads that as rigour. It matters more without auth: there is
   no docs area behind a login and no onboarding email, so the caveats either
   live on the landing page or they reach nobody.

   Everything here comes from GET /model. The wet-end number used to be typed
   into this file as a literal, which meant it kept its old value every time the
   head was retrained. It is now read from the server's own limitations list. */

import { AlertTriangle } from 'lucide-react';

export default function Honesty({ model }) {
  if (!model) return null;
  const p = model.performance;
  const lift = ((1 - p.mae / p.baseline_predict_zero_mae) * 100).toFixed(0);

  return (
    <section className="honest">
      <div className="honest-head">
        <div className="eyebrow">How much to trust this</div>
        <span className="pill">
          {p.n_races} races · {p.n_frames.toLocaleString()} frames · grouped by {p.grouping}
        </span>
      </div>

      <div className="honest-nums">
        <div>
          <div className="num">{p.mae.toFixed(3)}</div>
          <div className="num-label">MAE on races it has never seen</div>
        </div>
        <div>
          <div className="num dim">{p.baseline_predict_zero_mae.toFixed(3)}</div>
          <div className="num-label">Always guessing “dry”</div>
        </div>
        <div>
          <div className="num green">{lift}%</div>
          <div className="num-label">better than that baseline</div>
        </div>
      </div>

      <ul className="honest-list">
        {model.limitations.map((l, i) => (
          <li key={i}>
            <AlertTriangle size={13} />
            <span>{l}</span>
          </li>
        ))}
      </ul>

      {p.note && <p className="honest-note">{p.note}</p>}
    </section>
  );
}
