/* Three steps, on the landing screen, above anything interactive.

   Condensed from the old Explainer. It stays on the home page because with no
   sign-up there is no onboarding anywhere else -- whatever a first-time visitor
   is going to learn about this tool, they learn it here or not at all.

   The one non-obvious idea is worth the space: the model never learns "drying",
   because a damp track and a drying track are the same photograph. Direction
   comes from watching one number move. */

import { Video, Cpu, TrendingDown } from 'lucide-react';

const STEPS = [
  {
    icon: Video,
    label: 'Input',
    title: 'Broadcast frames',
    body: 'Footage sampled once a second. The timing tower is cropped off — it prints the tyre compound, which would let the model read its own answer.',
  },
  {
    icon: Cpu,
    label: 'Model',
    title: 'DINOv2 → W',
    body: 'facebook/dinov2-base embeds each frame; a ridge head turns that into W, one wetness score from 0 to 1.',
    accent: true,
  },
  {
    icon: TrendingDown,
    label: 'Output',
    title: 'Direction, then a tyre',
    body: 'A damp frame and a drying frame look identical. Only the movement of W over time says which it is — and that is what the call is made on.',
  },
];

export default function HowItWorks() {
  return (
    <div className="steps grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3">
      {STEPS.map(({ icon: Icon, label, title, body, accent }) => (
        <div key={title} className={`step ${accent ? 'accent' : ''} p-4 rounded-md bg-[var(--bg)] border border-[var(--line)] ${accent ? 'border-red-500/35' : ''}`}>
          <div className="step-label flex items-center gap-1.5 text-[0.62rem] font-bold tracking-widest uppercase text-[var(--text-dim)]">
            <Icon size={13} /> {label}
          </div>
          <h4 className="text-sm font-semibold mt-2 mb-1">{title}</h4>
          <p className="text-xs text-[var(--text-muted)] leading-relaxed">{body}</p>
        </div>
      ))}
    </div>
  );
}
