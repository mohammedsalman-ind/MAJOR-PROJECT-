/* W over time, and -- when the source has it -- the truth on the same axis.

   The x-axis used to be the array index formatted as mm:ss, which happened to be
   right at a 1s sample and silently wrong at any other. Frames carry
   `video_time_s`; that is what the axis is built from now, so a clip sampled
   every 5s no longer claims to be five times shorter than it is.

   The truth line is the point of the whole project. dataset.py calls the
   comparison "the single most legible thing this project produces" and then the
   chart only ever drew one of the two series. */

import {
  Area, AreaChart, CartesianGrid, Legend, Line, ResponsiveContainer,
  Tooltip, XAxis, YAxis, ReferenceLine,
} from 'recharts';

const clock = (s) => {
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${m}:${String(r).padStart(2, '0')}`;
};

export default function TrendWidget({ frames, summary }) {
  // From the server, not typed here. The damp guide was drawn at 0.25 and the
  // caption asserted 0.25 as "the threshold the state machine switches on"
  // while the machine switched at 0.30 -- a wrong number stated as fact.
  const thDamp = summary?.thresholds?.damp ?? 0.30;
  const thWet = summary?.thresholds?.wet ?? 0.70;
  const hasTruth = frames.some((f) => f.W_true != null);
  const data = frames.map((f) => ({
    t: f.video_time_s,
    pred: f.W_smooth ?? f.W_pred,
    truth: f.W_true ?? null,
  }));

  return (
    <div className="widget" style={{ height: '320px' }}>
      <div className="widget-header">
        <span>Wetness over time</span>
        {hasTruth && summary.mae_vs_truth != null && (
          <span className="text-xs font-mono" style={{ color: 'var(--text)' }}>
            MAE {summary.mae_vs_truth.toFixed(3)}
          </span>
        )}
      </div>

      <div style={{ flex: 1, minHeight: 0 }}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 6, right: 12, left: -8, bottom: 4 }}>
            <defs>
              <linearGradient id="wFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--red)" stopOpacity={0.35} />
                <stop offset="55%" stopColor="var(--amber)" stopOpacity={0.18} />
                <stop offset="100%" stopColor="var(--green)" stopOpacity={0.05} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" vertical={false} />
            <XAxis
              dataKey="t"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={clock}
              stroke="var(--text-muted)"
              fontSize={10}
              tickLine={false}
              axisLine={false}
              dy={6}
              minTickGap={40}
            />
            <YAxis
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              stroke="var(--text-muted)"
              fontSize={10}
              tickLine={false}
              axisLine={false}
              width={44}
            />
            <ReferenceLine y={thDamp} stroke="var(--line-2)" strokeDasharray="2 4" />
            <ReferenceLine y={thWet} stroke="var(--line-2)" strokeDasharray="2 4" />
            <Tooltip
              contentStyle={{
                background: 'var(--panel)',
                border: '1px solid var(--line-2)',
                borderRadius: '0.5rem',
                fontSize: '0.75rem',
              }}
              labelFormatter={(t) => `t = ${clock(t)}`}
              formatter={(v, n) => [v == null ? '—' : v.toFixed(3), n]}
            />
            <Legend verticalAlign="top" height={24} iconSize={8} wrapperStyle={{ fontSize: '0.7rem' }} />
            <Area
              type="monotone"
              dataKey="pred"
              name="Predicted W"
              stroke="var(--red)"
              strokeWidth={2}
              fill="url(#wFill)"
              isAnimationActive={false}
              dot={false}
            />
            {hasTruth && (
              <Line
                type="monotone"
                dataKey="truth"
                name="Tyre-derived truth"
                stroke="var(--text-muted)"
                strokeWidth={1.5}
                strokeDasharray="4 3"
                isAnimationActive={false}
                dot={false}
                connectNulls
              />
            )}
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <div className="text-xs text-dim" style={{ marginTop: '0.5rem' }}>
        Dashed guides mark the damp ({thDamp.toFixed(2)}) and wet
        ({thWet.toFixed(2)}) thresholds the state machine switches on.
      </div>
    </div>
  );
}
