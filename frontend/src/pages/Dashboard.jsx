/* The result view. Reached only once something has been analysed -- Home renders
   this in place of the landing content rather than routing to it.

   Two shapes arrive here and the grid has to hold both. A dataset race comes back
   in temporal mode with a state machine, a tyre call and per-frame ground truth.
   An uploaded clip usually comes back in raw mode: W per frame and nothing else,
   because the backend refuses to derive a trend from footage that is cuts. The
   widgets that need a trend say so instead of rendering a blank. */

import LiveCamerasWidget from '../components/widgets/LiveCamerasWidget';
import TrackMapWidget from '../components/widgets/TrackMapWidget';
import ConditionsWidget from '../components/widgets/ConditionsWidget';
import RecommendationWidget from '../components/widgets/RecommendationWidget';
import TrendWidget from '../components/widgets/TrendWidget';
import AccuracyWidget from '../components/widgets/AccuracyWidget';
import TyreWidget from '../components/widgets/TyreWidget';
import AlertsWidget from '../components/widgets/AlertsWidget';
import WeatherWidget from '../components/widgets/WeatherWidget';

export default function Dashboard({ result, source, onBack }) {
  const { frames, summary, advice, warnings, mode, head } = result;
  const lastFrame = frames[frames.length - 1] ?? {};
  const isRace = source?.kind === 'race';

  return (
    <div className="dashboard-grid grid grid-cols-1 md:grid-cols-6 xl:grid-cols-12 gap-5 max-w-[1600px] mx-auto">
      {onBack && (
        <div className="col-span-1 md:col-span-6 xl:col-span-12">
          <button className="dec-detail-btn text-xs font-semibold px-3 py-1.5 rounded bg-[var(--panel-hover)] border border-[var(--line)] hover:bg-[var(--line)] transition-colors" onClick={onBack}>← Back to the simple view</button>
        </div>
      )}
      {mode === 'raw' && (
        <div className="col-span-1 md:col-span-6 xl:col-span-12">
          <div className="banner banner-amber p-3.5 rounded-lg text-sm border border-amber-500/30 bg-amber-500/10 text-amber-300">
            <b>Per-frame mode.</b> Every frame has a wetness score, but no trend,
            state or tyre call — those need one unbroken timeline, and this was
            analysed as footage that may be cut.
          </div>
        </div>
      )}

      <div className="col-span-1 md:col-span-6 xl:col-span-4 xl:row-span-2">
        <LiveCamerasWidget key={isRace ? source.tag : 'upload'}
                           tag={isRace ? source.tag : null} frames={frames}
                           framesAvailable={result.frames_available !== false} />
      </div>

      <div className="col-span-1 md:col-span-6 xl:col-span-4 xl:row-span-2">
        <TrackMapWidget lastFrame={lastFrame} tag={isRace ? source.tag : null} />
      </div>

      <div className="col-span-1 md:col-span-6 xl:col-span-4 flex flex-col gap-4">
        <ConditionsWidget lastFrame={lastFrame} summary={summary} />
        <WeatherWidget tag={isRace ? source.tag : null} />
        <RecommendationWidget advice={advice} />
      </div>

      <div className="col-span-1 md:col-span-6 xl:col-span-12">
        <TrendWidget frames={frames} summary={summary} />
      </div>

      <div className="col-span-1 md:col-span-6 xl:col-span-5">
        <AccuracyWidget frames={frames} summary={summary} head={head} />
      </div>
      <div className="col-span-1 md:col-span-6 xl:col-span-4">
        <TyreWidget advice={advice} tag={isRace ? source.tag : null} />
      </div>
      <div className="col-span-1 md:col-span-6 xl:col-span-3">
        <AlertsWidget warnings={warnings} />
      </div>
    </div>
  );
}
