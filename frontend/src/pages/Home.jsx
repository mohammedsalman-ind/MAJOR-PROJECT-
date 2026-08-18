/* The home page.

   There is no auth in this project and there is not going to be, so this page is
   written for a stranger who arrives with zero context and zero session: no
   login wall, no "welcome back", no saved state to restore. Everything needed to
   understand the tool and run it is on this one screen.

   Two states, one route:

     nothing analysed yet  ->  explain, then offer the two things anyone can do
                               without an account: pick a race from the bundled
                               dataset, or drop in their own clip.
     a result exists       ->  the result, with a way back.

   A result has TWO views and the default matters. Most people arriving here want
   one thing -- which tyre -- so `Decision` is what they get: the call, why, and
   how much to trust it, in plain words. `Dashboard` is the pit-wall readout with
   MAE, error by band and which head ran; it is a click away, not deleted, because
   it is the view that makes the model auditable.

   No router. One view means back-button routing would be decoration. */

import { useState } from 'react';
import HowItWorks from '../components/HowItWorks';
import Honesty from '../components/Honesty';
import RaceGallery from '../components/RaceGallery';
import VideoDrop from '../components/VideoDrop';
import Dashboard from './Dashboard';
import Decision from './Decision';

function Working({ label, progress, onCancel }) {
  const pct = progress?.percent ?? 0;
  return (
    <div className="working">
      <div className="working-label">
        Analysing <b>{label}</b>
      </div>
      <div className="working-stage text-xs text-dim">
        {progress?.stage ?? 'starting up'}
        {progress?.total ? ` — ${progress.processed}/${progress.total} frames` : ''}
      </div>
      <div className="progress-bar-bg" style={{ height: '6px', width: '100%' }}>
        <div className="progress-bar-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="flex items-center justify-between w-full">
        <span className="text-xs text-dim font-mono">{pct.toFixed(0)}%</span>
        {onCancel && (
          <button className="text-xs" onClick={onCancel}>Cancel</button>
        )}
      </div>
      <p className="text-xs text-dim" style={{ maxWidth: '46ch', textAlign: 'center', margin: 0 }}>
        The first run also pulls the DINOv2 backbone into memory, so it is slower
        than the ones after it.
      </p>
    </div>
  );
}

export default function Home({
  health, model, races, racesError,
  busy, progress, result, source, error,
  onAnalyseRace, onAnalyseVideo, onCancel,
}) {
  const [detail, setDetail] = useState(false);

  if (result) {
    return detail
      ? <Dashboard result={result} source={source} onBack={() => setDetail(false)} />
      : <Decision result={result} source={source} onShowDetail={() => setDetail(true)} />;
  }

  const apiDown = health && health.status !== 'ok';

  return (
    <div className="home max-w-[1500px] mx-auto flex flex-col gap-6">
      <section className="hero grid grid-cols-1 xl:grid-cols-12 gap-6 items-center">
        <div className="hero-copy xl:col-span-7">
          <div className="eyebrow red text-xs font-bold uppercase tracking-widest text-[var(--red)]">Track condition from broadcast video</div>
          <h1 className="text-xl sm:text-2xl md:text-3xl font-extrabold tracking-tight my-3 max-w-[22ch]">
            How wet is the track, and which way is it going?
          </h1>
          <p className="text-sm sm:text-base text-[var(--text-muted)] leading-relaxed max-w-[56ch]">
            Point it at race footage and it scores every frame from <b>0 (bone dry)</b> to{' '}
            <b>1 (standing water)</b>, then reads the direction of travel to call
            the tyre. No account, no setup — pick a race below, or drop in your own clip.
          </p>
          <div className="hero-facts flex flex-wrap gap-4 sm:gap-8 mt-6">
            <div className="fact flex flex-col">
              <span className="fact-num font-mono text-xl sm:text-2xl font-bold">{model ? model.performance.n_races : '—'}</span>
              <span className="fact-label text-[0.68rem] text-[var(--text-dim)] uppercase tracking-wider mt-1">races trained on</span>
            </div>
            <div className="fact flex flex-col">
              <span className="fact-num font-mono text-xl sm:text-2xl font-bold">
                {model ? model.performance.n_frames.toLocaleString() : '—'}
              </span>
              <span className="fact-label text-[0.68rem] text-[var(--text-dim)] uppercase tracking-wider mt-1">labelled frames</span>
            </div>
            <div className="fact flex flex-col">
              <span className="fact-num font-mono text-xl sm:text-2xl font-bold">{model ? model.performance.mae.toFixed(3) : '—'}</span>
              <span className="fact-label text-[0.68rem] text-[var(--text-dim)] uppercase tracking-wider mt-1">MAE on unseen races</span>
            </div>
          </div>
        </div>
        <div className="xl:col-span-5 w-full">
          <HowItWorks />
        </div>
      </section>

      {apiDown && (
        <div className="banner banner-red p-3.5 rounded-lg text-sm border border-red-500/30 bg-red-500/10 text-red-300">
          <b>The API is not responding.</b>{' '}
          {health?.detail ?? 'Start the backend with `uvicorn backend.main:app --reload`, then reload this page.'}
        </div>
      )}
      {error && <div className="banner banner-red p-3.5 rounded-lg text-sm border border-red-500/30 bg-red-500/10 text-red-300"><b>Analysis failed.</b> {error}</div>}

      {busy ? (
        <Working label={source?.label ?? 'footage'} progress={progress} onCancel={onCancel} />
      ) : (
        <section className="entry-grid grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-7 w-full">
            <RaceGallery races={races} error={racesError} onPick={onAnalyseRace} />
          </div>
          <div className="lg:col-span-5 w-full">
            <VideoDrop onSubmit={onAnalyseVideo} disabled={apiDown} />
          </div>
        </section>
      )}

      <Honesty model={model} />
    </div>
  );
}
